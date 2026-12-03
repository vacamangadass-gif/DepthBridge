"""Run one arm of a paired Qwen3 continued-pretraining comparison."""

import argparse
import fcntl
import hashlib
import json
import math
import platform
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import Qwen3ForCausalLM

from . import DCAQwen3ForCausalLM


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--arch", choices=("baseline", "dca"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="bfloat16")
    parser.add_argument(
        "--attention-implementation", choices=("sdpa", "eager"), default="sdpa"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-tokens", type=int, default=30_000_000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument(
        "--router-learning-rate",
        type=float,
        help="Peak learning rate for DCA routers. Defaults to --learning-rate.",
    )
    parser.add_argument("--eval-every-tokens", type=int, default=2_000_000)
    parser.add_argument("--checkpoint-every-tokens", type=int, default=5_000_000)
    parser.add_argument("--eval-max-batches", type=int)
    parser.add_argument(
        "--stop-after-steps", type=int, help="Pause after this many new optimizer steps"
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    counts = (
        args.train_tokens,
        args.batch_size,
        args.gradient_accumulation,
        args.eval_every_tokens,
        args.checkpoint_every_tokens,
        args.eval_max_batches or 1,
        args.stop_after_steps or 1,
    )
    if min(counts) < 1 or args.eval_max_batches == 0 or args.stop_after_steps == 0:
        parser.error("token counts, batch sizes, and step counts must be positive")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("learning rate must be finite and positive")
    if args.router_learning_rate is not None:
        if args.arch != "dca":
            parser.error("--router-learning-rate requires --arch dca")
        if (
            not math.isfinite(args.router_learning_rate)
            or args.router_learning_rate <= 0
        ):
            parser.error("router learning rate must be finite and positive")
    if not args.model.is_dir() or not args.data.is_dir():
        parser.error("model and data must be local directories")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    if (
        args.device == "cuda"
        and args.dtype == "bfloat16"
        and not torch.cuda.is_bf16_supported()
    ):
        parser.error("the CUDA device does not support bfloat16")
    return args


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def load_data(directory):
    names = ("train", "validation_math", "validation_general")
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["format_version"] != 1:
        raise ValueError("Unsupported prepared data format")
    hashes = {"manifest.json": sha256(manifest_path)}
    arrays = {}
    for name in names:
        path = directory / f"{name}.npy"
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if (
            array.ndim != 2
            or 0 in array.shape
            or array.shape[1] < 2
            or array.dtype.kind not in "iu"
        ):
            raise ValueError(
                f"{path} must contain nonempty, fixed-length rows of integer token IDs"
            )
        if arrays and array.shape[1] != arrays["train"].shape[1]:
            raise ValueError(
                "training and validation rows must have the same sequence length"
            )
        arrays[name] = array
        hashes[path.name] = sha256(path)
        if hashes[path.name] != manifest["files"][path.name]["sha256"]:
            raise ValueError(f"{path} does not match its manifest checksum")
    return arrays, hashes


def atomic_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            json.dump(value, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


@dataclass
class Progress:
    step: int = 0
    rows: int = 0
    train_seconds: float = 0.0
    eval_seconds: float = 0.0
    save_seconds: float = 0.0
    peak_allocated_bytes: int = 0
    pending_loss_sum: float = 0.0
    pending_loss_tokens: int = 0


def checkpoint_dirs(output):
    return sorted(
        (
            path
            for path in output.glob("checkpoint-*")
            if path.is_dir() and path.name.removeprefix("checkpoint-").isdigit()
        ),
        key=lambda path: int(path.name.removeprefix("checkpoint-")),
    )


def save_checkpoint(output, model, optimizer, progress, device):
    started = time.perf_counter()
    destination = output / f"checkpoint-{progress.step:08d}"
    with tempfile.TemporaryDirectory(prefix=".checkpoint-", dir=output) as temporary:
        stage = Path(temporary) / "checkpoint"
        model.save_pretrained(stage)
        torch.save(
            {
                "optimizer": optimizer.state_dict(),
                "cpu_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(device)
                if device.type == "cuda"
                else None,
            },
            stage / "optimizer.pt",
        )
        progress.save_seconds += time.perf_counter() - started
        atomic_json(stage / "progress.json", asdict(progress))
        stage.rename(destination)
    for path in checkpoint_dirs(output):
        if path != destination:
            shutil.rmtree(path)
    return destination


def trim_metrics(path, step):
    if not path.exists():
        return
    retained = []
    for line in path.read_text().splitlines():
        try:
            metric = json.loads(line)
        except json.JSONDecodeError:
            break
        if metric["step"] <= step:
            retained.append(json.dumps(metric, allow_nan=False))
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            if retained:
                handle.write("\n".join(retained) + "\n")
            handle.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def iter_batches(array, start, stop, batch_size, device):
    for offset in range(start, stop, batch_size):
        ids = np.array(array[offset : min(stop, offset + batch_size)], dtype=np.int64)
        yield torch.from_numpy(ids).to(device)


def loss_for_batch(model, input_ids, use_bfloat16):
    with torch.autocast(
        input_ids.device.type, dtype=torch.bfloat16, enabled=use_bfloat16
    ):
        return model(input_ids=input_ids, labels=input_ids, use_cache=False).loss


@torch.inference_mode()
def evaluate(model, array, args, device, use_bfloat16):
    rows = len(array)
    if args.eval_max_batches is not None:
        rows = min(rows, args.eval_max_batches * args.batch_size)
    token_count = rows * (array.shape[1] - 1)
    loss_sum = torch.zeros((), device=device, dtype=torch.float64)
    for batch in iter_batches(array, 0, rows, args.batch_size, device):
        tokens = batch.shape[0] * (batch.shape[1] - 1)
        loss_sum += (
            loss_for_batch(model, batch, use_bfloat16).detach().double() * tokens
        )
    nll = loss_sum.item() / token_count
    if not math.isfinite(nll):
        raise FloatingPointError("validation loss is not finite")
    return nll, token_count


def write_metrics(
    args, model, optimizer, data, progress, device, use_bfloat16, tokens, train_nll
):
    sync(device)
    started = time.perf_counter()
    model.eval()
    math_nll, math_tokens = evaluate(
        model, data["validation_math"], args, device, use_bfloat16
    )
    general_nll, general_tokens = evaluate(
        model, data["validation_general"], args, device, use_bfloat16
    )
    progress.eval_seconds += time.perf_counter() - started
    model.train()
    record = {
        "event": "eval",
        "step": progress.step,
        "rows": progress.rows,
        "train_seconds": progress.train_seconds,
        "eval_seconds": progress.eval_seconds,
        "save_seconds": progress.save_seconds,
        "effective_tokens": tokens,
        "train_nll_since_last_eval": train_nll,
        "train_tokens_per_second": tokens / progress.train_seconds if tokens else None,
        "peak_allocated_mib": progress.peak_allocated_bytes / 2**20
        if device.type == "cuda"
        else None,
        "learning_rate": optimizer.param_groups[0]["lr"] if tokens else 0.0,
        "math_nll": math_nll,
        "validation_math_tokens": math_tokens,
        "general_nll": general_nll,
        "validation_general_tokens": general_tokens,
    }
    if args.router_learning_rate is not None:
        record["router_learning_rate"] = (
            optimizer.param_groups[1]["lr"] if tokens else 0.0
        )
    encoded = json.dumps(record, allow_nan=False)
    with (args.output / "metrics.jsonl").open("a") as handle:
        handle.write(encoded + "\n")
    print(encoded, flush=True)


def learning_rate(peak, step_end, total):
    progress = step_end / total
    warmup = 0.02
    if progress <= warmup:
        return peak * (progress / warmup)
    phase = (progress - warmup) / (1 - warmup)
    return peak * (0.1 + 0.45 * (1 + math.cos(math.pi * phase)))


def load_model(args, checkpoint, device):
    if args.arch == "baseline":
        loader = Qwen3ForCausalLM.from_pretrained
    elif checkpoint is None:
        loader = DCAQwen3ForCausalLM.from_base_pretrained
    else:
        loader = DCAQwen3ForCausalLM.from_pretrained
    return loader(
        checkpoint or args.model,
        dtype=torch.float32,
        attn_implementation=args.attention_implementation,
        local_files_only=True,
    ).to(device)


def build_optimizer(model, args):
    if args.router_learning_rate is None:
        return torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    router_parameters = [
        parameter
        for layer in model.model.layers
        for parameter in layer.router.parameters()
    ]
    router_ids = {id(parameter) for parameter in router_parameters}
    backbone_parameters = [
        parameter for parameter in model.parameters() if id(parameter) not in router_ids
    ]
    return torch.optim.AdamW(
        [
            {"params": backbone_parameters},
            {"params": router_parameters, "lr": args.router_learning_rate},
        ],
        lr=args.learning_rate,
    )


def training_config(args, hashes, train_rows, sequence_length, device):
    options = vars(args).copy()
    for key in ("resume", "stop_after_steps", "output"):
        del options[key]
    if args.router_learning_rate is None:
        del options["router_learning_rate"]
    options["data"] = str(args.data.resolve())
    options["model"] = str(args.model.resolve())
    files = sorted(args.model.glob("*.safetensors"))
    if not files:
        raise ValueError("expected local model weights in safetensors format")
    git_commit = None
    if shutil.which("git"):
        revision = subprocess.run(
            ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if revision.returncode == 0:
            git_commit = revision.stdout.strip()
    return {
        **options,
        "packed_data_sha256": hashes,
        "model_sha256": {
            p.name: sha256(p) for p in [args.model / "config.json", *files]
        },
        "train_rows": train_rows,
        "sequence_length": sequence_length,
        "effective_train_tokens": train_rows * (sequence_length - 1),
        "git_commit": git_commit,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "cuda_version": torch.version.cuda,
        "device_name": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else "cpu",
        "optimizer": {
            "name": "AdamW",
            "betas": [0.9, 0.999],
            "eps": 1e-8,
            "weight_decay": 0.01,
        },
        "schedule": {"kind": "cosine", "warmup_ratio": 0.02, "minimum_ratio": 0.1},
    }


def run(args):
    device = torch.device(args.device)
    use_bfloat16 = args.dtype == "bfloat16"
    data, hashes = load_data(args.data)
    train = data["train"]
    row_tokens = train.shape[1] - 1
    train_rows = min(len(train), args.train_tokens // row_tokens)
    if train_rows == 0:
        raise ValueError("training token budget must allow at least one packed row")
    total_tokens = train_rows * row_tokens
    config = training_config(args, hashes, train_rows, train.shape[1], device)
    configuration_path = args.output / "run.json"
    checkpoints = checkpoint_dirs(args.output)
    last = checkpoints[-1] if checkpoints else None
    if args.resume:
        if (
            not configuration_path.exists()
            or json.loads(configuration_path.read_text()) != config
        ):
            raise ValueError(
                "resume requires the original run settings, data, and base model"
            )
    elif configuration_path.exists() or last is not None:
        raise FileExistsError(
            "output contains a training run. Pass --resume or use a new output directory."
        )
    else:
        atomic_json(configuration_path, config)
    metrics_path = args.output / "metrics.jsonl"
    progress = (
        Progress(**json.loads((last / "progress.json").read_text()))
        if last
        else Progress()
    )
    trim_metrics(metrics_path, progress.step if last else -1)
    if progress.rows == train_rows:
        write_status(args.output, "completed", last, progress, total_tokens)
        return

    torch.manual_seed(args.seed)
    model = load_model(args, last, device).train()
    optimizer = build_optimizer(model, args)
    # Capture the configured peaks before loading the checkpoint's scheduled rates.
    peak_lrs = [group["lr"] for group in optimizer.param_groups]
    if last is None:
        # The two model constructors can consume different amounts of randomness.
        torch.manual_seed(args.seed)
        write_metrics(
            args, model, optimizer, data, progress, device, use_bfloat16, 0, None
        )
    else:
        saved = torch.load(last / "optimizer.pt", map_location="cpu", weights_only=True)
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(saved["cuda_rng"], device)
        del saved

    segment_start = time.perf_counter()
    segment_loss = torch.zeros((), device=device, dtype=torch.float64)
    segment_tokens = 0
    starting_step = progress.step
    step_rows = args.batch_size * args.gradient_accumulation
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    while progress.rows < train_rows:
        start = progress.rows
        stop = min(start + step_rows, train_rows)
        tokens = (stop - start) * row_tokens
        consumed = stop * row_tokens
        for group, peak_lr in zip(optimizer.param_groups, peak_lrs, strict=True):
            group["lr"] = learning_rate(peak_lr, consumed, total_tokens)
        optimizer.zero_grad(set_to_none=True)
        for batch in iter_batches(train, start, stop, args.batch_size, device):
            count = batch.shape[0] * row_tokens
            loss = loss_for_batch(model, batch, use_bfloat16)
            (loss * (count / tokens)).backward()
            segment_loss += loss.detach().double() * count
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        segment_tokens += tokens
        progress.step += 1
        progress.rows = stop

        finished = stop == train_rows
        paused = (
            args.stop_after_steps is not None
            and progress.step - starting_step >= args.stop_after_steps
        )
        previous = start * row_tokens
        needs_eval = (
            consumed // args.eval_every_tokens > previous // args.eval_every_tokens
        )
        needs_save = (
            consumed // args.checkpoint_every_tokens
            > previous // args.checkpoint_every_tokens
        )
        if not (needs_eval or needs_save or finished or paused):
            continue
        sync(device)
        progress.train_seconds += time.perf_counter() - segment_start
        if device.type == "cuda":
            progress.peak_allocated_bytes = max(
                progress.peak_allocated_bytes, torch.cuda.max_memory_allocated(device)
            )
        progress.pending_loss_sum += segment_loss.item()
        progress.pending_loss_tokens += segment_tokens
        if not math.isfinite(progress.pending_loss_sum):
            raise FloatingPointError("training loss is not finite")
        segment_tokens = 0
        segment_loss.zero_()
        if needs_eval or finished or paused:
            write_metrics(
                args,
                model,
                optimizer,
                data,
                progress,
                device,
                use_bfloat16,
                consumed,
                progress.pending_loss_sum / progress.pending_loss_tokens,
            )
            progress.pending_loss_sum = 0.0
            progress.pending_loss_tokens = 0
        if needs_save or finished or paused:
            last = save_checkpoint(args.output, model, optimizer, progress, device)
        if finished or paused:
            status = "completed" if finished else "paused"
            write_status(args.output, status, last, progress, consumed)
            print(
                f"{status} at step {progress.step} ({consumed} effective tokens)",
                flush=True,
            )
            return
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        segment_start = time.perf_counter()


def write_status(output, status, checkpoint, progress, effective_tokens):
    atomic_json(
        output / "status.json",
        {
            "status": status,
            "checkpoint": checkpoint.name,
            "effective_tokens": effective_tokens,
            **asdict(progress),
        },
    )


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
