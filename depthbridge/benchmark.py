"""Check Qwen3 conversion and optionally profile paired synthetic training."""

import argparse
import json
import math
import time

import torch
import transformers
from transformers import Qwen3ForCausalLM

from . import DCAQwen3ForCausalLM


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
    parser.add_argument("--revision")
    parser.add_argument("--device", choices=("cuda", "cpu"))
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="bfloat16")
    parser.add_argument(
        "--attention-implementation", choices=("eager", "sdpa"), default="sdpa"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--parity-length", type=int, default=32)
    parser.add_argument(
        "--steps", type=int, default=0, help="Timed synthetic optimizer steps per model"
    )
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--sequence-length", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=1)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    args = parser.parse_args()
    if args.steps < 0 or args.warmup_steps < 0:
        parser.error("step counts must be nonnegative")
    if args.parity_length < 2 or args.sequence_length < 2:
        parser.error("sequence lengths must be at least 2 for next-token loss")
    if min(args.batch_size, args.gradient_accumulation) <= 0:
        parser.error("batch size and gradient accumulation must be positive")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("learning rate must be finite and positive")
    args.device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    if (
        args.device == "cuda"
        and args.dtype == "bfloat16"
        and not torch.cuda.is_bf16_supported()
    ):
        parser.error("this CUDA device does not support bfloat16")
    return args


def synthetic_step(model, optimizer, batches, device, use_bfloat16):
    optimizer.zero_grad(set_to_none=True)
    for batch in batches:
        input_ids = batch.to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bfloat16):
            loss = model(input_ids=input_ids, labels=input_ids, use_cache=False).loss
        (loss / len(batches)).backward()
    optimizer.step()


def measure_training(model, args, device):
    torch.manual_seed(args.seed)
    model.train()
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    use_bfloat16 = args.dtype == "bfloat16"
    generator = torch.Generator().manual_seed(args.seed)
    batches = torch.randint(
        model.config.vocab_size,
        (
            args.warmup_steps + args.steps,
            args.gradient_accumulation,
            args.batch_size,
            args.sequence_length,
        ),
        generator=generator,
    )
    for step_batches in batches[: args.warmup_steps]:
        synthetic_step(model, optimizer, step_batches, device, use_bfloat16)

    optimizer.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started_at = time.perf_counter()
    for step_batches in batches[args.warmup_steps :]:
        synthetic_step(model, optimizer, step_batches, device, use_bfloat16)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started_at
    # Causal LM loss drops the first label of every sequence.
    tokens = (
        args.steps
        * args.gradient_accumulation
        * args.batch_size
        * (args.sequence_length - 1)
    )
    return {
        "effective_tokens": tokens,
        "elapsed_seconds": elapsed,
        "effective_tokens_per_second": tokens / elapsed,
        "optimizer_options": {
            key: optimizer.defaults[key]
            for key in ("lr", "betas", "eps", "weight_decay", "foreach", "fused")
        },
        "peak_allocated_mib": (
            torch.cuda.max_memory_allocated(device) / 2**20
            if device.type == "cuda"
            else None
        ),
    }


def load_checkpoint(load_model, args, device, dtype):
    return load_model(
        args.model,
        dtype=dtype,
        revision=args.revision,
        attn_implementation=args.attention_implementation,
    ).to(device)


def check_model(load_model, args, device):
    model = load_checkpoint(load_model, args, device, getattr(torch, args.dtype)).eval()
    revision = model.config._commit_hash
    generator = torch.Generator().manual_seed(args.seed)
    input_ids = torch.randint(
        model.config.vocab_size, (1, args.parity_length), generator=generator
    )
    input_ids = input_ids.to(device)
    with torch.inference_mode():
        output = model(input_ids=input_ids, labels=input_ids, use_cache=False)
        logits = output.logits.float().cpu()
        loss = output.loss.float().cpu()
    del model, output
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return logits, loss, revision


def profile_model(load_model, args, device):
    # FP32 parameters and optimizer state with optional BF16 autocast.
    model = load_checkpoint(load_model, args, device, torch.float32)
    metrics = measure_training(model, args, device)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return metrics


def main():
    args = parse_args()
    device = torch.device(args.device)
    load_baseline = Qwen3ForCausalLM.from_pretrained
    load_dca = DCAQwen3ForCausalLM.from_base_pretrained
    baseline_logits, baseline_loss, baseline_revision = check_model(
        load_baseline, args, device
    )
    # A branch name can move during the baseline run. Pin the DCA load to its resolved commit.
    args.revision = baseline_revision or args.revision
    dca_logits, dca_loss, _ = check_model(load_dca, args, device)
    tolerance = (
        {"atol": 1e-2, "rtol": 1.6e-2}
        if args.dtype == "bfloat16"
        else {"atol": 2e-5, "rtol": 1e-5}
    )
    report = {
        "model": args.model,
        "revision": args.revision,
        "device": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else "cpu",
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "attention_implementation": args.attention_implementation,
        "seed": args.seed,
        "parity": {
            "dtype": args.dtype,
            "sequence_length": args.parity_length,
            "baseline_loss": baseline_loss.item(),
            "dca_loss": dca_loss.item(),
            "max_absolute_logit_difference": (baseline_logits - dca_logits)
            .abs()
            .max()
            .item(),
            "absolute_loss_difference": (baseline_loss - dca_loss).abs().item(),
            "tolerance": tolerance,
        },
    }
    try:
        torch.testing.assert_close(baseline_logits, dca_logits, **tolerance)
        torch.testing.assert_close(baseline_loss, dca_loss, **tolerance)
    except AssertionError:
        print(json.dumps(report, indent=2), flush=True)
        raise

    if args.steps:
        report["synthetic_training"] = {
            "parameter_dtype": "float32",
            "autocast_dtype": args.dtype if args.dtype == "bfloat16" else None,
            "optimizer": "adamw",
            "warmup_steps": args.warmup_steps,
            "timed_steps": args.steps,
            "sequence_length": args.sequence_length,
            "batch_size": args.batch_size,
            "gradient_accumulation": args.gradient_accumulation,
            "gradient_checkpointing": args.gradient_checkpointing,
            "baseline": profile_model(load_baseline, args, device),
            "dca": profile_model(load_dca, args, device),
        }
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
