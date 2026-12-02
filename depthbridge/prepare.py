"""Filter, split, and pack local Parquet corpora for paired Qwen3 training."""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import shutil
import tempfile
from collections import Counter
from itertools import zip_longest
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import transformers
from transformers import AutoTokenizer

from .corpus_filter import BenchmarkFilter, DocumentDeduper, normalize_text


PROVENANCE = {
    "math": (
        "HuggingFaceTB/finemath",
        "finemath-4plus/train",
        "e92b25a616738fe95dc186b64dfb19f9c8525594",
    ),
    "general": (
        "HuggingFaceFW/fineweb-edu",
        "sample-10BT/train",
        "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9",
    ),
    "gsm8k": ("openai/gsm8k", "main/test", "740312add88f781978c0658806c59bc2815b9866"),
    "math500": (
        "HuggingFaceH4/MATH-500",
        "test",
        "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
    ),
    "model": (
        "Qwen/Qwen3-0.6B-Base",
        "tokenizer",
        "da87bfb608c14b7cf20ba1ce41287e8de496c0cd",
    ),
}
DOMAINS = ("math", "general")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--math", nargs="+", required=True, help="Math Parquet files or glob patterns"
    )
    parser.add_argument(
        "--general",
        nargs="+",
        required=True,
        help="General Parquet files or glob patterns",
    )
    parser.add_argument("--gsm8k", type=Path, required=True)
    parser.add_argument("--math500", type=Path, required=True)
    parser.add_argument(
        "--model", type=Path, required=True, help="Local tokenizer directory"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New directory for packed data"
    )
    parser.add_argument("--train-tokens", type=int, default=30_000_000)
    parser.add_argument(
        "--validation-tokens",
        type=int,
        default=131_072,
        help="Loss token budget for each validation domain",
    )
    parser.add_argument("--sequence-length", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--validation-percent",
        type=int,
        default=2,
        choices=range(1, 100),
        metavar="1-99",
    )
    for source, (_, _, revision) in PROVENANCE.items():
        parser.add_argument(f"--{source}-revision", default=revision)
    args = parser.parse_args()
    if args.sequence_length < 2 or args.seed < 0:
        parser.error(
            "sequence length must be at least two and seed must be nonnegative"
        )
    loss_tokens = args.sequence_length - 1
    if args.train_tokens < 2 * loss_tokens or args.validation_tokens < loss_tokens:
        parser.error(
            "budget must allow at least two training packs and one validation pack per domain"
        )
    if args.output.exists() or args.output.is_symlink():
        parser.error(f"output already exists: {args.output}")
    return args


def fingerprint(path):
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    return {"size_bytes": path.stat().st_size, "sha256": digest}


def expand_paths(patterns):
    paths = set()
    for pattern in patterns:
        matches = [Path(name).absolute() for name in glob.glob(pattern, recursive=True)]
        if not matches or any(not path.is_file() for path in matches):
            raise ValueError(f"Expected Parquet files for {pattern!r}")
        paths.update(matches)
    return sorted(paths)


def parquet_documents(paths, rng):
    shards = [pq.ParquetFile(path) for path in paths]
    groups = [
        (file_index, row_group)
        for file_index, shard in enumerate(shards)
        for row_group in range(shard.num_row_groups)
    ]
    for index in rng.permutation(len(groups)):
        file_index, row_group = groups[index]
        shard = shards[file_index]
        columns = ["text"]
        if "url" in shard.schema_arrow.names:
            columns.append("url")
        row_index = 0
        for batch in shard.iter_batches(
            row_groups=[row_group], columns=columns, batch_size=64
        ):
            for row in batch.to_pylist():
                yield file_index, row_group, row_index, row["text"], row.get("url")
                row_index += 1


class PackWriter:
    """Write a source's token stream into prescribed output rows in bounded slices."""

    def __init__(self, output, rows):
        self.output = output
        self.rows = rows
        self.length = output.shape[1]
        self.capacity = len(rows) * self.length
        self.cursor = 0

    @property
    def full(self):
        return self.cursor == self.capacity

    def append(self, token_ids):
        start = self.cursor
        stop = min(start + len(token_ids), self.capacity)
        while self.cursor < stop:
            stream_row, offset = divmod(self.cursor, self.length)
            count = min(stop - self.cursor, self.length - offset)
            read_start = self.cursor - start
            self.output[self.rows[stream_row], offset : offset + count] = token_ids[
                read_start : read_start + count
            ]
            self.cursor += count
        return start, stop


def _validation_member(digest, seed_salt, percent):
    bucket = hashlib.blake2b(digest, key=seed_salt, digest_size=8).digest()
    return int.from_bytes(bucket, "big") % 100 < percent


def pack_domain(
    domain,
    documents,
    writers,
    source_counts,
    benchmark,
    deduper,
    tokenizer,
    seed_salt,
    validation_percent,
    audit,
):
    while not all(writer.full for writer in writers.values()):
        row = next(documents, None)
        if row is None:
            remaining = {
                split: writer.capacity - writer.cursor
                for split, writer in writers.items()
            }
            raise ValueError(
                f"Insufficient {domain} documents after filtering and splitting. Unfilled input token slots: {remaining}"
            )
        file_index, row_group, row_index, text, url = row
        source_counts["documents_scanned"] += 1
        if not text or not text.strip():
            source_counts["empty_text"] += 1
            continue
        normalized = normalize_text(text)
        if not normalized:
            source_counts["empty_normalized_text"] += 1
            continue
        digest = hashlib.sha256(normalized.encode()).digest()
        split = (
            "validation"
            if _validation_member(digest, seed_salt, validation_percent)
            else "train"
        )
        writer = writers[split]
        if writer.full:
            source_counts[f"quota_full_{split}"] += 1
            continue
        if benchmark.match(text):
            source_counts["benchmark_excluded"] += 1
            continue
        if not deduper.add(url, text):
            source_counts["duplicate_excluded"] += 1
            continue
        token_ids = tokenizer.encode(text, add_special_tokens=False, verbose=False)
        if not token_ids:
            source_counts["empty_tokenized_text"] += 1
            continue
        token_ids.append(tokenizer.eos_token_id)
        start, stop = writer.append(token_ids)
        source_counts[f"packed_documents_{split}"] += 1
        audit.write(
            json.dumps(
                {
                    "domain": domain,
                    "split": split,
                    "normalized_sha256": digest.hex(),
                    "file_index": file_index,
                    "row_group": row_group,
                    "row_index": row_index,
                    "stream_start": start,
                    "stream_stop": stop,
                    "document_tokens_including_eos": len(token_ids),
                    "truncated": stop - start < len(token_ids),
                },
                sort_keys=True,
            )
            + "\n"
        )
        # Interleave successful documents so both domains contribute to dedup precedence.
        yield None


def _provenance(source, paths, args):
    repo, subset, _ = PROVENANCE[source]
    return {
        "repository": repo,
        "subset": subset,
        "declared_revision": getattr(args, f"{source}_revision"),
        "files": [{"path": str(path), **fingerprint(path)} for path in paths],
    }


def prepare(args, staging):
    inputs = {source: expand_paths(getattr(args, source)) for source in DOMAINS}
    tokenizer_files = [
        args.model / filename
        for filename in (
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "added_tokens.json",
            "vocab.json",
            "merges.txt",
        )
        if (args.model / filename).is_file()
    ]
    if not tokenizer_files:
        raise ValueError(f"No tokenizer files found in {args.model}")
    provenance = {
        source: _provenance(source, paths, args)
        for source, paths in {
            **inputs,
            "gsm8k": [args.gsm8k],
            "math500": [args.math500],
            "model": tokenizer_files,
        }.items()
    }
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, local_files_only=True, use_fast=True
    )
    if not tokenizer.is_fast or tokenizer.eos_token_id is None:
        raise ValueError("Packing requires a fast tokenizer with an EOS token")
    benchmark = BenchmarkFilter.from_files(args.gsm8k, args.math500)
    deduper = DocumentDeduper()
    math_seed, general_seed, order_seed = np.random.SeedSequence(args.seed).spawn(3)
    seed_salt = hashlib.sha256(str(args.seed).encode()).digest()
    supervised_per_pack = args.sequence_length - 1
    train_packs = args.train_tokens // supervised_per_pack
    validation_packs = args.validation_tokens // supervised_per_pack
    math_packs = min(train_packs - 1, (7 * train_packs + 5) // 10)
    train_counts = {"math": math_packs, "general": train_packs - math_packs}
    order = np.zeros(train_packs, dtype=np.uint8)
    order[math_packs:] = 1
    np.random.default_rng(order_seed).shuffle(order)
    np.save(staging / "train_order.npy", order, allow_pickle=False)
    training = np.lib.format.open_memmap(
        staging / "train.npy",
        mode="w+",
        dtype=np.uint32,
        shape=(train_packs, args.sequence_length),
    )
    validation = {
        domain: np.lib.format.open_memmap(
            staging / f"validation_{domain}.npy",
            mode="w+",
            dtype=np.uint32,
            shape=(validation_packs, args.sequence_length),
        )
        for domain in DOMAINS
    }
    source_counts = {domain: Counter() for domain in DOMAINS}
    with (staging / "documents.jsonl").open("w", encoding="utf-8") as audit:
        generators = [
            pack_domain(
                domain,
                parquet_documents(inputs[domain], np.random.default_rng(shard_seed)),
                {
                    "train": PackWriter(training, np.flatnonzero(order == domain_id)),
                    "validation": PackWriter(
                        validation[domain], range(validation_packs)
                    ),
                },
                source_counts[domain],
                benchmark,
                deduper,
                tokenizer,
                seed_salt,
                args.validation_percent,
                audit,
            )
            for domain_id, (domain, shard_seed) in enumerate(
                zip(DOMAINS, (math_seed, general_seed), strict=True)
            )
        ]
        for _ in zip_longest(*generators):
            pass
    training.flush()
    for array in validation.values():
        array.flush()
    files = {path.name: fingerprint(path) for path in sorted(staging.iterdir())}
    manifest = {
        "format_version": 1,
        "seed": args.seed,
        "sequence_length": args.sequence_length,
        "dtype": "uint32",
        "requested_tokens": {
            "train": args.train_tokens,
            "validation_per_domain": args.validation_tokens,
        },
        "loss_tokens_per_pack": supervised_per_pack,
        "train": {
            "packs": train_packs,
            "loss_tokens": train_packs * supervised_per_pack,
            "packs_by_domain": train_counts,
            "loss_tokens_by_domain": {
                domain: count * supervised_per_pack
                for domain, count in train_counts.items()
            },
        },
        "validation": {
            domain: {
                "packs": validation_packs,
                "loss_tokens": validation_packs * supervised_per_pack,
            }
            for domain in DOMAINS
        },
        "tokenizer": {
            "transformers_version": transformers.__version__,
            "eos_token_id": tokenizer.eos_token_id,
        },
        "normalization": "Unicode NFKC and casefold, collapse whitespace, and preserve punctuation. Original text is tokenized.",
        "validation_split": {
            "method": "seeded BLAKE2b bucket of normalized text SHA-256 before tokenization",
            "percentage": args.validation_percent,
        },
        "filtering": {
            "by_domain": dict(source_counts),
            "deduplication": dict(deduper.counts),
        },
        "packing": {
            "method": "Append EOS to each document, concatenate inside each source and split, and store full fixed-length blocks. One leading token per block is excluded from next-token loss.",
            "train_order": "train_order.npy contains source IDs for train.npy rows. Each source stream row maps to the same-index occurrence of its ID.",
            "domain_ids": {domain: index for index, domain in enumerate(DOMAINS)},
            "document_spans": "documents.jsonl uses zero-based file, row group and row indices. Token offsets are half-open and relative to each source/split stream.",
        },
        "inputs": provenance,
        "files": files,
    }
    (staging / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def main():
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{args.output.name}-", dir=args.output.parent)
    )
    try:
        manifest = prepare(args, staging)
        staging.rename(args.output)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "train": manifest["train"],
                "validation": manifest["validation"],
            }
        )
    )


if __name__ == "__main__":
    main()
