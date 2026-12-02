"""Deterministic benchmark decontamination and cross-source document deduplication."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from itertools import chain, islice
from pathlib import Path
from typing import Iterable, Iterator
from urllib.parse import parse_qsl, urlencode, urlsplit


_WORD = re.compile(r"[^\W_]+")
_BENCHMARK_GRAM = 13
_NEAR_BENCHMARK_GRAM = 5
_NEAR_PASSAGE_LENGTH = 48
_NEAR_PASSAGE_STRIDE = 24
_SKETCH_SIZE = 32
_INDEX_KEYS = 8
_DOCUMENT_GRAM = 5
_MIN_DOCUMENT_WORDS = 24


def _words(text: str) -> list[str]:
    return _WORD.findall(unicodedata.normalize("NFKC", text).casefold())


def normalize_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _grams(words: list[str], size: int) -> Iterator[tuple[str, ...]]:
    return (
        tuple(words[start : start + size]) for start in range(len(words) - size + 1)
    )


def _passages(words: list[str]) -> Iterator[list[str]]:
    yield words[:_NEAR_PASSAGE_LENGTH]
    for start in range(
        _NEAR_PASSAGE_STRIDE, len(words) - _NEAR_PASSAGE_STRIDE, _NEAR_PASSAGE_STRIDE
    ):
        yield words[start : start + _NEAR_PASSAGE_LENGTH]


class BenchmarkFilter:
    """Match exact 13-word spans and benchmark passages with 80% 5-gram containment."""

    def __init__(self, entries: Iterable[tuple[str, str, str]]):
        self._exact: dict[int, set[tuple[str, ...]]] = defaultdict(set)
        self._near: dict[tuple[str, ...], list[int]] = defaultdict(list)
        self._minimum_hits: list[int] = []
        for question, solution, answer in entries:
            self._index(_words(question), short_exact=True, near=True)
            self._index(_words(solution), short_exact=False, near=True)
            self._index(_words(answer), short_exact=False, near=False)

    def _index(self, words: list[str], *, short_exact: bool, near: bool) -> None:
        if len(words) >= _BENCHMARK_GRAM:
            self._exact[_BENCHMARK_GRAM].update(_grams(words, _BENCHMARK_GRAM))
        elif short_exact and len(words) >= 8:
            self._exact[len(words)].add(tuple(words))
        if not near or len(words) < _BENCHMARK_GRAM:
            return
        for passage in _passages(words):
            shingles = set(_grams(passage, _NEAR_BENCHMARK_GRAM))
            if len(shingles) < 8:
                continue
            index = len(self._minimum_hits)
            self._minimum_hits.append(max(8, (4 * len(shingles) + 4) // 5))
            for shingle in shingles:
                self._near[shingle].append(index)

    @classmethod
    def from_files(cls, gsm8k: Path, math500: Path) -> BenchmarkFilter:
        return cls(chain(_gsm8k_entries(gsm8k), _math500_entries(math500)))

    def match(self, text: str) -> bool:
        words = _words(text)
        for size, benchmark_grams in self._exact.items():
            if any(gram in benchmark_grams for gram in _grams(words, size)):
                return True

        hits: Counter[int] = Counter()
        matched_shingles = set()
        for shingle in _grams(words, _NEAR_BENCHMARK_GRAM):
            passages = self._near.get(shingle)
            if not passages or shingle in matched_shingles:
                continue
            matched_shingles.add(shingle)
            for index in passages:
                hits[index] += 1
                if hits[index] >= self._minimum_hits[index]:
                    return True
        return False


def _gsm8k_entries(path: Path) -> Iterator[tuple[str, str, str]]:
    import pyarrow.parquet as pq

    for batch in pq.ParquetFile(path).iter_batches(columns=["question", "answer"]):
        for row in batch.to_pylist():
            yield row["question"], row["answer"], ""


def _math500_entries(path: Path) -> Iterator[tuple[str, str, str]]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                yield row["problem"], row["solution"], row["answer"]


def _canonical_url(url: str | None) -> str:
    if not url or not url.strip():
        return ""
    url = url.strip()
    try:
        parts = urlsplit(url if "://" in url or url.startswith("//") else f"//{url}")
        host = (parts.hostname or "").casefold().rstrip(".").removeprefix("www.")
        port = parts.port
    except ValueError:
        return url
    if not host:
        return url
    if port is not None and (parts.scheme, port) not in {("http", 80), ("https", 443)}:
        host = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
    elif ":" in host:
        host = f"[{host}]"
    query = urlencode(
        sorted(
            (key, value)
            for key, value in parse_qsl(parts.query, keep_blank_values=True)
            if not key.casefold().startswith("utm_")
            and key.casefold() not in {"fbclid", "gclid"}
        )
    )
    return f"{host}{parts.path.rstrip('/')}" + (f"?{query}" if query else "")


def _document_sketch(words: list[str]) -> tuple[int, ...]:
    hashes = {
        int.from_bytes(
            hashlib.blake2b(" ".join(gram).encode(), digest_size=8).digest(), "big"
        )
        for gram in _grams(words, _DOCUMENT_GRAM)
    }
    return tuple(sorted(hashes)[:_SKETCH_SIZE])


def _near_duplicate(first: tuple[int, ...], second: tuple[int, ...]) -> bool:
    # The smallest hashes of the union are available from the two bottom-k sketches.
    # Their fraction present in both sketches estimates full shingle Jaccard similarity.
    union_sample = sorted(set(first).union(second))[:_SKETCH_SIZE]
    shared = set(first).intersection(second)
    return 5 * sum(value in shared for value in union_sample) >= 4 * len(union_sample)


class DocumentDeduper:
    """Keep the first representative of exact or probable near-duplicate documents.

    Reuse one instance across sources before splitting. The bounded sketches sample
    distinct five-word shingles and estimate Jaccard similarity at a threshold of 0.8.
    The inverted index uses eight sketch keys per document to find candidates.
    """

    def __init__(self) -> None:
        self._urls: set[str] = set()
        self._texts: set[bytes] = set()
        self._sketches: list[tuple[int, ...]] = []
        self._candidates: dict[int, list[int]] = defaultdict(list)
        self.counts: Counter[str] = Counter()

    def add(self, url: str | None, text: str) -> bool:
        words = _words(text)
        if not words:
            self.counts["empty_text"] += 1
            return False

        normalized_url = _canonical_url(url)
        digest = hashlib.blake2b(normalize_text(text).encode(), digest_size=16).digest()
        if normalized_url and normalized_url in self._urls:
            self.counts["exact_url"] += 1
            return False
        if digest in self._texts:
            self.counts["exact_text"] += 1
            return False

        if len(words) >= _MIN_DOCUMENT_WORDS:
            sketch = _document_sketch(words)
            if len(sketch) >= _MIN_DOCUMENT_WORDS - _DOCUMENT_GRAM + 1:
                candidates = set(
                    chain.from_iterable(
                        self._candidates.get(key, ())
                        for key in islice(sketch, _INDEX_KEYS)
                    )
                )
                if any(
                    _near_duplicate(sketch, self._sketches[index])
                    for index in sorted(candidates)
                ):
                    self.counts["near_duplicate"] += 1
                    return False
                index = len(self._sketches)
                self._sketches.append(sketch)
                for key in islice(sketch, _INDEX_KEYS):
                    self._candidates[key].append(index)

        if normalized_url:
            self._urls.add(normalized_url)
        self._texts.add(digest)
        self.counts["retained"] += 1
        return True
