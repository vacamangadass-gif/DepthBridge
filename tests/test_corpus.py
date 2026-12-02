import json

import pyarrow as pa
import pyarrow.parquet as pq

from depthbridge.corpus_filter import BenchmarkFilter, DocumentDeduper


def test_decontamination_uses_both_benchmarks_and_keeps_short_numeric_answers(tmp_path):
    gsm8k = tmp_path / "gsm8k.parquet"
    question = "Maya divides the old coins from her collection equally among exactly seven friends"
    pq.write_table(
        pa.table({"question": [question], "answer": ["The result is 42"]}),
        gsm8k,
    )
    math500 = tmp_path / "math500.jsonl"
    solution = (
        "Substitute the common difference into the recursive formula and subtract the "
        "initial term from both sides"
    )
    math500.write_text(
        json.dumps({"problem": "Find the term", "solution": solution, "answer": "42"})
        + "\n"
    )

    benchmark = BenchmarkFilter.from_files(gsm8k, math500)
    assert benchmark.match(f"Worksheet. {question.upper()}. End of question.")
    assert benchmark.match(f"Worked example. {solution}. Now simplify.")
    assert not benchmark.match("The result is 42.")


def test_cross_source_dedup_keeps_distinct_math_operators():
    deduper = DocumentDeduper()
    assert deduper.add("https://www.example.org/a?utm_source=math", "Evaluate 2 + 2.")
    assert not deduper.add("https://example.org/a/", "A duplicate URL")
    assert not deduper.add("https://other.example.org/q", "EVALUATE  2 + 2.")
    assert deduper.add("https://example.org/b", "Evaluate 2 - 2.")
