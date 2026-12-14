"""Unit tests for diff parsing, failure recovery, fallback analysis, and benchmark."""

from __future__ import annotations

from pathlib import Path

import pytest

from download_oss_model import resolve_target_dir
from src.benchmark import HISTORICAL_BENCHMARK_COMMITS, SAMPLE_DIFFS, run_benchmark
from src.diff_parser import DiffParseError, chunk_diff_files, parse_unified_diff
from src.local_oss_llm import (
    LLMBackendUnavailableError,
    LocalOSSLLM,
    MalformedLLMOutputError,
    OSSModelConfig,
    extract_json_payload,
)
from src.reviewer_agent import AgenticReviewer
from src.schemas import FindingCategory, Severity


def test_parse_unified_diff_and_line_anchors() -> None:
    diff_text = """diff --git a/app/auth.py b/app/auth.py
--- a/app/auth.py
+++ b/app/auth.py
@@ -1,3 +1,4 @@
 def a():
+    x = 1
     return x
@@ -20,3 +21,4 @@
 def b():
+    y = 2
     return y
"""
    files = parse_unified_diff(diff_text)
    assert len(files) == 1
    assert files[0].file_path == "app/auth.py"

    chunks = chunk_diff_files(files, max_lines_per_chunk=4)
    assert len(chunks) == 2
    for chunk in chunks:
        assert "[L" in chunk.anchored_text
        assert chunk.valid_line_numbers


def test_parse_empty_diff_raises() -> None:
    with pytest.raises(DiffParseError):
        parse_unified_diff("   \n  ")


def test_extract_json_payload_repairs_fences_and_trailing_commas() -> None:
    raw = """Here is the review:
```json
{
  "step_name": "1. Security Audit",
  "category": "Security",
  "findings": [],
}
```"""
    parsed = extract_json_payload(raw)
    assert parsed["category"] == "Security"
    assert parsed["findings"] == []


def test_extract_json_payload_rejects_garbage() -> None:
    with pytest.raises(MalformedLLMOutputError):
        extract_json_payload("not json at all")


def test_reviewer_fallback_only_mode() -> None:
    reviewer = AgenticReviewer(llm=None, use_llm=False)
    diff_text = next(iter(SAMPLE_DIFFS.values()))
    report = reviewer.review_diff(diff_text)

    assert report.backend_mode == "fallback_only"
    assert report.fallback_rate() == 1.0
    assert len(report.step_telemetry) == 4
    categories = {f.category for f in report.findings}
    assert FindingCategory.SECURITY in categories
    assert FindingCategory.ERROR_HANDLING in categories
    assert FindingCategory.MISSING_TESTS in categories
    assert FindingCategory.SUGGESTION in categories
    assert report.overall_risk_score > 0.0


class _FlakyThenValidLLM(LocalOSSLLM):
    """Test double that fails once with malformed output then returns valid JSON."""

    def __init__(self) -> None:
        super().__init__(OSSModelConfig(model_name_or_path="mock/qwen-coder"))
        self.calls = 0

    def generate_json(self, system_prompt: str, user_prompt: str):
        self.calls += 1
        if self.calls == 1:
            raise MalformedLLMOutputError("Simulated malformed JSON on first try")
        return (
            {
                "step_name": "mock",
                "category": "Security",
                "step_summary": "ok",
                "findings": [
                    {
                        "category": "Security",
                        "severity": "High",
                        "file_path": "app/auth.py",
                        "line_number": 9999,
                        "title": "Mocked LLM security finding",
                        "description": "Detected by mocked LLM after retry recovery.",
                        "recommendation": "Use parameterized query.",
                        "confidence": 0.9,
                    }
                ],
            },
            False,
        )


def test_reviewer_retries_and_recovers_with_line_snapping() -> None:
    llm = _FlakyThenValidLLM()
    reviewer = AgenticReviewer(llm=llm, use_llm=True, max_retries=2)
    diff_text = """diff --git a/app/auth.py b/app/auth.py
--- a/app/auth.py
+++ b/app/auth.py
@@ -1,2 +1,3 @@
 def ok():
+    return 1
     pass
"""
    report = reviewer.review_diff(diff_text)
    assert report.backend_mode == "local_hf"
    assert report.step_telemetry[0].retries == 1
    assert any(e.status == "retry_llm" for e in report.recovery_events)
    # Line 9999 should be snapped to a valid line in the hunk
    assert all(f.line_number in {1, 2, 3, 4} for f in report.findings)


class _AlwaysUnavailableLLM(LocalOSSLLM):
    def generate_json(self, system_prompt: str, user_prompt: str):
        raise LLMBackendUnavailableError("No GPU/transformers available")


def test_reviewer_falls_back_when_llm_unavailable() -> None:
    reviewer = AgenticReviewer(llm=_AlwaysUnavailableLLM(), use_llm=True, max_retries=1)
    report = reviewer.review_diff(next(iter(SAMPLE_DIFFS.values())))
    assert report.backend_mode == "fallback_only"
    assert report.fallback_rate() == 1.0
    assert len(report.findings) >= 4


def test_historical_benchmark_achieves_high_precision_and_recall() -> None:
    reviewer = AgenticReviewer(llm=None, use_llm=False)
    summary = run_benchmark(reviewer, HISTORICAL_BENCHMARK_COMMITS)
    assert len(summary.results) == len(HISTORICAL_BENCHMARK_COMMITS)
    assert summary.micro_precision >= 0.8
    assert summary.micro_recall >= 0.8
    assert summary.micro_f1 >= 0.8
    assert summary.avg_fallback_rate == 1.0


def test_resolve_target_dir() -> None:
    target = resolve_target_dir("Qwen/Qwen2.5-Coder-1.5B-Instruct", Path("models"))
    assert target == Path("models/Qwen2.5-Coder-1.5B-Instruct")
