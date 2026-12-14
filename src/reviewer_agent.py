"""4-step agentic code reviewer orchestrator with failure recovery."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Callable

from pydantic import ValidationError

from src.diff_parser import DiffChunk, DiffFile, chunk_diff_files, parse_unified_diff
from src.fallback_analyzer import analyze_chunk_fallback
from src.local_oss_llm import (
    LLMBackendUnavailableError,
    LocalOSSLLM,
    MalformedLLMOutputError,
)
from src.schemas import (
    SEVERITY_WEIGHTS,
    FindingCategory,
    FinalReviewReport,
    RecoveryEvent,
    ReviewFinding,
    Severity,
    StepReviewOutput,
    StepTelemetry,
)


@dataclass(frozen=True)
class ReviewStepSpec:
    """Definition of one step in the 4-step review pipeline."""

    step_name: str
    category: FindingCategory
    focus_instructions: str


REVIEW_STEPS: list[ReviewStepSpec] = [
    ReviewStepSpec(
        step_name="1. Security Audit",
        category=FindingCategory.SECURITY,
        focus_instructions=(
            "Identify security vulnerabilities in added/modified lines: SQL injection, "
            "command injection (shell=True, os.system), eval/exec, insecure pickle/yaml "
            "deserialization, hardcoded secrets/tokens, disabled TLS verification, and "
            "weak cryptography."
        ),
    ),
    ReviewStepSpec(
        step_name="2. Error Handling & Edge Cases",
        category=FindingCategory.ERROR_HANDLING,
        focus_instructions=(
            "Identify fragile error handling and edge cases: bare except clauses, "
            "silently swallowed exceptions (except: pass), missing timeouts on network "
            "calls, unclosed file handles, and unchecked None/empty states."
        ),
    ),
    ReviewStepSpec(
        step_name="3. Missing Tests & Verification",
        category=FindingCategory.MISSING_TESTS,
        focus_instructions=(
            "Identify newly added public functions, classes, or critical branches that "
            "lack corresponding unit tests or edge-case test coverage in the diff."
        ),
    ),
    ReviewStepSpec(
        step_name="4. Code Quality & Suggestions",
        category=FindingCategory.SUGGESTION,
        focus_instructions=(
            "Identify maintainability and Pythonic improvements: mutable default "
            "arguments, leftover debug print() calls, wildcard imports, non-idiomatic "
            "None comparisons, and clarity/typing improvements."
        ),
    ),
]


def _build_prompts(step: ReviewStepSpec, chunk: DiffChunk) -> tuple[str, str]:
    system_prompt = (
        "You are a senior staff software engineer performing a focused code review. "
        "Respond ONLY with valid JSON matching this schema:\n"
        "{\n"
        f'  "step_name": "{step.step_name}",\n'
        f'  "category": "{step.category.value}",\n'
        '  "step_summary": "short summary",\n'
        '  "findings": [\n'
        "    {\n"
        f'      "category": "{step.category.value}",\n'
        '      "severity": "Critical|High|Medium|Low|Info",\n'
        f'      "file_path": "{chunk.file_path}",\n'
        '      "line_number": 12,\n'
        '      "title": "concise title",\n'
        '      "description": "what is wrong and why",\n'
        '      "recommendation": "actionable fix",\n'
        '      "confidence": 0.9\n'
        "    }\n"
        "  ]\n"
        "}\n"
        "Only cite line_number values that appear in [L#] anchors in the diff."
    )
    user_prompt = (
        f"Review Focus: {step.focus_instructions}\n\n"
        f"Diff Chunk:\n{chunk.anchored_text}"
    )
    return system_prompt, user_prompt


def _anchor_line_number(line_num: int, valid_lines: set[int]) -> int:
    """Snap an out-of-range line number to the nearest valid [L#] anchor."""
    if not valid_lines:
        return max(1, line_num)
    if line_num in valid_lines:
        return line_num
    return min(valid_lines, key=lambda candidate: abs(candidate - line_num))


def _compute_risk_score(findings: list[ReviewFinding]) -> float:
    if not findings:
        return 0.0
    total = sum(SEVERITY_WEIGHTS[f.severity] * f.confidence for f in findings)
    return round(min(100.0, total), 1)


def _deduplicate_findings(findings: list[ReviewFinding]) -> list[ReviewFinding]:
    seen: set[tuple[str, str, int, str]] = set()
    unique: list[ReviewFinding] = []
    for f in findings:
        key = (f.category.value, f.file_path, f.line_number, f.title.lower())
        if key not in seen:
            seen.add(key)
            unique.append(f)
    severity_order = {
        Severity.CRITICAL: 0,
        Severity.HIGH: 1,
        Severity.MEDIUM: 2,
        Severity.LOW: 3,
        Severity.INFO: 4,
    }
    unique.sort(key=lambda item: (severity_order[item.severity], item.file_path, item.line_number))
    return unique


class AgenticReviewer:
    """4-step agentic reviewer with schema validation, retries, and AST/Regex fallback."""

    def __init__(
        self,
        llm: LocalOSSLLM | None = None,
        use_llm: bool = True,
        max_retries: int = 2,
        max_lines_per_chunk: int = 80,
    ) -> None:
        self.llm = llm
        self.use_llm = use_llm and llm is not None
        self.max_retries = max(0, max_retries)
        self.max_lines_per_chunk = max_lines_per_chunk

    def review_diff(
        self,
        diff_text: str,
        progress_callback: Callable[[int, int, str], None] | None = None,
    ) -> FinalReviewReport:
        """Run the 4-step review pipeline over a unified Git diff."""
        diff_files: list[DiffFile] = parse_unified_diff(diff_text)
        chunks: list[DiffChunk] = chunk_diff_files(
            diff_files, max_lines_per_chunk=self.max_lines_per_chunk
        )

        all_findings: list[ReviewFinding] = []
        all_telemetry: list[StepTelemetry] = []
        all_events: list[RecoveryEvent] = []
        any_llm_success = False
        any_fallback_used = False

        total_steps = len(REVIEW_STEPS)
        for idx, step in enumerate(REVIEW_STEPS):
            if progress_callback is not None:
                progress_callback(idx, total_steps, step.step_name)

            step_start = time.perf_counter()
            step_findings: list[ReviewFinding] = []
            step_events: list[RecoveryEvent] = []
            llm_attempts = 0
            retries = 0
            fallbacks = 0

            for chunk in chunks:
                if not self.use_llm or self.llm is None:
                    t0 = time.perf_counter()
                    fb_findings = analyze_chunk_fallback(
                        chunk, step.category, all_files=diff_files
                    )
                    latency = (time.perf_counter() - t0) * 1000.0
                    fallbacks += 1
                    any_fallback_used = True
                    step_findings.extend(fb_findings)
                    step_events.append(
                        RecoveryEvent(
                            step_name=step.step_name,
                            chunk_index=chunk.chunk_index,
                            attempt=1,
                            status="fallback_triggered",
                            detail=(
                                "Deterministic AST/Regex engine executed directly "
                                f"(found {len(fb_findings)} issue(s))."
                            ),
                            latency_ms=round(latency, 2),
                        )
                    )
                    continue

                chunk_succeeded = False
                system_prompt, user_prompt = _build_prompts(step, chunk)

                for attempt in range(1, self.max_retries + 2):
                    llm_attempts += 1
                    t0 = time.perf_counter()
                    try:
                        raw_dict, was_repaired = self.llm.generate_json(
                            system_prompt, user_prompt
                        )
                        raw_dict.setdefault("step_name", step.step_name)
                        raw_dict.setdefault("category", step.category.value)
                        for item in raw_dict.get("findings", []):
                            if isinstance(item, dict):
                                item.setdefault("category", step.category.value)
                                item.setdefault("file_path", chunk.file_path)
                                item["source"] = "llm"
                                if isinstance(item.get("line_number"), int):
                                    item["line_number"] = _anchor_line_number(
                                        item["line_number"], chunk.valid_line_numbers
                                    )

                        validated = StepReviewOutput.model_validate(raw_dict)
                        latency = (time.perf_counter() - t0) * 1000.0
                        step_findings.extend(validated.findings)
                        any_llm_success = True
                        chunk_succeeded = True
                        step_events.append(
                            RecoveryEvent(
                                step_name=step.step_name,
                                chunk_index=chunk.chunk_index,
                                attempt=attempt,
                                status="repaired_json" if was_repaired else "success",
                                detail=(
                                    f"Validated {len(validated.findings)} finding(s)"
                                    + (" after JSON repair." if was_repaired else ".")
                                ),
                                latency_ms=round(latency, 2),
                            )
                        )
                        break

                    except LLMBackendUnavailableError as exc:
                        latency = (time.perf_counter() - t0) * 1000.0
                        step_events.append(
                            RecoveryEvent(
                                step_name=step.step_name,
                                chunk_index=chunk.chunk_index,
                                attempt=attempt,
                                status="fallback_triggered",
                                error_type="LLMBackendUnavailableError",
                                detail=str(exc),
                                latency_ms=round(latency, 2),
                            )
                        )
                        break

                    except (MalformedLLMOutputError, ValidationError, json.JSONDecodeError) as exc:
                        latency = (time.perf_counter() - t0) * 1000.0
                        is_fault = "Simulated fault injection" in str(exc)
                        if attempt <= self.max_retries:
                            retries += 1
                            step_events.append(
                                RecoveryEvent(
                                    step_name=step.step_name,
                                    chunk_index=chunk.chunk_index,
                                    attempt=attempt,
                                    status="fault_injected" if is_fault else "retry_llm",
                                    error_type=type(exc).__name__,
                                    detail=f"Attempt {attempt} failed; retrying. ({str(exc)[:140]})",
                                    latency_ms=round(latency, 2),
                                )
                            )
                            user_prompt = (
                                f"{user_prompt}\n\nPREVIOUS OUTPUT INVALID: {str(exc)[:200]}. "
                                "Return ONLY valid JSON matching StepReviewOutput."
                            )
                        else:
                            step_events.append(
                                RecoveryEvent(
                                    step_name=step.step_name,
                                    chunk_index=chunk.chunk_index,
                                    attempt=attempt,
                                    status="fault_injected" if is_fault else "retry_llm",
                                    error_type=type(exc).__name__,
                                    detail=f"Retries exhausted on attempt {attempt}. ({str(exc)[:140]})",
                                    latency_ms=round(latency, 2),
                                )
                            )

                if not chunk_succeeded:
                    t0 = time.perf_counter()
                    fb_findings = analyze_chunk_fallback(
                        chunk, step.category, all_files=diff_files
                    )
                    latency = (time.perf_counter() - t0) * 1000.0
                    fallbacks += 1
                    any_fallback_used = True
                    step_findings.extend(fb_findings)
                    step_events.append(
                        RecoveryEvent(
                            step_name=step.step_name,
                            chunk_index=chunk.chunk_index,
                            attempt=self.max_retries + 1,
                            status="fallback_triggered",
                            detail=(
                                "Graceful fallback to AST/Regex engine "
                                f"(found {len(fb_findings)} issue(s))."
                            ),
                            latency_ms=round(latency, 2),
                        )
                    )

            step_duration = (time.perf_counter() - step_start) * 1000.0
            all_findings.extend(step_findings)
            all_events.extend(step_events)
            all_telemetry.append(
                StepTelemetry(
                    step_name=step.step_name,
                    category=step.category,
                    chunks_processed=len(chunks),
                    llm_attempts=llm_attempts,
                    retries=retries,
                    fallbacks=fallbacks,
                    findings_count=len(step_findings),
                    duration_ms=round(step_duration, 2),
                    used_fallback=fallbacks > 0,
                    events=step_events,
                )
            )

        if progress_callback is not None:
            progress_callback(total_steps, total_steps, "Review complete")

        deduped = _deduplicate_findings(all_findings)
        risk_score = _compute_risk_score(deduped)

        if any_llm_success and any_fallback_used:
            backend_mode = "hybrid_with_fallback"
        elif any_llm_success:
            backend_mode = "local_hf"
        else:
            backend_mode = "fallback_only"

        model_used = (
            self.llm.config.model_name_or_path
            if (self.use_llm and self.llm is not None)
            else "Deterministic AST/Regex Fallback Engine"
        )

        total_hunks = sum(len(f.hunks) for f in diff_files)
        total_added = sum(f.added_line_count for f in diff_files)
        summary = (
            f"Reviewed {len(diff_files)} file(s) ({total_hunks} hunk(s), {total_added} added lines) "
            f"across 4 agentic steps. Found {len(deduped)} issue(s) with an overall risk score "
            f"of {risk_score}/100."
        )

        return FinalReviewReport(
            model_used=model_used,
            backend_mode=backend_mode,
            files_reviewed=[f.file_path for f in diff_files],
            total_hunks=total_hunks,
            total_added_lines=total_added,
            findings=deduped,
            step_telemetry=all_telemetry,
            recovery_events=all_events,
            overall_risk_score=risk_score,
            summary=summary,
        )
