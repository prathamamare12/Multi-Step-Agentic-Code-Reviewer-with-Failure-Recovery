"""Strict Pydantic v2 schemas for the Multi-Step Agentic Code Reviewer."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator


class FindingCategory(str, Enum):
    """Categories corresponding to the 4-step agentic review pipeline."""

    SECURITY = "Security"
    ERROR_HANDLING = "Error Handling"
    MISSING_TESTS = "Missing Tests"
    SUGGESTION = "Suggestion"


class Severity(str, Enum):
    """Severity levels for review findings."""

    CRITICAL = "Critical"
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"
    INFO = "Info"


SEVERITY_WEIGHTS: dict[Severity, float] = {
    Severity.CRITICAL: 25.0,
    Severity.HIGH: 15.0,
    Severity.MEDIUM: 7.0,
    Severity.LOW: 3.0,
    Severity.INFO: 1.0,
}


class ReviewFinding(BaseModel):
    """A single validated code review finding anchored to a diff line."""

    finding_id: str = Field(default_factory=lambda: uuid4().hex[:8])
    category: FindingCategory
    severity: Severity
    file_path: str = Field(min_length=1)
    line_number: int = Field(ge=1)
    title: str = Field(min_length=3, max_length=160)
    description: str = Field(min_length=10)
    recommendation: str = Field(min_length=5)
    code_snippet: Optional[str] = None
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    source: Literal["llm", "fallback"] = "llm"

    @field_validator("file_path", "title", "description", "recommendation")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be blank.")
        return cleaned


class StepReviewOutput(BaseModel):
    """Structured output expected from a single review step."""

    step_name: str = Field(min_length=1)
    category: FindingCategory
    findings: list[ReviewFinding] = Field(default_factory=list)
    step_summary: str = Field(default="")


class RecoveryEvent(BaseModel):
    """Telemetry record for an LLM call, repair, retry, or fallback event."""

    step_name: str
    chunk_index: int = Field(ge=0)
    attempt: int = Field(ge=1)
    status: Literal[
        "success",
        "repaired_json",
        "retry_llm",
        "fallback_triggered",
        "fault_injected",
    ]
    error_type: Optional[str] = None
    detail: str
    latency_ms: float = Field(default=0.0, ge=0.0)


class StepTelemetry(BaseModel):
    """Aggregated telemetry for one of the 4 review steps."""

    step_name: str
    category: FindingCategory
    chunks_processed: int = Field(ge=0)
    llm_attempts: int = Field(ge=0)
    retries: int = Field(ge=0)
    fallbacks: int = Field(ge=0)
    findings_count: int = Field(ge=0)
    duration_ms: float = Field(default=0.0, ge=0.0)
    used_fallback: bool = False
    events: list[RecoveryEvent] = Field(default_factory=list)


class FinalReviewReport(BaseModel):
    """Complete validated report produced by the 4-step reviewer orchestrator."""

    report_id: str = Field(default_factory=lambda: uuid4().hex[:12])
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    model_used: str
    backend_mode: Literal["local_hf", "fallback_only", "hybrid_with_fallback"]
    files_reviewed: list[str] = Field(default_factory=list)
    total_hunks: int = Field(default=0, ge=0)
    total_added_lines: int = Field(default=0, ge=0)
    findings: list[ReviewFinding] = Field(default_factory=list)
    step_telemetry: list[StepTelemetry] = Field(default_factory=list)
    recovery_events: list[RecoveryEvent] = Field(default_factory=list)
    overall_risk_score: float = Field(default=0.0, ge=0.0, le=100.0)
    summary: str = Field(default="")

    def severity_counts(self) -> dict[str, int]:
        """Return counts of findings keyed by severity label."""
        counts = {sev.value: 0 for sev in Severity}
        for finding in self.findings:
            counts[finding.severity.value] += 1
        return counts

    def category_counts(self) -> dict[str, int]:
        """Return counts of findings keyed by category label."""
        counts = {cat.value: 0 for cat in FindingCategory}
        for finding in self.findings:
            counts[finding.category.value] += 1
        return counts

    def fallback_rate(self) -> float:
        """Return fraction of steps that required deterministic fallback."""
        if not self.step_telemetry:
            return 0.0
        fallback_steps = sum(1 for step in self.step_telemetry if step.used_fallback)
        return round(fallback_steps / len(self.step_telemetry), 3)
