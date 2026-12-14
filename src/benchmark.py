"""Historical open-source bug-fix commit dataset & TP/FP/Precision/Recall evaluator."""

from __future__ import annotations

import time
from dataclasses import dataclass

from src.reviewer_agent import AgenticReviewer
from src.schemas import FindingCategory, ReviewFinding


@dataclass(frozen=True)
class ExpectedFinding:
    """Ground-truth expectation for a historical bug-fix commit."""

    category: FindingCategory
    line_number: int
    keywords: tuple[str, ...]
    line_tolerance: int = 3


@dataclass(frozen=True)
class BenchmarkCommit:
    """A historical open-source-style commit diff with ground-truth bugs."""

    commit_id: str
    repo: str
    title: str
    diff_text: str
    expected_findings: list[ExpectedFinding]


SAMPLE_DIFFS: dict[str, str] = {
    "Flask Auth + SQLi + Error Handling": """diff --git a/app/auth.py b/app/auth.py
--- a/app/auth.py
+++ b/app/auth.py
@@ -12,6 +12,24 @@ import sqlite3
+import subprocess
+import requests
+
+API_SECRET_KEY = "sk_live_hardcoded_demo_secret_12345"
+
+def authenticate_user(username, password, roles=[]):
+    conn = sqlite3.connect("users.db")
+    cursor = conn.cursor()
+    cursor.execute(f"SELECT id, role FROM users WHERE username = '{username}'")
+    row = cursor.fetchone()
+    if row == None:
+        return None
+    try:
+        resp = requests.post("https://audit.internal/login", json={"user": username}, verify=False)
+        subprocess.run(f"logger login {username}", shell=True)
+    except:
+        pass
+    print("Authenticated:", username)
+    return row
""",
    "YAML Deserialization & File Leak": """diff --git a/src/config_loader.py b/src/config_loader.py
--- a/src/config_loader.py
+++ b/src/config_loader.py
@@ -1,5 +1,16 @@
 import yaml
+import pickle
+
+def load_service_config(path):
+    fh = open(path, "r")
+    data = yaml.load(fh.read())
+    return data
+
+def restore_cache(blob):
+    try:
+        return pickle.loads(blob)
+    except Exception: pass
""",
}


HISTORICAL_BENCHMARK_COMMITS: list[BenchmarkCommit] = [
    BenchmarkCommit(
        commit_id="c1-sqli-auth",
        repo="oss-web/flask-auth-service",
        title="SQL injection & hardcoded secret in user lookup",
        diff_text="""diff --git a/auth/repository.py b/auth/repository.py
--- a/auth/repository.py
+++ b/auth/repository.py
@@ -10,3 +10,9 @@ import sqlite3
+JWT_SECRET_KEY = "super_secret_jwt_key_value"
+
+def find_user(cursor, email):
+    cursor.execute(f"SELECT * FROM accounts WHERE email = '{email}'")
+    return cursor.fetchone()
""",
        expected_findings=[
            ExpectedFinding(
                category=FindingCategory.SECURITY,
                line_number=10,
                keywords=("secret", "credential", "hardcoded"),
            ),
            ExpectedFinding(
                category=FindingCategory.SECURITY,
                line_number=13,
                keywords=("sql", "injection", "query"),
            ),
            ExpectedFinding(
                category=FindingCategory.MISSING_TESTS,
                line_number=12,
                keywords=("find_user", "test"),
            ),
        ],
    ),
    BenchmarkCommit(
        commit_id="c2-cmdi-shell",
        repo="oss-infra/deploy-runner",
        title="Shell command injection & silent exception swallow",
        diff_text="""diff --git a/runner/exec_task.py b/runner/exec_task.py
--- a/runner/exec_task.py
+++ b/runner/exec_task.py
@@ -5,3 +5,10 @@ import subprocess
+def run_hook(hook_cmd):
+    try:
+        subprocess.run(hook_cmd, shell=True)
+    except:
+        pass
""",
        expected_findings=[
            ExpectedFinding(
                category=FindingCategory.SECURITY,
                line_number=7,
                keywords=("command", "shell", "injection"),
            ),
            ExpectedFinding(
                category=FindingCategory.ERROR_HANDLING,
                line_number=8,
                keywords=("except", "bare"),
            ),
            ExpectedFinding(
                category=FindingCategory.MISSING_TESTS,
                line_number=5,
                keywords=("run_hook", "test"),
            ),
        ],
    ),
    BenchmarkCommit(
        commit_id="c3-deserial-yaml-pickle",
        repo="oss-data/pipeline-worker",
        title="Unsafe yaml.load & pickle.loads deserialization",
        diff_text="""diff --git a/worker/serializer.py b/worker/serializer.py
--- a/worker/serializer.py
+++ b/worker/serializer.py
@@ -1,2 +1,9 @@
+import pickle
+import yaml
+
+def decode_job(raw_yaml, raw_pickle):
+    cfg = yaml.load(raw_yaml)
+    payload = pickle.loads(raw_pickle)
+    return cfg, payload
""",
        expected_findings=[
            ExpectedFinding(
                category=FindingCategory.SECURITY,
                line_number=5,
                keywords=("yaml", "safeloader"),
            ),
            ExpectedFinding(
                category=FindingCategory.SECURITY,
                line_number=6,
                keywords=("pickle", "deserialization"),
            ),
            ExpectedFinding(
                category=FindingCategory.MISSING_TESTS,
                line_number=4,
                keywords=("decode_job", "test"),
            ),
        ],
    ),
    BenchmarkCommit(
        commit_id="c4-http-timeout-tls",
        repo="oss-sdk/webhook-client",
        title="Disabled TLS verification & missing HTTP timeout",
        diff_text="""diff --git a/client/webhook.py b/client/webhook.py
--- a/client/webhook.py
+++ b/client/webhook.py
@@ -3,3 +3,7 @@ import requests
+def send_event(url, body):
+    resp = requests.post(url, json=body, verify=False)
+    return resp.status_code
""",
        expected_findings=[
            ExpectedFinding(
                category=FindingCategory.SECURITY,
                line_number=4,
                keywords=("tls", "verify", "certificate"),
            ),
            ExpectedFinding(
                category=FindingCategory.ERROR_HANDLING,
                line_number=4,
                keywords=("timeout", "http"),
            ),
            ExpectedFinding(
                category=FindingCategory.MISSING_TESTS,
                line_number=3,
                keywords=("send_event", "test"),
            ),
        ],
    ),
    BenchmarkCommit(
        commit_id="c5-mutable-default-eval",
        repo="oss-utils/expr-helper",
        title="eval() RCE & mutable default argument",
        diff_text="""diff --git a/utils/evaluator.py b/utils/evaluator.py
--- a/utils/evaluator.py
+++ b/utils/evaluator.py
@@ -1,2 +1,7 @@
+def evaluate_rules(expr, history=[]):
+    result = eval(expr)
+    if result == None:
+        return history
+    history.append(result)
+    return history
""",
        expected_findings=[
            ExpectedFinding(
                category=FindingCategory.SUGGESTION,
                line_number=1,
                keywords=("mutable", "default"),
            ),
            ExpectedFinding(
                category=FindingCategory.SECURITY,
                line_number=2,
                keywords=("eval", "execution"),
            ),
            ExpectedFinding(
                category=FindingCategory.SUGGESTION,
                line_number=3,
                keywords=("none", "=="),
            ),
            ExpectedFinding(
                category=FindingCategory.MISSING_TESTS,
                line_number=1,
                keywords=("evaluate_rules", "test"),
            ),
        ],
    ),
]


def _matches_expected(finding: ReviewFinding, expected: ExpectedFinding) -> bool:
    if finding.category != expected.category:
        return False
    if abs(finding.line_number - expected.line_number) > expected.line_tolerance:
        return False
    haystack = f"{finding.title} {finding.description} {finding.recommendation}".lower()
    return any(kw.lower() in haystack for kw in expected.keywords)


@dataclass
class CommitBenchmarkResult:
    """Evaluation metrics for a single benchmark commit."""

    commit_id: str
    repo: str
    title: str
    expected_count: int
    predicted_count: int
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    fallback_rate: float
    latency_ms: float


@dataclass
class BenchmarkSummary:
    """Aggregate evaluation metrics across all historical commits."""

    results: list[CommitBenchmarkResult]
    total_tp: int
    total_fp: int
    total_fn: int
    micro_precision: float
    micro_recall: float
    micro_f1: float
    avg_fallback_rate: float
    total_latency_ms: float


def run_benchmark(
    reviewer: AgenticReviewer,
    commits: list[BenchmarkCommit] | None = None,
) -> BenchmarkSummary:
    """Evaluate an AgenticReviewer instance against historical bug-fix commits."""
    dataset = commits or HISTORICAL_BENCHMARK_COMMITS
    results: list[CommitBenchmarkResult] = []

    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_latency = 0.0

    for commit in dataset:
        t0 = time.perf_counter()
        report = reviewer.review_diff(commit.diff_text)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        total_latency += latency_ms

        matched_expected: set[int] = set()
        tp = 0
        fp = 0

        for pred in report.findings:
            matched_idx: int | None = None
            for idx, exp in enumerate(commit.expected_findings):
                if idx in matched_expected:
                    continue
                if _matches_expected(pred, exp):
                    matched_idx = idx
                    break
            if matched_idx is not None:
                matched_expected.add(matched_idx)
                tp += 1
            else:
                fp += 1

        fn = len(commit.expected_findings) - len(matched_expected)
        precision = round(tp / (tp + fp), 3) if (tp + fp) > 0 else 1.0
        recall = round(tp / (tp + fn), 3) if (tp + fn) > 0 else 1.0
        f1 = (
            round((2 * precision * recall) / (precision + recall), 3)
            if (precision + recall) > 0
            else 0.0
        )

        total_tp += tp
        total_fp += fp
        total_fn += fn

        results.append(
            CommitBenchmarkResult(
                commit_id=commit.commit_id,
                repo=commit.repo,
                title=commit.title,
                expected_count=len(commit.expected_findings),
                predicted_count=len(report.findings),
                tp=tp,
                fp=fp,
                fn=fn,
                precision=precision,
                recall=recall,
                f1=f1,
                fallback_rate=report.fallback_rate(),
                latency_ms=latency_ms,
            )
        )

    micro_p = (
        round(total_tp / (total_tp + total_fp), 3)
        if (total_tp + total_fp) > 0
        else 1.0
    )
    micro_r = (
        round(total_tp / (total_tp + total_fn), 3)
        if (total_tp + total_fn) > 0
        else 1.0
    )
    micro_f1 = (
        round((2 * micro_p * micro_r) / (micro_p + micro_r), 3)
        if (micro_p + micro_r) > 0
        else 0.0
    )
    avg_fb = (
        round(sum(r.fallback_rate for r in results) / len(results), 3)
        if results
        else 0.0
    )

    return BenchmarkSummary(
        results=results,
        total_tp=total_tp,
        total_fp=total_fp,
        total_fn=total_fn,
        micro_precision=micro_p,
        micro_recall=micro_r,
        micro_f1=micro_f1,
        avg_fallback_rate=avg_fb,
        total_latency_ms=round(total_latency, 2),
    )
