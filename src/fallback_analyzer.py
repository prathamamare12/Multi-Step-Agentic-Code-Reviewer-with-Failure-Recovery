"""Deterministic AST & Regex static analyzer for graceful fallback."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass

from src.diff_parser import DiffChunk, DiffFile
from src.schemas import FindingCategory, ReviewFinding, Severity


@dataclass(frozen=True)
class RegexRule:
    """A deterministic pattern rule for static diff inspection."""

    rule_id: str
    category: FindingCategory
    severity: Severity
    pattern: re.Pattern[str]
    title: str
    description: str
    recommendation: str
    confidence: float = 0.88


STATIC_RULES: list[RegexRule] = [
    # --- Security ---
    RegexRule(
        rule_id="SEC-SQLI",
        category=FindingCategory.SECURITY,
        severity=Severity.CRITICAL,
        pattern=re.compile(
            r"""(?:execute|executemany|raw)\s*\(\s*(?:f["']|["'].*%s|.*\+\s*\w+)""",
            re.IGNORECASE,
        ),
        title="Potential SQL injection via dynamic query formatting",
        description=(
            "Database query appears to interpolate variables directly using f-strings, "
            "% formatting, or string concatenation."
        ),
        recommendation=(
            "Use parameterized queries (e.g., cursor.execute(sql, (param,))) instead "
            "of string interpolation."
        ),
        confidence=0.93,
    ),
    RegexRule(
        rule_id="SEC-CMDI",
        category=FindingCategory.SECURITY,
        severity=Severity.CRITICAL,
        pattern=re.compile(
            r"""(?:subprocess\.\w+\(.*shell\s*=\s*True|os\.system\s*\()"""
        ),
        title="Command injection risk via shell execution",
        description=(
            "Executing OS commands with shell=True or os.system allows shell "
            "metacharacter injection if any input is user-controlled."
        ),
        recommendation=(
            "Pass an argument list to subprocess.run(..., shell=False) and validate "
            "inputs strictly."
        ),
        confidence=0.92,
    ),
    RegexRule(
        rule_id="SEC-EVAL",
        category=FindingCategory.SECURITY,
        severity=Severity.CRITICAL,
        pattern=re.compile(r"""\b(?:eval|exec)\s*\("""),
        title="Unsafe dynamic code execution (eval/exec)",
        description=(
            "Calling eval() or exec() on untrusted or dynamic strings enables "
            "arbitrary code execution."
        ),
        recommendation=(
            "Replace eval() with ast.literal_eval() for literals or explicit "
            "dispatch mappings."
        ),
        confidence=0.91,
    ),
    RegexRule(
        rule_id="SEC-PICKLE",
        category=FindingCategory.SECURITY,
        severity=Severity.HIGH,
        pattern=re.compile(r"""\bpickle\.loads?\s*\("""),
        title="Insecure deserialization with pickle",
        description=(
            "Deserializing untrusted data with pickle can trigger arbitrary code "
            "execution during unpickling."
        ),
        recommendation="Use JSON or a schema-validated format for untrusted payloads.",
        confidence=0.9,
    ),
    RegexRule(
        rule_id="SEC-YAML",
        category=FindingCategory.SECURITY,
        severity=Severity.HIGH,
        pattern=re.compile(r"""\byaml\.load\s*\((?!.*Loader\s*=\s*yaml\.SafeLoader)"""),
        title="Unsafe yaml.load() without SafeLoader",
        description=(
            "yaml.load() without SafeLoader can construct arbitrary Python objects "
            "from untrusted YAML input."
        ),
        recommendation="Use yaml.safe_load(...) or pass Loader=yaml.SafeLoader.",
        confidence=0.9,
    ),
    RegexRule(
        rule_id="SEC-SECRET",
        category=FindingCategory.SECURITY,
        severity=Severity.HIGH,
        pattern=re.compile(
            r"""(?:api_key|secret_key|password|passwd|access_token|private_key)\s*=\s*["'][^"']{6,}["']""",
            re.IGNORECASE,
        ),
        title="Hardcoded credential or secret in source code",
        description=(
            "A sensitive credential literal appears hardcoded in the diff, risking "
            "exposure in version control."
        ),
        recommendation=(
            "Load secrets from environment variables (os.environ) or a dedicated "
            "secrets manager."
        ),
        confidence=0.86,
    ),
    RegexRule(
        rule_id="SEC-TLS",
        category=FindingCategory.SECURITY,
        severity=Severity.HIGH,
        pattern=re.compile(r"""verify\s*=\s*False"""),
        title="TLS certificate verification disabled",
        description=(
            "Setting verify=False disables SSL/TLS certificate validation and "
            "exposes traffic to man-in-the-middle attacks."
        ),
        recommendation="Keep verify=True and configure a custom CA bundle if needed.",
        confidence=0.9,
    ),
    RegexRule(
        rule_id="SEC-HASH",
        category=FindingCategory.SECURITY,
        severity=Severity.MEDIUM,
        pattern=re.compile(r"""\bhashlib\.(?:md5|sha1)\s*\("""),
        title="Weak cryptographic hash algorithm (MD5/SHA-1)",
        description=(
            "MD5 and SHA-1 are vulnerable to collision attacks and unsuitable for "
            "security-sensitive hashing."
        ),
        recommendation="Use hashlib.sha256() or argon2/bcrypt for password hashing.",
        confidence=0.82,
    ),
    # --- Error Handling ---
    RegexRule(
        rule_id="ERR-BARE-EXCEPT",
        category=FindingCategory.ERROR_HANDLING,
        severity=Severity.HIGH,
        pattern=re.compile(r"""^\s*except\s*:\s*$"""),
        title="Bare except clause catches system-exiting exceptions",
        description=(
            "A bare 'except:' catches KeyboardInterrupt, SystemExit, and masks "
            "unexpected bugs."
        ),
        recommendation=(
            "Catch specific exception types (e.g., except ValueError as exc:) and "
            "log or re-raise."
        ),
        confidence=0.95,
    ),
    RegexRule(
        rule_id="ERR-SILENT-PASS",
        category=FindingCategory.ERROR_HANDLING,
        severity=Severity.MEDIUM,
        pattern=re.compile(r"""^\s*except\b.*:\s*(?:pass|\.\.\.)\s*$"""),
        title="Exception caught and silently ignored",
        description=(
            "Swallowing exceptions inline hides failures and makes debugging "
            "production incidents difficult."
        ),
        recommendation="Log the exception with context or handle the failure explicitly.",
        confidence=0.88,
    ),
    RegexRule(
        rule_id="ERR-HTTP-TIMEOUT",
        category=FindingCategory.ERROR_HANDLING,
        severity=Severity.MEDIUM,
        pattern=re.compile(
            r"""\brequests\.(?:get|post|put|delete|patch|request)\s*\((?!.*timeout\s*=)"""
        ),
        title="Outbound HTTP request missing timeout parameter",
        description=(
            "Calling requests without a timeout can hang worker threads indefinitely "
            "when upstream services stall."
        ),
        recommendation="Pass an explicit timeout=(connect, read) or timeout=10.",
        confidence=0.87,
    ),
    RegexRule(
        rule_id="ERR-OPEN-NO-WITH",
        category=FindingCategory.ERROR_HANDLING,
        severity=Severity.LOW,
        pattern=re.compile(r"""^(?!.*\bwith\b).*=\s*open\s*\("""),
        title="File opened without a context manager",
        description=(
            "Opening a file outside a 'with' statement risks leaking file descriptors "
            "if an exception occurs before close()."
        ),
        recommendation="Wrap open(...) in a 'with open(...) as handle:' block.",
        confidence=0.83,
    ),
    # --- Suggestions ---
    RegexRule(
        rule_id="SUG-MUTABLE-DEFAULT",
        category=FindingCategory.SUGGESTION,
        severity=Severity.MEDIUM,
        pattern=re.compile(r"""def\s+\w+\s*\([^)]*=\s*(?:\[\]|\{\})"""),
        title="Mutable default argument in function signature",
        description=(
            "Using [] or {} as a default parameter shares state across all calls "
            "and causes subtle bugs."
        ),
        recommendation=(
            "Default to None and initialize inside the function body: "
            "'items = [] if items is None else items'."
        ),
        confidence=0.94,
    ),
    RegexRule(
        rule_id="SUG-PRINT",
        category=FindingCategory.SUGGESTION,
        severity=Severity.LOW,
        pattern=re.compile(r"""^\s*print\s*\("""),
        title="Debug print() statement left in code",
        description=(
            "Direct print() calls bypass structured logging levels and clutter "
            "standard output."
        ),
        recommendation="Replace print() with a configured logger (logging.getLogger).",
        confidence=0.78,
    ),
    RegexRule(
        rule_id="SUG-NONE-EQ",
        category=FindingCategory.SUGGESTION,
        severity=Severity.LOW,
        pattern=re.compile(r"""(?:==|!=)\s*None\b"""),
        title="Non-idiomatic None comparison using == or !=",
        description="PEP 8 recommends identity checks ('is None' / 'is not None').",
        recommendation="Replace '== None' with 'is None' (or 'is not None').",
        confidence=0.9,
    ),
    RegexRule(
        rule_id="SUG-STAR-IMPORT",
        category=FindingCategory.SUGGESTION,
        severity=Severity.LOW,
        pattern=re.compile(r"""^\s*from\s+\S+\s+import\s+\*"""),
        title="Wildcard import pollutes module namespace",
        description=(
            "'from module import *' obscures symbol origins and can silently "
            "shadow local names."
        ),
        recommendation="Import only the specific symbols needed.",
        confidence=0.88,
    ),
]

DEF_OR_CLASS_RE = re.compile(r"""^\s*(?:async\s+def|def|class)\s+(\w+)\s*\(""")


def _is_test_file(file_path: str) -> bool:
    lower = file_path.lower().replace("\\", "/")
    name = lower.split("/")[-1]
    return (
        name.startswith("test_")
        or name.endswith("_test.py")
        or "/tests/" in f"/{lower}"
    )


def _ast_inspect_python_chunk(
    chunk: DiffChunk, category: FindingCategory
) -> list[ReviewFinding]:
    """Run lightweight Python AST inspection on added/context lines if parseable."""
    findings: list[ReviewFinding] = []
    if not chunk.file_path.endswith(".py"):
        return findings

    # Build a line-aligned reconstruction of the chunk's new lines
    line_map: dict[int, str] = {}
    for hunk in chunk.hunks:
        for dl in hunk.lines:
            if dl.new_line is not None:
                line_map[dl.new_line] = dl.content

    if not line_map:
        return findings

    ordered_nums = sorted(line_map.keys())
    # Reconstruct contiguous snippet; dedent if needed for AST parsing
    snippet_lines = [line_map[n] for n in ordered_nums]
    raw_snippet = "\n".join(snippet_lines)
    try:
        tree = ast.parse(raw_snippet)
    except SyntaxError:
        return findings

    added_line_nums = {dl.new_line for dl in chunk.added_lines if dl.new_line}

    for node in ast.walk(tree):
        lineno_idx = getattr(node, "lineno", None)
        if lineno_idx is None or lineno_idx - 1 >= len(ordered_nums):
            continue
        actual_line = ordered_nums[lineno_idx - 1]
        if actual_line not in added_line_nums:
            continue

        if (
            category == FindingCategory.ERROR_HANDLING
            and isinstance(node, ast.ExceptHandler)
            and len(node.body) == 1
            and isinstance(node.body[0], ast.Pass)
        ):
            findings.append(
                ReviewFinding(
                    category=FindingCategory.ERROR_HANDLING,
                    severity=Severity.HIGH,
                    file_path=chunk.file_path,
                    line_number=actual_line,
                    title="AST: Silent exception swallow (except ...: pass)",
                    description=(
                        "An exception handler contains only 'pass', silently discarding "
                        "runtime errors."
                    ),
                    recommendation=(
                        "Log the exception or re-raise a domain-specific error."
                    ),
                    code_snippet=line_map.get(actual_line, "").strip(),
                    confidence=0.95,
                    source="fallback",
                )
            )

        if category == FindingCategory.SUGGESTION and isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            for default in node.args.defaults + node.args.kw_defaults:
                if isinstance(default, (ast.List, ast.Dict, ast.Set)):
                    findings.append(
                        ReviewFinding(
                            category=FindingCategory.SUGGESTION,
                            severity=Severity.MEDIUM,
                            file_path=chunk.file_path,
                            line_number=actual_line,
                            title=f"AST: Mutable default argument in '{node.name}'",
                            description=(
                                f"Function '{node.name}' defines a mutable default "
                                "literal, which is shared across invocations."
                            ),
                            recommendation=(
                                "Use None as the default and allocate inside the function."
                            ),
                            code_snippet=line_map.get(actual_line, "").strip(),
                            confidence=0.96,
                            source="fallback",
                        )
                    )
                    break

    return findings


def analyze_chunk_fallback(
    chunk: DiffChunk,
    category: FindingCategory,
    all_files: list[DiffFile] | None = None,
) -> list[ReviewFinding]:
    """Deterministically analyze a diff chunk for a specific review category."""
    findings: list[ReviewFinding] = []
    seen_keys: set[tuple[int, str]] = set()

    # 1. Regex rules on added lines
    for diff_line in chunk.added_lines:
        if diff_line.new_line is None:
            continue
        for rule in STATIC_RULES:
            if rule.category != category:
                continue
            if rule.pattern.search(diff_line.content):
                key = (diff_line.new_line, rule.title)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                findings.append(
                    ReviewFinding(
                        category=rule.category,
                        severity=rule.severity,
                        file_path=chunk.file_path,
                        line_number=diff_line.new_line,
                        title=rule.title,
                        description=rule.description,
                        recommendation=rule.recommendation,
                        code_snippet=diff_line.content.strip(),
                        confidence=rule.confidence,
                        source="fallback",
                    )
                )

    # 2. AST checks
    for ast_finding in _ast_inspect_python_chunk(chunk, category):
        key = (ast_finding.line_number, ast_finding.title)
        if key not in seen_keys:
            seen_keys.add(key)
            findings.append(ast_finding)

    # 3. Missing Tests heuristic
    if category == FindingCategory.MISSING_TESTS and not _is_test_file(
        chunk.file_path
    ):
        has_test_file_in_diff = any(
            _is_test_file(f.file_path) for f in (all_files or [])
        )
        if not has_test_file_in_diff:
            for diff_line in chunk.added_lines:
                if diff_line.new_line is None:
                    continue
                match = DEF_OR_CLASS_RE.match(diff_line.content)
                if match:
                    symbol = match.group(1)
                    if symbol.startswith("_"):
                        continue
                    title = f"New public symbol '{symbol}' lacks accompanying tests"
                    key = (diff_line.new_line, title)
                    if key not in seen_keys:
                        seen_keys.add(key)
                        findings.append(
                            ReviewFinding(
                                category=FindingCategory.MISSING_TESTS,
                                severity=Severity.MEDIUM,
                                file_path=chunk.file_path,
                                line_number=diff_line.new_line,
                                title=title,
                                description=(
                                    f"'{symbol}' was added in {chunk.file_path} without "
                                    "any corresponding test file changes in this diff."
                                ),
                                recommendation=(
                                    f"Add unit tests covering '{symbol}' happy paths and "
                                    "edge/error cases."
                                ),
                                code_snippet=diff_line.content.strip(),
                                confidence=0.82,
                                source="fallback",
                            )
                        )

    return findings
