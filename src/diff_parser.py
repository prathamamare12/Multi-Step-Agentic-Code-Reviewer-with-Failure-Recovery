"""Unified Git diff parser and hunk-aware chunker with [L#] line anchors."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

HUNK_HEADER_RE = re.compile(
    r"^@@\s+-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s+@@(.*)$"
)


class DiffParseError(ValueError):
    """Raised when input text cannot be parsed as a valid unified diff."""


@dataclass(frozen=True)
class DiffLine:
    """A single line inside a unified diff hunk."""

    kind: Literal["add", "remove", "context"]
    content: str
    old_line: int | None
    new_line: int | None

    def format_anchored(self) -> str:
        """Format line with an explicit [L#] anchor for added/context lines."""
        prefix = {"add": "+", "remove": "-", "context": " "}[self.kind]
        if self.new_line is not None:
            return f"[L{self.new_line}] {prefix} {self.content}"
        return f"[DEL] {prefix} {self.content}"


@dataclass
class DiffHunk:
    """A contiguous hunk within a file diff."""

    file_path: str
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    header_context: str = ""
    lines: list[DiffLine] = field(default_factory=list)

    @property
    def added_lines(self) -> list[DiffLine]:
        """Return only added lines with valid new-file line numbers."""
        return [line for line in self.lines if line.kind == "add" and line.new_line]

    @property
    def valid_new_line_numbers(self) -> set[int]:
        """Return all new-file line numbers present in this hunk."""
        return {
            line.new_line for line in self.lines if line.new_line is not None
        }

    def format_anchored(self) -> str:
        """Render hunk header and [L#]-anchored lines."""
        header = (
            f"@@ -{self.old_start},{self.old_count} "
            f"+{self.new_start},{self.new_count} @@"
        )
        if self.header_context:
            header = f"{header} {self.header_context}"
        body = "\n".join(line.format_anchored() for line in self.lines)
        return f"{header}\n{body}"


@dataclass
class DiffFile:
    """All parsed hunks for a single file in a unified diff."""

    file_path: str
    old_path: str
    new_path: str
    hunks: list[DiffHunk] = field(default_factory=list)
    is_new_file: bool = False
    is_deleted_file: bool = False

    @property
    def added_line_count(self) -> int:
        """Total number of added lines across all hunks."""
        return sum(len(hunk.added_lines) for hunk in self.hunks)

    @property
    def valid_line_numbers(self) -> set[int]:
        """All new-file line numbers across all hunks."""
        numbers: set[int] = set()
        for hunk in self.hunks:
            numbers.update(hunk.valid_new_line_numbers)
        return numbers


@dataclass
class DiffChunk:
    """A hunk-aware prompt chunk bounded by line count, preserving [L#] anchors."""

    chunk_index: int
    file_path: str
    hunks: list[DiffHunk]
    anchored_text: str
    valid_line_numbers: set[int]
    added_lines: list[DiffLine]


def _clean_diff_path(raw_path: str) -> str:
    """Strip a/ or b/ prefixes and surrounding quotes from Git diff paths."""
    cleaned = raw_path.strip().strip('"')
    if cleaned in ("/dev/null", "dev/null"):
        return "/dev/null"
    if cleaned.startswith(("a/", "b/")):
        return cleaned[2:]
    return cleaned


def parse_unified_diff(diff_text: str) -> list[DiffFile]:
    """Parse a unified Git diff string into structured DiffFile objects."""
    if not diff_text or not diff_text.strip():
        raise DiffParseError("Diff input is empty.")

    lines = diff_text.replace("\r\n", "\n").split("\n")
    files: list[DiffFile] = []
    current_file: DiffFile | None = None
    current_hunk: DiffHunk | None = None
    pending_old_path = ""
    old_line = 0
    new_line = 0

    for raw_line in lines:
        if raw_line.startswith("diff --git "):
            current_hunk = None
            parts = raw_line.split()
            old_p = _clean_diff_path(parts[2]) if len(parts) >= 4 else "unknown"
            new_p = _clean_diff_path(parts[3]) if len(parts) >= 4 else old_p
            pending_old_path = old_p
            current_file = DiffFile(
                file_path=new_p if new_p != "/dev/null" else old_p,
                old_path=old_p,
                new_path=new_p,
            )
            files.append(current_file)
            continue

        if raw_line.startswith("--- "):
            pending_old_path = _clean_diff_path(raw_line[4:])
            if current_file is not None:
                current_file.old_path = pending_old_path
                if pending_old_path == "/dev/null":
                    current_file.is_new_file = True
            continue

        if raw_line.startswith("+++ "):
            new_p = _clean_diff_path(raw_line[4:])
            if current_file is None:
                resolved = new_p if new_p != "/dev/null" else pending_old_path or "unknown.py"
                current_file = DiffFile(
                    file_path=resolved,
                    old_path=pending_old_path or resolved,
                    new_path=new_p,
                    is_new_file=pending_old_path == "/dev/null",
                    is_deleted_file=new_p == "/dev/null",
                )
                files.append(current_file)
            else:
                current_file.new_path = new_p
                if new_p == "/dev/null":
                    current_file.is_deleted_file = True
                else:
                    current_file.file_path = new_p
            current_hunk = None
            continue

        hunk_match = HUNK_HEADER_RE.match(raw_line)
        if hunk_match:
            if current_file is None:
                current_file = DiffFile(
                    file_path="patch_snippet.py",
                    old_path="patch_snippet.py",
                    new_path="patch_snippet.py",
                )
                files.append(current_file)
            old_start = int(hunk_match.group(1))
            old_count = int(hunk_match.group(2) or "1")
            new_start = int(hunk_match.group(3))
            new_count = int(hunk_match.group(4) or "1")
            header_ctx = hunk_match.group(5).strip()
            current_hunk = DiffHunk(
                file_path=current_file.file_path,
                old_start=old_start,
                old_count=old_count,
                new_start=new_start,
                new_count=new_count,
                header_context=header_ctx,
            )
            current_file.hunks.append(current_hunk)
            old_line = old_start
            new_line = new_start
            continue

        if current_hunk is None:
            continue

        if raw_line.startswith("\\ No newline at end of file"):
            continue

        if raw_line.startswith("+"):
            current_hunk.lines.append(
                DiffLine(
                    kind="add",
                    content=raw_line[1:],
                    old_line=None,
                    new_line=new_line,
                )
            )
            new_line += 1
        elif raw_line.startswith("-"):
            current_hunk.lines.append(
                DiffLine(
                    kind="remove",
                    content=raw_line[1:],
                    old_line=old_line,
                    new_line=None,
                )
            )
            old_line += 1
        elif raw_line.startswith(" ") or raw_line == "":
            content = raw_line[1:] if raw_line.startswith(" ") else ""
            current_hunk.lines.append(
                DiffLine(
                    kind="context",
                    content=content,
                    old_line=old_line,
                    new_line=new_line,
                )
            )
            old_line += 1
            new_line += 1

    valid_files = [f for f in files if f.hunks]
    if not valid_files:
        raise DiffParseError(
            "No valid unified diff hunks (@@ ... @@) were found in the input."
        )
    return valid_files


def chunk_diff_files(
    diff_files: list[DiffFile], max_lines_per_chunk: int = 80
) -> list[DiffChunk]:
    """Group hunks into bounded chunks with [L#] line anchors."""
    chunks: list[DiffChunk] = []
    chunk_idx = 0

    for diff_file in diff_files:
        if diff_file.is_deleted_file:
            continue

        batch_hunks: list[DiffHunk] = []
        batch_line_count = 0

        for hunk in diff_file.hunks:
            hunk_len = max(1, len(hunk.lines))
            if batch_hunks and batch_line_count + hunk_len > max_lines_per_chunk:
                chunks.append(_build_chunk(chunk_idx, diff_file.file_path, batch_hunks))
                chunk_idx += 1
                batch_hunks = []
                batch_line_count = 0

            batch_hunks.append(hunk)
            batch_line_count += hunk_len

        if batch_hunks:
            chunks.append(_build_chunk(chunk_idx, diff_file.file_path, batch_hunks))
            chunk_idx += 1

    return chunks


def _build_chunk(
    chunk_index: int, file_path: str, hunks: list[DiffHunk]
) -> DiffChunk:
    valid_lines: set[int] = set()
    added: list[DiffLine] = []
    parts = [f"FILE: {file_path}"]
    for hunk in hunks:
        parts.append(hunk.format_anchored())
        valid_lines.update(hunk.valid_new_line_numbers)
        added.extend(hunk.added_lines)

    return DiffChunk(
        chunk_index=chunk_index,
        file_path=file_path,
        hunks=hunks,
        anchored_text="\n".join(parts),
        valid_line_numbers=valid_lines,
        added_lines=added,
    )
