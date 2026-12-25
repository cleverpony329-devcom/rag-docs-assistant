"""Split Markdown files into passages that keep their heading and link."""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

MAX_CHARS = 1400  # stays within the embedding model's 512-token window for typical text

_HEADING = re.compile(r"^(#{1,6})\s+(.*?)(?:\s*\{\s*#([\w-]+)\s*\})?\s*$")
_FENCE = re.compile(r"^\s*(`{3,}|~{3,})")
_INCLUDE = re.compile(r"^\{\*\s*(\S+).*\*\}\s*$")  # {* path/to/code.py hl[1:3] *}


@dataclass(frozen=True)
class Chunk:
    page: str  # path relative to the docs folder, e.g. "tutorial/cors.md"
    heading: str  # "Page title > Section"
    anchor: str
    text: str

    @property
    def search_text(self) -> str:
        return f"{self.heading}\n{self.text}"

    def url(self, base: str) -> str:
        path = self.page.removesuffix(".md")
        path = "" if path == "index" else path.removesuffix("/index") + "/"
        return f"{base.rstrip('/')}/{path}" + (f"#{self.anchor}" if self.anchor else "")


def _slug(title: str) -> str:
    return re.sub(r"[\s-]+", "-", re.sub(r"[^\w\s-]", "", title.lower())).strip("-")


def _expand_includes(text: str, base: Path, include_root: Path | None) -> str:
    """Inline code includes, but only for files inside include_root."""
    lines = []
    for line in text.splitlines():
        match = _INCLUDE.match(line)
        if not match:
            lines.append(line)
            continue
        if include_root is None:
            continue
        path = (base / match[1]).resolve()
        if path.is_relative_to(include_root.resolve()) and path.is_file():
            lines += ["```", *path.read_text(encoding="utf-8").splitlines(), "```"]
    return "\n".join(lines)


def _sections(text: str) -> Iterator[tuple[str, str, list[str]]]:
    """Yield (heading path, anchor, blocks). A code fence is always one block."""
    trail: list[tuple[int, str]] = []
    anchor, blocks, block, fence = "", [], [], ""

    def end_block() -> None:
        if block:
            blocks.append("\n".join(block))
            block.clear()

    for line in text.splitlines():
        marker = _FENCE.match(line)
        if fence:
            block.append(line)
            if marker and marker[1].startswith(fence) and line.strip() == marker[1]:
                fence = ""
                end_block()
        elif marker:
            end_block()
            fence = marker[1]
            block.append(line)
        elif heading := _HEADING.match(line):
            end_block()
            if blocks:
                yield " > ".join(title for _, title in trail), anchor, blocks
                blocks = []
            level, title = len(heading[1]), heading[2].replace("`", "")
            trail = [item for item in trail if item[0] < level] + [(level, title)]
            anchor = heading[3] or _slug(title)
        elif line.strip():
            block.append(line)
        else:
            end_block()
    end_block()
    if blocks:
        yield " > ".join(title for _, title in trail), anchor, blocks


def _pack(blocks: list[str], limit: int) -> Iterator[str]:
    """Join blocks up to the limit; split an oversized block between lines."""
    pieces = []
    for block in blocks:
        if len(block) <= limit:
            pieces.append((block, "\n\n"))
            continue
        for line in block.splitlines():
            starts = range(0, max(len(line), 1), limit)
            pieces += [(line[start : start + limit], "\n") for start in starts]
    current = ""
    for piece, separator in pieces:
        if current and len(current) + len(separator) + len(piece) > limit:
            yield current
            current = ""
        current = current + separator + piece if current else piece
    if current:
        yield current


def split_markdown(page: str, text: str, limit: int = MAX_CHARS) -> list[Chunk]:
    return [
        Chunk(page, heading or page, anchor, piece)
        for heading, anchor, blocks in _sections(text)
        for piece in _pack(blocks, limit)
        if piece.strip()
    ]


def load_docs(
    folder: Path, exclude: tuple[str, ...] = (), include_root: Path | None = None
) -> list[Chunk]:
    """Chunk every .md file under folder. exclude holds glob patterns such as "blog/*"."""
    chunks = []
    for path in sorted(folder.rglob("*.md")):
        relative = path.relative_to(folder)
        if any(relative.match(pattern) for pattern in exclude):
            continue
        text = path.read_text(encoding="utf-8")
        text = _expand_includes(text, folder.parent, include_root)
        chunks += split_markdown(relative.as_posix(), text)
    return chunks
