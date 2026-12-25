"""Measure whether search finds the page that answers each question."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from typing import get_args

from .search import Index, Mode


@dataclass(frozen=True)
class Item:
    id: str
    input: str
    pages: tuple[str, ...]  # any of these pages answers the question


@dataclass(frozen=True)
class Score:
    mode: Mode
    hit_1: float
    hit_5: float
    mrr_10: float
    missed: tuple[str, ...]  # question ids with no correct page in the top 5


def load_items(path: Path) -> list[Item]:
    lines = path.read_text(encoding="utf-8").split("\n")
    rows = [json.loads(line) for line in lines if line.strip()]
    return [Item(row["id"], row["input"], tuple(row["pages"])) for row in rows]


def page_rank(index: Index, item: Item, mode: Mode, depth: int = 10) -> int | None:
    """Rank of the first correct page, counting each retrieved page once."""
    chunks = index.search(item.input, k=len(index.chunks), mode=mode)
    pages = list(dict.fromkeys(chunk.page for chunk in chunks))[:depth]
    return next((rank for rank, page in enumerate(pages, 1) if page in item.pages), None)


def evaluate(index: Index, items: Sequence[Item]) -> list[Score]:
    if not items:
        raise ValueError("no questions to evaluate")
    known = {chunk.page for chunk in index.chunks}
    if unknown := {page for item in items for page in item.pages} - known:
        raise ValueError(f"pages not in the index: {', '.join(sorted(unknown))}")
    scores = []
    for mode in get_args(Mode):
        ranks = [page_rank(index, item, mode) for item in items]
        scores.append(
            Score(
                mode=mode,
                hit_1=fmean(rank == 1 for rank in ranks),
                hit_5=fmean(rank is not None and rank <= 5 for rank in ranks),
                mrr_10=fmean(1 / rank if rank else 0 for rank in ranks),
                missed=tuple(
                    item.id
                    for item, rank in zip(items, ranks, strict=True)
                    if rank is None or rank > 5
                ),
            )
        )
    return scores
