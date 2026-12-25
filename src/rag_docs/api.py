"""HTTP API: GET /search needs no credentials; POST /ask calls the Claude API."""

from __future__ import annotations

import logging
from dataclasses import asdict
from typing import Annotated, Any

import anthropic
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from .answer import Answerer, AnswerError
from .search import Index, Mode

log = logging.getLogger(__name__)


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    k: int = Field(default=6, ge=1, le=20)


def create_app(index: Index, answerer: Answerer, base_url: str) -> FastAPI:
    app = FastAPI(title="RAG docs assistant")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "chunks": len(index.chunks)}

    @app.get("/search")
    def search(
        q: Annotated[str, Query(min_length=1, max_length=1000)],
        k: Annotated[int, Query(ge=1, le=20)] = 6,
        mode: Mode = "hybrid",
    ) -> list[dict[str, str]]:
        return [
            {"title": chunk.heading, "url": chunk.url(base_url), "text": chunk.text}
            for chunk in index.search(q, k, mode)
        ]

    @app.post("/ask")
    def ask(body: Question) -> dict[str, Any]:
        try:
            return asdict(answerer.answer(body.question, index.search(body.question, body.k)))
        except anthropic.RateLimitError as exc:
            raise HTTPException(503, "The model is busy. Try again shortly.") from exc
        except (anthropic.AnthropicError, AnswerError) as exc:
            log.exception("answering failed")
            raise HTTPException(502, "The model couldn't answer this request.") from exc

    return app
