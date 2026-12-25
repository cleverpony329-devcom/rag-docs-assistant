import json
import os

import anthropic
import httpx2
import pytest
from fastapi.testclient import TestClient

from rag_docs.answer import Answerer, AnswerError
from rag_docs.api import create_app

BASE = "https://docs.example"


def citation(document, quote):
    return {
        "type": "char_location",
        "cited_text": quote,
        "document_index": document,
        "document_title": "t",
        "start_char_index": 0,
        "end_char_index": len(quote),
    }


CONTENT = [
    {"type": "text", "text": "Use the middleware", "citations": [citation(1, "Use C")] * 2},
    {"type": "text", "text": ". Also "},
    {"type": "text", "text": "this", "citations": [citation(0, "x"), citation(1, "Use C")]},
]


@pytest.fixture
def make_answerer():
    """Run the real SDK against a fake server, recording each request."""

    def make(status=200, stop_reason="end_turn", requests=None):
        def handler(request):
            if requests is not None:
                requests.append(json.loads(request.content))
            if status != 200:
                error = {"type": "error", "error": {"type": "api_error", "message": "secret"}}
                return httpx2.Response(status, json=error)
            body = {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "m",
                "content": CONTENT,
                "stop_reason": stop_reason,
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            }
            return httpx2.Response(200, json=body)

        client = anthropic.Anthropic(
            api_key="test",
            max_retries=0,
            http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)),
        )
        return Answerer(BASE, client)

    return make


def test_citations_become_numbered_sources(index, make_answerer):
    requests = []
    answer = make_answerer(requests=requests).answer("How?", index.chunks)
    assert answer.text == "Use the middleware[1]. Also this[2][1]"
    assert [(s.number, s.url) for s in answer.sources] == [
        (1, f"{BASE}/files/#files"),
        (2, f"{BASE}/cors/#cors"),
    ]
    content = requests[0]["messages"][0]["content"]
    assert [block["type"] for block in content] == ["document"] * 3 + ["text"]
    assert all(block["citations"] == {"enabled": True} for block in content[:-1])


@pytest.mark.parametrize("reason", ["refusal", "max_tokens"])
def test_incomplete_answers_are_errors(index, make_answerer, reason):
    with pytest.raises(AnswerError, match=reason):
        make_answerer(stop_reason=reason).answer("How?", index.chunks)


def test_missing_credentials_are_explained(index, monkeypatch, tmp_path):
    for name in [name for name in os.environ if name.startswith("ANTHROPIC_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    with pytest.raises(AnswerError, match="credentials"):
        Answerer(BASE).answer("How?", index.chunks)


def test_no_passages_skips_the_api(make_answerer):
    requests = []
    assert make_answerer(requests=requests).answer("How?", []).sources == ()
    assert requests == []


def test_api_routes(index, make_answerer):
    client = TestClient(create_app(index, make_answerer(), BASE))
    assert client.get("/health").json() == {"status": "ok", "chunks": 3}
    [hit] = client.get("/search", params={"q": "cors", "k": 1}).json()
    assert hit["url"] == f"{BASE}/cors/#cors"
    assert client.get("/search", params={"q": "cors", "mode": "nope"}).status_code == 422
    assert len(client.post("/ask", json={"question": "How?"}).json()["sources"]) == 2
    assert client.post("/ask", json={"question": ""}).status_code == 422


@pytest.mark.parametrize(("upstream", "status"), [(429, 503), (500, 502), (401, 502)])
def test_api_hides_upstream_errors(index, make_answerer, upstream, status):
    client = TestClient(create_app(index, make_answerer(status=upstream), BASE))
    response = client.post("/ask", json={"question": "How?"})
    assert response.status_code == status
    assert "secret" not in response.text
