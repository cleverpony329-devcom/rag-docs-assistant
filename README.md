# rag-docs-assistant

Ask questions about Markdown documentation and get answers with links to the exact sections they came from. The examples use the [FastAPI docs](https://fastapi.tiangolo.com).

- **Hybrid search:** combines keyword search (BM25) with local vector search.
- **Cited answers:** Claude answers from the retrieved passages, and each citation links to its source section.
- **Measured:** a 30-question test set compares the search methods.
- **Command line and HTTP API.** Search runs locally and needs no API key.

## Quick start

Requires Python 3.11 or later.

```bash
git clone https://github.com/cleverpony329-devcom/rag-docs-assistant.git
cd rag-docs-assistant
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Get the FastAPI docs, at the version used for the results below
git init -q fastapi-docs
git -C fastapi-docs fetch -q --depth 1 https://github.com/fastapi/fastapi.git a2041abbd9a840b67d3e0567852ac548303bbdde
git -C fastapi-docs checkout -q FETCH_HEAD

# Build the index: a few minutes on a laptop CPU, plus a one-time model download
rag-docs index fastapi-docs/docs/en/docs --include-root fastapi-docs/docs_src \
  --exclude release-notes.md --exclude _llm-test.md --exclude fastapi-people.md \
  --exclude external-links.md --exclude '*-banner.md'

rag-docs search "Read configuration from environment variables"
```

Answers use the Claude API, which is billed per request:

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
rag-docs ask "How do I enable CORS?"
```

To use other documentation, index a different folder and pass its site: `rag-docs --base-url https://docs.example.com ask "..."`.

## HTTP API

```bash
rag-docs serve   # http://127.0.0.1:8000/docs
curl 'http://127.0.0.1:8000/search?q=upload+a+file&k=3'
curl -X POST http://127.0.0.1:8000/ask -H 'Content-Type: application/json' \
  -d '{"question": "How do I upload a file?"}'
```

The API has no login or rate limit, and each `/ask` request costs money. Add both before exposing it to the internet.

## Search quality

Measured on 1,459 passages from 153 pages. "Hit@5" is the share of questions with a correct page among the first five pages.

| Search | Hit@1 | Hit@5 | MRR@10 |
|---|---:|---:|---:|
| Keyword | 0.50 | 0.80 | 0.66 |
| Vector | 0.60 | 0.90 | 0.74 |
| **Hybrid** | **0.70** | **0.97** | **0.81** |

Reproduce it with `rag-docs eval eval/questions.jsonl`.

The questions were written before the first run and avoid the docs' own wording where possible. With only 30 questions, one question moves a score by 0.03, so small differences don't mean much. Hybrid search still misses "Only allow a fixed set of values in the URL path".

### Answer quality

Not measured yet. The question file also works as a dataset for [LLM-evaluation-toolkit](https://github.com/cleverpony329-devcom/LLM-evaluation-toolkit):

```bash
rag-docs answers eval/questions.jsonl answers.jsonl   # 30 billed API calls
llm-eval eval/questions.jsonl answers.jsonl --metric contains
```

This checks that each answer names the right feature, not that the whole answer is correct.

## How it works

1. **Split:** Markdown is divided at headings and code blocks are kept together where they fit. Each passage keeps its heading path and link.
2. **Index:** passages get a BM25 entry and a vector from `bge-small-en-v1.5`, which runs on the CPU.
3. **Search:** both rankings are merged with reciprocal rank fusion, which uses positions, so the two kinds of score never need to be compared.
4. **Answer:** passages are sent as documents with the Claude API's citations feature turned on. Quotes come from the passages themselves, not from generated text.

Vectors are searched exhaustively with NumPy. That is simple and fast for thousands of passages; millions would need a vector database.

## Limitations

- English only, because of the embedding model.
- Each question is independent; there is no chat history.
- Changing the docs means rebuilding the whole index.

## Development

```bash
ruff check .
pytest   # no network, API key or model download needed
```

## License

MIT. The FastAPI documentation is a separate project with its own MIT license and isn't included here.
