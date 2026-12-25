import pytest

from rag_docs.chunks import Chunk, load_docs, split_markdown


def test_keeps_heading_path_and_anchor():
    chunks = split_markdown("a.md", "# Page { #top }\n\nIntro\n\n## Use `X` now\n\nBody\n")
    assert [(c.heading, c.anchor, c.text) for c in chunks] == [
        ("Page", "top", "Intro"),
        ("Page > Use X now", "use-x-now", "Body"),
    ]


def test_comment_in_code_is_not_a_heading():
    [chunk] = split_markdown("a.md", "# Page\n\n```python\n# comment\n\nx = 1\n```\n")
    assert "# comment\n\nx = 1" in chunk.text


def test_respects_limit_without_losing_text():
    words = [f"word{i}" for i in range(200)]
    text = "# P\n\n" + "\n\n".join(words[:100]) + "\n\n" + "\n".join(words[100:])
    chunks = split_markdown("a.md", text, limit=80)
    assert all(len(chunk.text) <= 80 for chunk in chunks)
    assert " ".join(chunk.text for chunk in chunks).split() == words


@pytest.mark.parametrize(
    ("page", "url"),
    [
        ("index.md", "https://x.dev/#a"),
        ("guide/index.md", "https://x.dev/guide/#a"),
        ("guide/cors.md", "https://x.dev/guide/cors/#a"),
    ],
)
def test_url(page, url):
    assert Chunk(page, "", "a", "").url("https://x.dev/") == url


def test_includes_only_read_allowed_folder(tmp_path):
    docs, code = tmp_path / "docs", tmp_path / "code"
    docs.mkdir()
    code.mkdir()
    (code / "ok.py").write_text("allowed = 1")
    (tmp_path / "secret.txt").write_text("hunter2")
    (docs / "a.md").write_text("# A\n\n{* code/ok.py hl[1] *}\n\n{* code/../secret.txt *}\n\nEnd\n")
    text = "".join(chunk.text for chunk in load_docs(docs, include_root=code))
    assert "allowed = 1" in text and "hunter2" not in text
    assert "allowed = 1" not in "".join(chunk.text for chunk in load_docs(docs))


def test_exclude(tmp_path):
    (tmp_path / "keep.md").write_text("# K\n\ntext")
    (tmp_path / "skip.md").write_text("# S\n\ntext")
    assert {chunk.page for chunk in load_docs(tmp_path, exclude=("skip.md",))} == {"keep.md"}
