import zlib

import numpy as np
import pytest

from rag_docs.chunks import split_markdown
from rag_docs.search import Index, tokenize


class FakeEmbedder:
    """Hashes words into a small vector, so tests need no model download."""

    def query(self, text):
        vector = np.zeros(64)
        for word in tokenize(text):
            vector[zlib.crc32(word.encode()) % 64] += 1
        return vector

    def documents(self, texts):
        return np.stack([self.query(text) for text in texts])


@pytest.fixture
def embedder():
    return FakeEmbedder()


@pytest.fixture
def index(embedder):
    chunks = [
        *split_markdown("cors.md", "# CORS\n\nUse CORSMiddleware to allow origins."),
        *split_markdown("files.md", "# Files\n\nUse UploadFile for large uploads."),
        *split_markdown("jobs.md", "# Jobs\n\nBackground tasks run after the response."),
    ]
    return Index.build(chunks, embedder)
