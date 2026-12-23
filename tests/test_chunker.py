from pathlib import Path

import pytest
from langchain_core.documents import Document

from ingestion.chunker import Chunker

VAULT = Path(__file__).parent / 'test_vault'

@pytest.fixture
def chunker():
    return Chunker()

def test_chunker_split(chunker):
    doc = Document(
        page_content='# H1\nText\n## H2\nMore',
        metadata={'source': 'note.md'},
    )
    chunks = chunker.split_document(doc)
    assert chunks
    assert all(c.metadata['source'] == 'note.md' for c in chunks)
