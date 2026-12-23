from pathlib import Path

import pytest

from ingestion.parser import Parser

VAULT = Path(__file__).parent / 'test_vault'

@pytest.fixture
def parser():
    return Parser(VAULT)


def test_parser_load(parser):
    docs = parser.load_notes()
    assert len(docs) == 3

    by_source = {d.metadata['source']: d for d in docs}
    assert set(by_source) == {'a.md', 'b.md', 'c.md'}
    assert by_source['a.md'].page_content.strip() == 'Some test data.'
    assert by_source['a.md'].metadata['tags'] == ['ML', 'DL']
    assert by_source['c.md'].page_content.strip() == '## Header 2\nStart.'
    assert by_source['c.md'].metadata['tags'] == ['ML']
