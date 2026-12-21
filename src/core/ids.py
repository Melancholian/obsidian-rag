import hashlib


def make_chunk_id(source: str, text: str) -> str:
    return hashlib.sha256(f'{source}\0{text}'.encode()).hexdigest()
