import logging
import re

from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from tqdm import tqdm

from core.ids import make_chunk_id

logger = logging.getLogger(__name__)

HEADER_LVLS = ("h1", "h2", "h3", "h4", "h5", "h6")


class Chunker:
    def __init__(self, chunk_size=1200, chunk_overlap=150) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.excluded_filetypes = (".png", ".jpg", ".jpeg", ".gif", ".pdf")
        self.markdown_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[
                ("#", "h1"),
                ("##", "h2"),
                ("###", "h3"),
                ("####", "h4"),
                ("#####", "h5"),
                ("######", "h6"),
            ],
            strip_headers=False,
        )
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=[
                "\n\n",
                "\n",
                ". ",
                " ",
                "",
            ],
        )

    def _extract_links(self, text: str) -> tuple[str, list[tuple[str, str]]]:
        """
        Returns body and extracted links list
        """
        wikilink_rx = re.compile(
            r"\[\[(?P<target>[^|\]#]+)"
            r"(?:#(?P<heading>[^|\]]+))?"
            r"(?:\|(?P<alias>[^\]]+))?"
            r"\]\]"
        )

        # Set of link tuoles (file, heading)
        extracted_links = set()

        def replace_match(match: re.Match) -> str:
            target = match.group("target")
            alias = match.group("alias")
            heading = match.group("heading") or ""

            # Убираем вложения
            if not target.endswith(self.excluded_filetypes):
                extracted_links.add((target + ".md", heading))

            return alias.strip() if alias else target

        clean_text = wikilink_rx.sub(replace_match, text)

        return clean_text, list(extracted_links)
    
    def _build_metadata(self, chunk: Document, idx: int):
        del chunk.metadata['title']

        path = []
        for h in HEADER_LVLS:
            if chunk.metadata.get(h):
                path.append(chunk.metadata[h])
                del chunk.metadata[h]
        chunk.metadata["heading_path"] = path
        chunk.metadata["heading"] = path[-1] if path else ""
        chunk.metadata["chunk_idx"] = idx

        clean_text, links = self._extract_links(chunk.page_content)
        chunk.page_content = clean_text
        chunk.metadata["links"] = links
        chunk.metadata["chunk_id"] = make_chunk_id(
            chunk.metadata["source"], chunk.page_content
        )

    def split_document(self, document):
        logger.debug("Spliting %s...", document.metadata["source"])
        total_chunks = []

        sections = self.markdown_splitter.split_text(document.page_content)

        chunk_idx = 1

        for section in sections:
            section.metadata.update(document.metadata)

            chunks = self.text_splitter.split_documents([section])

            for chunk in chunks:
                self._build_metadata(chunk, chunk_idx)

                logger.debug(
                    "Chunk %s with %d links",
                    chunk.metadata["chunk_id"],
                    len(chunk.metadata["links"]),
                )
                for link in chunk.metadata["links"]:
                    logger.debug("Extracted link to %s", link)

                total_chunks.append(chunk)
                chunk_idx += 1

        logger.debug(
            "Split %s into %d chunks",
            document.metadata["source"],
            len(total_chunks),
        )
        return total_chunks

    def split_documents(self, documents):
        total_chunks = []

        for document in tqdm(
            documents, desc="Chunking documents", disable=True
        ):
            chunks = self.split_document(document)
            total_chunks.extend(chunks)

        logger.info(
            "Split %d documents into %d chunks",
            len(documents),
            len(total_chunks),
        )
        return total_chunks
