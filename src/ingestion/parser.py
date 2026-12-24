import logging
from pathlib import Path

import yaml
from langchain_core.documents import Document
from tqdm import tqdm

logger = logging.getLogger(__name__)


class Parser:
    def __init__(self, dir_path: str | Path) -> None:
        self.dir_path = Path(dir_path).expanduser()
        self._resolver = {}
        self.documents = []

    def get_relative_path(
        self, note_path: Path, dir_path: str | Path = ""
    ) -> Path:
        dir_path = Path(dir_path).expanduser() if dir_path else self.dir_path
        return note_path.relative_to(dir_path)

    def parse_frontmatter(self, text: str) -> tuple[str, dict]:
        """
        Returns body without frontmatter and dict of frontmatter metadata
        """
        if not text.startswith("---"):
            return text, {}

        parts = text.split("---", 2)
        if len(parts) != 3:
            return text, {}

        frontmatter = yaml.safe_load(parts[1])
        body = parts[2]

        tags = frontmatter.get("tags", [])
        if isinstance(tags, str):
            tags = tags.split(", ")
        annotation_target = frontmatter.get("annotation-target", "")

        frontmatter_metadata = {
            "tags": tags,
            "annotation-target": annotation_target,
        }

        return body, frontmatter_metadata

    def add_to_resolver(self, path: Path) -> None:
        if self._resolver.get(path.name):
            old_path = self._resolver[path.name] 
            self._resolver[old_path] = old_path
        self._resolver[path.name] = path.as_posix()

    def resolve(self, name: str) -> str:
        resolved = self._resolver.get(name)
        if resolved is None:
            raise ValueError(f"Note {name} cannot be resolved!")
        return resolved

    def load_notes(self, dir_path: str | Path = "") -> list[Document]:
        dir_path = Path(dir_path).expanduser() if dir_path else self.dir_path
        logger.info("Loading files from %s...", dir_path)

        md_files = (
            p
            for p in dir_path.rglob("*.md")
            if not any(part.startswith(".") for part in p.parts)
            and not p.name.endswith(".excalidraw.md")
        )
        logger.debug("Discarding hidden paths and excalidraw notes")

        for path in tqdm(
            md_files, desc="Parsing obsidian vault", disable=True
        ):
            text = path.read_text(encoding="utf-8")
            text, frontmatter_metadata = self.parse_frontmatter(text)

            self.documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": self.get_relative_path(path).as_posix(),
                        "title": path.stem,
                        **frontmatter_metadata,
                    },
                )
            )
            self.add_to_resolver(self.get_relative_path(path))
            logger.debug("Parsed %s", self.get_relative_path(path))

        logger.info("Loaded %s documents", len(self.documents))
        return self.documents

    def get_documents(self) -> list[Document]:
        return self.documents

    def __getitem__(self, idx):
        return self.documents[idx]

    # TESTING function. Do not use for retrieval.
    def get_note(self, source):
        for doc in self.documents:
            if doc.metadata.get("source") == source:
                return doc


if __name__ == "__main__":
    parser = Parser(".")
    parser.load_notes()
    print(parser.documents)
