from __future__ import annotations

from pathlib import Path

from tqdm import tqdm

from core import Config
from storage import LanceDBStore, NoteLink, ObsidianGraph

from .chunker import Chunker
from .parser import Parser


class Loader:
    def __init__(self,
                 parser: Parser,
                 chunker: Chunker,
                 vectorstore: LanceDBStore,
                 graph: ObsidianGraph,
                 graph_path: str | Path = 'gr.gml',
                 batch_size: int = 100) -> None:
        self.parser = parser
        self.chunker = chunker
        self.vectorstore = vectorstore
        self.graph = graph
        self.graph_path = Path(graph_path)
        self.batch_size = batch_size

    @classmethod
    def from_cfg(cls, cfg: Config) -> Loader:
        parser = Parser(cfg.obsidian_path)
        chunker = Chunker()
        vectorstore = LanceDBStore(
            uri=cfg.lance_uri, 
            table_name=cfg.lance_table
        )
        if cfg.graphml_path.is_file():
            graph = ObsidianGraph.from_gml(cfg.graphml_path)
        else:
            graph = ObsidianGraph()
        graph_path = cfg.graphml_path
        batch_size = cfg.loader_batch_size
        return cls(
            parser, chunker, vectorstore, graph, graph_path, batch_size
        )

    def load(self, dir_path='') -> None:
        dir_path = dir_path if dir_path else self.parser.dir_path # fix

        documents = self.parser.load_notes()

        for i in tqdm(
            range(0, len(documents), self.batch_size),
            desc='Loading batches'
        ):
            batch = documents[i:i + self.batch_size]
            chunks = self.chunker.split_documents(batch)
            self.vectorstore.add_notes(chunks)

            for chunk in chunks:
                chunk_id = chunk.metadata['chunk_id']
                source = chunk.metadata['source']
                links = chunk.metadata['links']
                for target_note, target_heading in links:
                    self.graph.add_link(
                        NoteLink(
                            source,
                            self.parser.resolve(target_note),
                            chunk_id,
                            target_heading,
                        )
                    )
        self.graph.write_to_gml(str(self.graph_path))
