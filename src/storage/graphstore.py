from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import networkx as nx

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class NoteLink:
    source: str
    target: str
    source_chunk_id: str
    target_heading: str = ""

    def __post_init__(self) -> None:
        if not self.source_chunk_id:
            raise ValueError(
                f"`source_chunk_id` must be non-empty for \
                    {self.source} -> {self.target}."
            )


class ObsidianGraph:
    def __init__(self, graph: nx.MultiDiGraph | None = None) -> None:
        if graph is not None:
            if not isinstance(graph, nx.MultiDiGraph):
                raise ValueError("Passed in graph is not of correct shape")
            self._graph = graph
        else:
            self._graph = nx.MultiDiGraph()

    @classmethod
    def from_gml(cls, gml_path: str | Path) -> ObsidianGraph:
        graph = nx.read_gml(gml_path)
        return cls(graph)

    def write_to_gml(self, path: str) -> None:
        nx.write_gml(self._graph, path)

    def add_note(self, note: str) -> None:
        self._graph.add_node(note)

    def add_link(self, link: NoteLink) -> None:
        self._graph.add_node(link.source)
        self._graph.add_node(link.target)

        existing = self._graph.get_edge_data(link.source, link.target) or {}
        for data in existing.values():
            if (
                data.get("source_chunk_id", "") == link.source_chunk_id
                and data.get("target_heading", "") == link.target_heading
            ):
                return

        self._graph.add_edge(
            link.source,
            link.target,
            source_chunk_id=link.source_chunk_id,
            target_heading=link.target_heading,
        )

    def links(self) -> Iterator[NoteLink]:
        for source, target, data in self._graph.edges(data=True):
            yield NoteLink(
                source=source,
                target=target,
                source_chunk_id=data.get("source_chunk", ""),
                target_heading=data.get("target_heading", ""),
            )

    def outgoing_links(
        self, note: str, source_chunk_id: str = ""
    ) -> list[NoteLink]:
        if not self._graph.has_node(note):
            return []

        links: list[NoteLink] = []
        for _, target, data in self._graph.out_edges(note, data=True):
            # Filter if source_chunk_id is provided
            if (
                source_chunk_id
                and data.get("source_chunk_id", "") != source_chunk_id
            ):
                continue
            links.append(
                NoteLink(
                    source=note,
                    target=target,
                    source_chunk_id=data["source_chunk_id"],
                    target_heading=data.get("target_heading", ""),
                )
            )

        return links

    def incoming_links(
        self, note: str, target_heading: str = ""
    ) -> list[NoteLink]:
        if not self._graph.has_node(note):
            return []

        links: list[NoteLink] = []
        for source, _, data in self._graph.in_edges(note, data=True):
            # Filter if target_heading is provided
            if (
                target_heading
                and data.get("target_heading", "") != target_heading
            ):
                continue
            links.append(
                NoteLink(
                    source=source,
                    target=note,
                    source_chunk_id=data["source_chunk_id"],
                    target_heading=data.get("target_heading", ""),
                )
            )

        return links
