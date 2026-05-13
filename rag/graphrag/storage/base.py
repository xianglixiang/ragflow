from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import networkx as nx
    from rag.graphrag.utils import GraphChange


class GraphStorageBackend(ABC):
    """Abstract base class for pluggable graph storage backends.

    Implementations store knowledge graph topology (entities and relationships)
    and provide fast neighbor queries. Document-level data (subgraph checkpoints,
    entity/relation chunks with embeddings) remains in ES/Infinity via docStoreConn.
    """

    @abstractmethod
    async def get_graph(self, tenant_id: str, kb_id: str) -> nx.Graph | None:
        ...

    @abstractmethod
    async def set_graph(self, tenant_id: str, kb_id: str, embd_mdl: Any,
                        graph: nx.Graph, change: GraphChange, callback: Any) -> None:
        ...

    @abstractmethod
    async def get_n_hop_neighbors(self, entity_name: str, kb_id: str,
                                  max_hops: int = 3) -> list[dict]:
        """Return N-hop neighbor paths for a single entity.

        Returns list of dicts with keys: path (list of entity names),
        weights (list of edge weights).
        """
        ...

    @abstractmethod
    async def get_n_hop_neighbors_batch(self, entity_names: list[str], kb_id: str,
                                        max_hops: int = 3) -> dict[str, list[dict]]:
        """Batch N-hop query for multiple entities (avoids N+1 Cypher calls).

        Returns dict mapping entity_name -> list of path dicts (same shape as
        get_n_hop_neighbors).
        """
        ...

    @abstractmethod
    async def delete_graph(self, tenant_id: str, kb_id: str) -> None:
        """Delete all graph data for a KB (nodes, edges, and ES chunks).

        For DocStore: deletes ES documents with knowledge_graph_kwd filter.
        For Neo4j: DETACH DELETE nodes + delete matching ES chunks.
        """
        ...

    @abstractmethod
    async def does_graph_contains(self, tenant_id: str, kb_id: str, doc_id: str) -> bool:
        """Check whether a document is part of the knowledge graph."""
        ...
