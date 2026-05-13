import json
import logging

import networkx as nx

from rag.graphrag.storage.base import GraphStorageBackend
from rag.graphrag.utils import GraphChange
from common import settings
from common.misc_utils import thread_pool_exec
from common.doc_store.doc_store_base import OrderByExpr
from rag.nlp import search


class DocStoreGraphBackend(GraphStorageBackend):
    """Default backend that stores graph data as JSON documents in ES/Infinity.

    This wraps the existing utils.py functions — no Neo4j dependency.
    """

    async def get_graph(self, tenant_id: str, kb_id: str) -> nx.Graph | None:
        from rag.graphrag.utils import get_graph as _get_graph
        return await _get_graph(tenant_id, kb_id)

    async def set_graph(self, tenant_id: str, kb_id: str, embd_mdl,
                        graph: nx.Graph, change: GraphChange, callback) -> None:
        from rag.graphrag.utils import set_graph as _set_graph
        await _set_graph(tenant_id, kb_id, embd_mdl, graph, change, callback)

    async def get_n_hop_neighbors(self, entity_name: str, kb_id: str,
                                  max_hops: int = 3) -> list[dict]:
        return (await self._n_hop_from_es([entity_name], kb_id, max_hops)).get(entity_name, [])

    async def get_n_hop_neighbors_batch(self, entity_names: list[str], kb_id: str,
                                        max_hops: int = 3) -> dict[str, list[dict]]:
        return await self._n_hop_from_es(entity_names, kb_id, max_hops)

    async def _n_hop_from_es(self, entity_names: list[str], kb_id: str,
                             max_hops: int) -> dict[str, list[dict]]:
        """Read n-hop data from ES n_hop_with_weight field (DocStore path).

        Note: n_hop_with_weight is currently never written, so this returns
        empty results for DocStore backend. When Neo4j backend is active,
        get_n_hop_neighbors uses Cypher instead.
        """
        result = {name: [] for name in entity_names}
        if not entity_names:
            return result
        fields = ["entity_kwd", "n_hop_with_weight"]
        condition = {"knowledge_graph_kwd": "entity", "entity_kwd": entity_names}
        try:
            es_res = await thread_pool_exec(
                settings.docStoreConn.search,
                fields, [], condition, [], OrderByExpr(),
                0, len(entity_names), None, [kb_id]
            )
            es_fields = settings.docStoreConn.get_fields(es_res, fields)
            for _, ent in es_fields.items():
                kwd = ent.get("entity_kwd")
                if isinstance(kwd, list):
                    kwd = kwd[0]
                if kwd in result:
                    raw = ent.get("n_hop_with_weight", "[]")
                    result[kwd] = json.loads(raw) if raw else []
        except Exception as e:
            logging.warning(f"Failed to read n-hop from ES for kb {kb_id}: {e}")
        return result

    async def delete_graph(self, tenant_id: str, kb_id: str) -> None:
        idxnm = search.index_name(tenant_id)
        await thread_pool_exec(
            settings.docStoreConn.delete,
            {"knowledge_graph_kwd": ["graph", "subgraph", "entity", "relation", "community_report"]},
            idxnm, kb_id
        )

    async def does_graph_contains(self, tenant_id: str, kb_id: str, doc_id: str) -> bool:
        from rag.graphrag.utils import does_graph_contains as _does_graph_contains
        return await _does_graph_contains(tenant_id, kb_id, doc_id)
