import json
import logging
import time

import networkx as nx
from networkx.readwrite import json_graph

from rag.graphrag.storage.base import GraphStorageBackend
from rag.graphrag.utils import GraphChange, graph_node_to_chunk, graph_edge_to_chunk
from common.misc_utils import get_uuid, thread_pool_exec
from common import settings
from rag.nlp import search


class Neo4jGraphBackend(GraphStorageBackend):
    """Graph storage backend using Neo4j for topology + ES for document chunks.

    Uses the sync neo4j.Driver wrapped in thread_pool_exec for consistency
    with the existing async/threading model (Fix 1 from CEO plan).
    """

    def __init__(self, uri: str, user: str, password: str, max_hops_limit: int = 10):
        from neo4j import GraphDatabase
        self._driver = GraphDatabase.driver(uri, auth=(user, password))
        self._max_hops_limit = max_hops_limit
        self._driver.verify_connectivity()
        logging.info(f"Neo4j connected to {uri}")

    def close(self):
        if self._driver:
            self._driver.close()

    def _run_query(self, query: str, parameters: dict = None, max_retries: int = 3):
        parameters = parameters or {}
        last_error = None
        for attempt in range(max_retries):
            try:
                with self._driver.session() as session:
                    result = session.run(query, parameters)
                    return [record.data() for record in result]
            except Exception as e:
                last_error = e
                if attempt < max_retries - 1:
                    wait = 2 ** attempt
                    logging.warning(f"Neo4j query attempt {attempt + 1} failed: {e}, retrying in {wait}s")
                    time.sleep(wait)
        raise last_error

    async def get_graph(self, tenant_id: str, kb_id: str) -> nx.Graph | None:
        def _fetch():
            nodes = self._run_query(
                "MATCH (n:Entity {kb_id: $kb_id}) RETURN n.name AS name, n AS props",
                {"kb_id": kb_id}
            )
            edges = self._run_query(
                "MATCH (a:Entity {kb_id: $kb_id})-[r:RELATED_TO]->(b:Entity {kb_id: $kb_id}) "
                "RETURN a.name AS from_name, b.name AS to_name, r AS props",
                {"kb_id": kb_id}
            )
            return nodes, edges

        nodes, edges = await thread_pool_exec(_fetch)
        if not nodes:
            return None

        graph = nx.Graph()
        graph.graph["source_id"] = []
        for rec in nodes:
            props = rec.get("props", {})
            source_ids = props.get("source_id", [])
            if isinstance(source_ids, str):
                source_ids = [source_ids]
            graph.add_node(rec["name"], **{
                "description": props.get("description", ""),
                "entity_type": props.get("entity_type", ""),
                "source_id": source_ids,
                "rank": props.get("rank", 0),
            })
            graph.graph["source_id"].extend(source_ids)

        for rec in edges:
            props = rec.get("props", {})
            source_ids = props.get("source_id", [])
            if isinstance(source_ids, str):
                source_ids = [source_ids]
            graph.add_edge(rec["from_name"], rec["to_name"], **{
                "description": props.get("description", ""),
                "weight": props.get("weight", 1.0),
                "keywords": props.get("keywords", []),
                "source_id": source_ids,
            })

        graph.graph["source_id"] = sorted(set(graph.graph["source_id"]))
        return graph

    async def set_graph(self, tenant_id: str, kb_id: str, embd_mdl,
                        graph: nx.Graph, change: GraphChange, callback) -> None:
        await self._write_to_neo4j(kb_id, graph, change)

        idxnm = search.index_name(tenant_id)
        await thread_pool_exec(
            settings.docStoreConn.delete,
            {"knowledge_graph_kwd": ["graph", "subgraph"]},
            idxnm, kb_id
        )

        if change.removed_nodes:
            await thread_pool_exec(
                settings.docStoreConn.delete,
                {"knowledge_graph_kwd": ["entity"], "entity_kwd": sorted(change.removed_nodes)},
                idxnm, kb_id
            )
        if change.removed_edges:
            for from_node, to_node in change.removed_edges:
                await thread_pool_exec(
                    settings.docStoreConn.delete,
                    {"knowledge_graph_kwd": ["relation"], "from_entity_kwd": from_node, "to_entity_kwd": to_node},
                    idxnm, kb_id
                )

        chunks = [{
            "id": get_uuid(),
            "content_with_weight": json.dumps(nx.node_link_data(graph, edges="edges"), ensure_ascii=False),
            "knowledge_graph_kwd": "graph",
            "kb_id": kb_id,
            "source_id": graph.graph.get("source_id", []),
            "available_int": 0,
            "removed_kwd": "N",
        }]

        for source in graph.graph.get("source_id", []):
            subgraph = graph.subgraph([n for n in graph.nodes if source in graph.nodes[n]["source_id"]]).copy()
            subgraph.graph["source_id"] = [source]
            for n in subgraph.nodes:
                subgraph.nodes[n]["source_id"] = [source]
            chunks.append({
                "id": get_uuid(),
                "content_with_weight": json.dumps(nx.node_link_data(subgraph, edges="edges"), ensure_ascii=False),
                "knowledge_graph_kwd": "subgraph",
                "kb_id": kb_id,
                "source_id": [source],
                "available_int": 0,
                "removed_kwd": "N",
            })

        if callback:
            callback(msg=f"Neo4j set_graph: wrote topology, generating {len(change.added_updated_nodes)} entity chunks")

        import asyncio
        tasks = []
        for node in change.added_updated_nodes:
            node_attrs = graph.nodes[node]
            tasks.append(asyncio.create_task(
                graph_node_to_chunk(kb_id, embd_mdl, node, node_attrs, chunks)
            ))
        for from_node, to_node in change.added_updated_edges:
            edge_attrs = graph.get_edge_data(from_node, to_node)
            if edge_attrs:
                tasks.append(asyncio.create_task(
                    graph_edge_to_chunk(kb_id, embd_mdl, from_node, to_node, edge_attrs, chunks)
                ))
        if tasks:
            try:
                await asyncio.gather(*tasks, return_exceptions=False)
            except Exception as e:
                for t in tasks:
                    t.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                raise

        es_bulk_size = 4
        for b in range(0, len(chunks), es_bulk_size):
            result = await thread_pool_exec(
                settings.docStoreConn.insert,
                chunks[b:b + es_bulk_size],
                idxnm, kb_id
            )
            if result:
                raise Exception(f"Insert chunk error: {result}")

        if callback:
            callback(msg=f"Neo4j set_graph: {len(chunks)} chunks written to ES")

    async def _write_to_neo4j(self, kb_id: str, graph: nx.Graph, change: GraphChange):
        def _batch_write():
            if change.added_updated_nodes:
                node_data = []
                for name in change.added_updated_nodes:
                    attrs = graph.nodes[name]
                    source_ids = attrs.get("source_id", [])
                    if isinstance(source_ids, str):
                        source_ids = [source_ids]
                    node_data.append({
                        "name": name,
                        "description": attrs.get("description", ""),
                        "entity_type": attrs.get("entity_type", ""),
                        "source_id": source_ids,
                        "rank": attrs.get("rank", 0),
                        "kb_id": kb_id,
                    })
                self._run_query(
                    "UNWIND $nodes AS n "
                    "MERGE (e:Entity {name: n.name, kb_id: n.kb_id}) "
                    "SET e.description = n.description, "
                    "    e.entity_type = n.entity_type, "
                    "    e.source_id = n.source_id, "
                    "    e.rank = n.rank",
                    {"nodes": node_data}
                )

            if change.removed_nodes:
                self._run_query(
                    "UNWIND $names AS name "
                    "MATCH (e:Entity {name: name, kb_id: $kb_id}) "
                    "DETACH DELETE e",
                    {"names": sorted(change.removed_nodes), "kb_id": kb_id}
                )

            if change.added_updated_edges:
                edge_data = []
                for from_node, to_node in change.added_updated_edges:
                    edge_attrs = graph.get_edge_data(from_node, to_node)
                    if not edge_attrs:
                        continue
                    source_ids = edge_attrs.get("source_id", [])
                    if isinstance(source_ids, str):
                        source_ids = [source_ids]
                    edge_data.append({
                        "from_name": from_node,
                        "to_name": to_node,
                        "description": edge_attrs.get("description", ""),
                        "weight": edge_attrs.get("weight", 1.0),
                        "keywords": edge_attrs.get("keywords", []),
                        "source_id": source_ids,
                        "kb_id": kb_id,
                    })
                if edge_data:
                    self._run_query(
                        "UNWIND $edges AS e "
                        "MATCH (a:Entity {name: e.from_name, kb_id: e.kb_id}) "
                        "MATCH (b:Entity {name: e.to_name, kb_id: e.kb_id}) "
                        "MERGE (a)-[r:RELATED_TO]->(b) "
                        "SET r.description = e.description, "
                        "    r.weight = e.weight, "
                        "    r.keywords = e.keywords, "
                        "    r.source_id = e.source_id",
                        {"edges": edge_data}
                    )

            if change.removed_edges:
                for from_node, to_node in change.removed_edges:
                    self._run_query(
                        "MATCH (a:Entity {name: $from_name, kb_id: $kb_id})"
                        "-[r:RELATED_TO]->"
                        "(b:Entity {name: $to_name, kb_id: $kb_id}) "
                        "DELETE r",
                        {"from_name": from_node, "to_name": to_node, "kb_id": kb_id}
                    )

        await thread_pool_exec(_batch_write)

    async def get_n_hop_neighbors(self, entity_name: str, kb_id: str,
                                  max_hops: int = 3) -> list[dict]:
        batch = await self.get_n_hop_neighbors_batch([entity_name], kb_id, max_hops)
        return batch.get(entity_name, [])

    async def get_n_hop_neighbors_batch(self, entity_names: list[str], kb_id: str,
                                        max_hops: int = 3) -> dict[str, list[dict]]:
        max_hops = max(1, min(max_hops, self._max_hops_limit))

        def _query():
            return self._run_query(
                f"UNWIND $entities AS ent "
                f"MATCH path = (start:Entity {{name: ent, kb_id: $kb_id}})"
                f"-[:RELATED_TO*1..{max_hops}]->(neighbor:Entity {{kb_id: $kb_id}}) "
                f"RETURN start.name AS start_name, "
                f"  [n IN nodes(path) | n.name] AS path_names, "
                f"  [r IN relationships(path) | r.weight] AS path_weights",
                {"entities": entity_names, "kb_id": kb_id}
            )

        records = await thread_pool_exec(_query)

        result = {name: [] for name in entity_names}
        for rec in records:
            start = rec["start_name"]
            path = rec["path_names"]
            weights = rec["path_weights"]
            if start in result:
                result[start].append({"path": path, "weights": weights})
        return result

    async def delete_graph(self, tenant_id: str, kb_id: str) -> None:
        def _delete_neo4j():
            self._run_query(
                "MATCH (n:Entity {kb_id: $kb_id}) DETACH DELETE n",
                {"kb_id": kb_id}
            )
        await thread_pool_exec(_delete_neo4j)

        idxnm = search.index_name(tenant_id)
        await thread_pool_exec(
            settings.docStoreConn.delete,
            {"knowledge_graph_kwd": ["graph", "subgraph", "entity", "relation", "community_report"]},
            idxnm, kb_id
        )

    async def does_graph_contains(self, tenant_id: str, kb_id: str, doc_id: str) -> bool:
        def _check():
            records = self._run_query(
                "MATCH (n:Entity {kb_id: $kb_id}) "
                "WHERE $doc_id IN n.source_id "
                "RETURN count(n) > 0 AS has_doc",
                {"kb_id": kb_id, "doc_id": doc_id}
            )
            return records[0]["has_doc"] if records else False
        return await thread_pool_exec(_check)
