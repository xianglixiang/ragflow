import logging
import os

from rag.graphrag.storage.base import GraphStorageBackend


def create_graph_storage() -> GraphStorageBackend:
    """Create the appropriate graph storage backend based on environment config.

    Reads GRAPH_STORAGE_BACKEND env var. Falls back to DocStore if Neo4j
    is configured but unreachable (startup-time fallback).
    """
    backend = os.environ.get("GRAPH_STORAGE_BACKEND", "docstore").lower().strip()

    if backend == "neo4j":
        try:
            from rag.graphrag.storage.neo4j_backend import Neo4jGraphBackend
            uri = os.environ.get("NEO4J_URI", "bolt://neo4j:7687")
            user = os.environ.get("NEO4J_USER", "neo4j")
            password = os.environ.get("NEO4J_PASSWORD", "")
            instance = Neo4jGraphBackend(uri=uri, user=user, password=password)
            logging.info(f"Graph storage: Neo4j backend active at {uri}")
            return instance
        except Exception as e:
            logging.warning(f"Neo4j backend failed to initialize, falling back to DocStore: {e}")

    from rag.graphrag.storage.doc_store_backend import DocStoreGraphBackend
    logging.info("Graph storage: DocStore backend active")
    return DocStoreGraphBackend()
