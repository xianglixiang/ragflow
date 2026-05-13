"""Tests for the graph storage backend system.

These tests validate the interface contract, factory behavior, and DocStore
backend without requiring a running ES/Neo4j instance.
"""

import os
import sys
import pytest
from unittest.mock import patch

# NetworkX is the only heavy dep needed for these tests
import networkx as nx


# --- Interface contract tests (no heavy imports needed) ---

def test_graph_change_dataclass():
    """Test GraphChange tracks node and edge changes."""
    # Import inline to avoid heavy module-level chain
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))
    from rag.graphrag.utils import GraphChange

    change = GraphChange()
    assert len(change.removed_nodes) == 0
    assert len(change.added_updated_nodes) == 0

    change.added_updated_nodes.add("EntityA")
    change.removed_edges.add(("EntityA", "EntityB"))
    assert "EntityA" in change.added_updated_nodes
    assert ("EntityA", "EntityB") in change.removed_edges


def test_backend_is_abstract():
    """Cannot instantiate GraphStorageBackend directly."""
    from rag.graphrag.storage.base import GraphStorageBackend
    with pytest.raises(TypeError):
        GraphStorageBackend()


def test_doc_store_is_subclass():
    """DocStoreGraphBackend is a proper subclass."""
    from rag.graphrag.storage.base import GraphStorageBackend
    from rag.graphrag.storage.doc_store_backend import DocStoreGraphBackend
    assert issubclass(DocStoreGraphBackend, GraphStorageBackend)


def test_required_methods():
    """All 6 required abstract methods exist on the ABC."""
    from rag.graphrag.storage.base import GraphStorageBackend
    required = {
        "get_graph", "set_graph", "get_n_hop_neighbors",
        "get_n_hop_neighbors_batch", "delete_graph", "does_graph_contains",
    }
    actual = {m for m in dir(GraphStorageBackend) if not m.startswith("_")}
    assert required.issubset(actual)


# --- DocStore backend unit tests ---

@pytest.fixture
def doc_store_backend():
    from rag.graphrag.storage.doc_store_backend import DocStoreGraphBackend
    return DocStoreGraphBackend()


@pytest.mark.asyncio
async def test_n_hop_returns_empty_for_unknown_entity(doc_store_backend):
    result = await doc_store_backend.get_n_hop_neighbors("NONEXISTENT", "kb123")
    assert result == []


@pytest.mark.asyncio
async def test_n_hop_batch_returns_empty_for_unknown(doc_store_backend):
    result = await doc_store_backend.get_n_hop_neighbors_batch(["A", "B"], "kb123")
    assert result == {"A": [], "B": []}


@pytest.mark.asyncio
async def test_n_hop_batch_empty_input(doc_store_backend):
    result = await doc_store_backend.get_n_hop_neighbors_batch([], "kb123")
    assert result == {}


# --- Factory tests ---

def test_factory_returns_docstore_by_default():
    with patch.dict(os.environ, {"GRAPH_STORAGE_BACKEND": "docstore"}):
        from rag.graphrag.storage.factory import create_graph_storage
        from rag.graphrag.storage.doc_store_backend import DocStoreGraphBackend
        backend = create_graph_storage()
        assert isinstance(backend, DocStoreGraphBackend)


def test_factory_falls_back_on_neo4j_failure():
    with patch.dict(os.environ, {
        "GRAPH_STORAGE_BACKEND": "neo4j",
        "NEO4J_URI": "bolt://localhost:7687",
        "NEO4J_USER": "neo4j",
        "NEO4J_PASSWORD": "test",
    }):
        with patch("rag.graphrag.storage.neo4j_backend.Neo4jGraphBackend.__init__",
                    side_effect=Exception("no neo4j")):
            from rag.graphrag.storage.factory import create_graph_storage
            from rag.graphrag.storage.doc_store_backend import DocStoreGraphBackend
            backend = create_graph_storage()
            assert isinstance(backend, DocStoreGraphBackend)
