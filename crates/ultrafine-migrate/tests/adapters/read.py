"""Reads the migrated stores of `write_v1.py` in the directory argv[1] with the current adapters."""

import sys
from pathlib import Path

from langchain_core.embeddings import DeterministicFakeEmbedding
from llama_index.core.vector_stores.types import VectorStoreQuery
from ultrafine_vec.integrations.langchain import UltrafineVectorStore
from ultrafine_vec.integrations.llamaindex import UltrafineLlamaIndexVectorStore
from ultrafine_vec.integrations.mem0 import UltrafineMem0VectorStore

root = Path(sys.argv[1])
UUID = "550e8400-e29b-41d4-a716-446655440000"

langchain = UltrafineVectorStore(
    DeterministicFakeEmbedding(size=8), persist_directory=root / "langchain"
)
docs = {d.id: d for d in langchain.similarity_search("alpha", k=2)}
assert docs.keys() == {"doc#1", UUID}, docs
assert langchain.similarity_search("alpha", k=1)[0].id == "doc#1"
[doc] = langchain.get_by_ids(["doc#1"])
assert (doc.id, doc.page_content, doc.metadata) == ("doc#1", "alpha", {"n": 1}), doc
langchain.add_texts(["gamma"], ids=["doc#1"])
assert langchain.client.count() == 2
langchain.delete(["doc#1", UUID])
assert langchain.client.count() == 0

llamaindex = UltrafineLlamaIndexVectorStore(persist_dir=str(root / "llamaindex"))
result = llamaindex.query(VectorStoreQuery(query_embedding=[1.0, 0.1], similarity_top_k=2))
assert result.ids == ["node-1", "node-2"], result
assert [n.get_content() for n in result.nodes or []] == ["alpha", "beta"]
llamaindex.delete("source")
llamaindex.delete_nodes(["node-1"])
assert llamaindex.client.count() == 0

mem0 = UltrafineMem0VectorStore(
    collection_name="memories", embedding_model_dims=2, path=str(root / "mem0")
)
got = mem0.get("memory one")
assert got is not None and got.id == "memory one", got
assert got.payload == {"data": "alpha", "user_id": "u"}, got
hits = mem0.search("", [1.0, 0.0], top_k=2, filters={"user_id": "v"})
assert [h.id for h in hits] == [UUID], hits
mem0.delete("memory one")
assert mem0.get("memory one") is None
print("MIGRATED_ADAPTERS_OK")
