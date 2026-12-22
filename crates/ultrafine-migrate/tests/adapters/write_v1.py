"""Writes one store per Python adapter with `ultrafine-vec` 0.3.2 into the directory argv[1]."""

import sys
from importlib.metadata import version
from pathlib import Path

from langchain_core.embeddings import DeterministicFakeEmbedding
from llama_index.core.schema import NodeRelationship, RelatedNodeInfo, TextNode
from ultrafine_vec.integrations.langchain import UltrafineVectorStore
from ultrafine_vec.integrations.llamaindex import UltrafineLlamaIndexVectorStore
from ultrafine_vec.integrations.mem0 import UltrafineMem0VectorStore

assert version("ultrafine-vec") == "0.3.2"
root = Path(sys.argv[1])
UUID = "550e8400-e29b-41d4-a716-446655440000"

langchain = UltrafineVectorStore(
    DeterministicFakeEmbedding(size=8), persist_directory=root / "langchain", auto_persist=True
)
langchain.add_texts(["alpha", "beta"], metadatas=[{"n": 1}, {"n": 2}], ids=["doc#1", UUID])
langchain.client.close()

llamaindex = UltrafineLlamaIndexVectorStore(persist_dir=str(root / "llamaindex"), auto_persist=True)
nodes = [
    TextNode(id_="node-1", text="alpha", embedding=[1.0, 0.0]),
    TextNode(
        id_="node-2",
        text="beta",
        embedding=[0.0, 1.0],
        relationships={NodeRelationship.SOURCE: RelatedNodeInfo(node_id="source")},
    ),
]
llamaindex.add(nodes)
llamaindex.client.close()

mem0 = UltrafineMem0VectorStore("memories", embedding_model_dims=2, path=str(root / "mem0"))
mem0.insert(
    [[1.0, 0.0], [0.0, 1.0]],
    payloads=[{"data": "alpha", "user_id": "u"}, {"data": "beta", "user_id": "v"}],
    ids=["memory one", UUID],
)
