"""第 4 层：Embedding 与 Qdrant 入库 —— 把条文 Node 变成向量，存进向量库。

    python -m app.embed_index

第 3 层的 Node 已经是"能检索的单位"，但检索靠的不是文字，是向量：

    Node --embed_model--> 1024 维向量 --> Qdrant（向量 + 原文 + metadata 一起存）

这一层只管"写"，第 5 层管"读"。

为什么要 embedding：用户问"试用期最长多久"，条文写的是"不得超过六个月"，
字面并不重合。embedding 把文本映射到向量空间，意思相近的文本向量也相近，
所以"问法不同"也能搜到——这是关键词检索做不到的。
"""

from __future__ import annotations

import json
import logging
import shutil
import time

import numpy as np
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.schema import MetadataMode, TextNode
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from app.chunk_articles import load_article_nodes, pick
from app.config import (
    COLLECTION,
    EMBED_API_BASE,
    EMBED_MODEL,
    PDF_DIR,
    QDRANT_DIR,
    api_key,
)


def quiet_logs() -> None:
    """把会淹没演示输出的日志压掉：HTTP 客户端的请求日志、BM25 建索引的 DEBUG。

    LlamaIndex 导入 reader 时会 basicConfig 打开根 logger，于是每次 HTTP 请求都打一行 INFO；
    openai SDK 现在用的是 httpx2 这个分支，所以要连它一起压。
    想看真实调用（批量、耗时、状态码）不调用这个函数即可。
    """
    for name in ("httpx", "httpx2", "openai", "bm25s"):
        logging.getLogger(name).setLevel(logging.WARNING)


def build_embed_model() -> OpenAIEmbedding:
    """向量模型：OpenAI 兼容接口，换厂商只改 config.py 里的三行。

    硅基流动、阿里百炼、OpenAI 说的都是同一套 HTTP 协议，所以同一个适配类够用；
    换成 HuggingFace 本地模型则换成另一个适配类（`embed_model=` 传谁都一样）。
    """
    return OpenAIEmbedding(
        # 注意是 model_name 不是 model：`model` 只认 OpenAI 官方模型名（是个枚举），
        # 第三方模型名传进去会直接 ValueError；model_name 才是"原样发给服务端"的名字。
        model_name=EMBED_MODEL,
        api_base=EMBED_API_BASE,
        api_key=api_key("SILICONFLOW_API_KEY"),
        embed_batch_size=10,  # 一批最多 10 条：不少兼容接口对批量有上限，超了直接 400
    )


def build_index(nodes: list[TextNode], embed_model: OpenAIEmbedding, client: QdrantClient) -> VectorStoreIndex:
    """Node -> 向量 -> Qdrant。

    VectorStoreIndex 做的事：把每个 Node 的 get_content(EMBED) 交给 embed_model 算向量，
    再把「向量 + Node 原文 + metadata」一条条写进向量库。切分和入库是两步，它把这两步串起来了。
    """
    store = QdrantVectorStore(client=client, collection_name=COLLECTION)
    return VectorStoreIndex(
        nodes,
        storage_context=StorageContext.from_defaults(vector_store=store),
        embed_model=embed_model,
    )


def load_index(embed_model: OpenAIEmbedding, client: QdrantClient | None = None) -> VectorStoreIndex:
    """不重新入库，直接连上已有的 Qdrant 读（第 5 层起用它）。

    同一个进程里不能对同一个 path 开两个 QdrantClient（文件锁），所以复用传进来的 client。
    """
    client = client or QdrantClient(path=str(QDRANT_DIR))
    store = QdrantVectorStore(client=client, collection_name=COLLECTION)
    return VectorStoreIndex.from_vector_store(store, embed_model=embed_model)


def open_empty_store() -> QdrantClient:
    """打开一个空库：先把本地存储目录整个删掉，再让 QdrantClient 重新建。

    为什么不用 client.delete_collection()：实测本地模式下删完之后，新进程里旧数据又回来了
    （107 -> 214 -> 321，每次跑都多 107 条）——删除没有落盘。删目录最干净，重复跑不会攒数据。
    """
    if QDRANT_DIR.exists():
        shutil.rmtree(QDRANT_DIR)
    return QdrantClient(path=str(QDRANT_DIR))


def cosine(a: list[float], b: list[float]) -> float:
    """余弦相似度：两个向量夹角的余弦，范围 -1~1，越大越像。"""
    x, y = np.array(a), np.array(b)
    return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))


def show_embedding(embed_model: OpenAIEmbedding, node: TextNode) -> None:
    """1. 一条条文 -> 一个 1024 维向量。"""
    print("\n----- 1. 一条条文变成向量 -----")
    text = node.get_content(MetadataMode.EMBED)  # 被嵌入的不是 node.text，是 metadata + 正文
    start = time.time()
    vector = embed_model.get_text_embedding(text)
    print(f"被嵌入的文本（{len(text)} 字符）：{text[:70]!r}")
    print(f"向量：{len(vector)} 维，前 5 维 {[round(v, 4) for v in vector[:5]]}，耗时 {time.time() - start:.2f}s")


def show_similarity(embed_model: OpenAIEmbedding, nodes: list[TextNode]) -> None:
    """2. 意思越近，向量夹角越小。用三条真实条文两两算余弦相似度。"""
    print("\n----- 2. 相似度：意思越近，夹角越小 -----")
    picks = [pick(nodes, "第二十一条"), pick(nodes, "第二十条"), pick(nodes, "第十九条")]
    vectors = [embed_model.get_text_embedding(n.get_content(MetadataMode.EMBED)) for n in picks]
    for i, j in ((0, 1), (0, 2)):
        print(f"{picks[i].metadata['article']} × {picks[j].metadata['article']}：{cosine(vectors[i], vectors[j]):.4f}")
    print("两条都讲劳动合同（期限/试用期）的一条更高，和讲'书面形式'的一条更低")


def show_storage(client: QdrantClient) -> None:
    """3. 库里到底存了什么：向量 + 原文 + metadata + 整个 Node 的 JSON。"""
    print("\n----- 3. Qdrant 里存了什么 -----")
    params = client.get_collection(COLLECTION).config.params.vectors
    print(f"集合 {COLLECTION}：{client.count(COLLECTION).count} 个点；向量 {params.size} 维，距离度量 {params.distance}")
    records, _ = client.scroll(COLLECTION, limit=1, with_payload=True, with_vectors=True)
    payload = records[0].payload
    node = json.loads(payload["_node_content"])
    print(f"payload 的键：{sorted(payload)}")
    print(f"  article={payload['article']}  chapter={payload['chapter']}  page={payload['page']}")
    print(f"  _node_content：整个 Node 序列化成的 JSON（{len(payload['_node_content'])} 字符），字段 {sorted(node)[:8]} …")
    print(f"  原文就在里面：{node['text'][:40]!r}")
    print(f"  向量前 3 维：{[round(v, 4) for v in records[0].vector[:3]]}")


def show_reload(embed_model: OpenAIEmbedding, client: QdrantClient) -> None:
    """4. 入库之后不用再算向量：from_vector_store 直接连库读，原文和 metadata 都在。"""
    print("\n----- 4. 从库里加载，不用重新嵌入 -----")
    index = load_index(embed_model, client)
    found = index.as_retriever(similarity_top_k=1).retrieve("试用期最长多久")
    node = found[0].node
    print(f"取回 1 个 Node：{node.metadata['article']}（第 {node.metadata['page']} 页），相似度 {found[0].score:.4f}")
    print(f"正文还在：{node.text[:40]!r}")


def main() -> None:
    """把有文本层的 PDF 逐份入库，逐步打印：向量长什么样、库里存了什么、能不能读回来。"""
    quiet_logs()
    embed_model = build_embed_model()
    client = open_empty_store()

    for path in sorted(PDF_DIR.glob("*.pdf")):
        nodes = load_article_nodes(path)
        if not nodes:
            print(f"\n===== {path.name}：没有文本层，跳过（见第 1 层笔记） =====")
            continue
        print(f"\n===== {path.name}：{len(nodes)} 个条文 Node =====")
        build_index(nodes, embed_model, client)
        show_embedding(embed_model, pick(nodes, "第二十一条"))
        show_similarity(embed_model, nodes)
        show_storage(client)
        show_reload(embed_model, client)

    client.close()  # 本地模式持有文件锁，显式关掉，免得解释器退出时再报一遍


if __name__ == "__main__":
    main()
