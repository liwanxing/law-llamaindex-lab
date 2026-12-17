"""第 7 层：混合检索与 Rerank —— 向量 + 关键词两路召回，再用重排模型精排。

    python -m app.hybrid_rerank        # 需要先跑第 4 层入库

第 5 层的向量检索有两个短板（都是实测出来的）：

  1. 遇到条号、专有名词这类"字面必须对上"的查询，向量不如关键词精确；
  2. 相似度是粗排：正确答案 0.72，无关的也能有 0.69（第 5 层），光看分数分不出好坏。

所以生产里的 RAG 通常是三段式：

    向量检索 ┐
            ├─ 融合（RRF：按名次合并，不比分数）─> 粗排 top_k ─> Rerank 精排 ─> LLM
    BM25    ┘

每一段只做一件事：融合负责"别漏"，重排负责"排对"，生成负责"说人话"。
"""

from __future__ import annotations

import httpx
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.retrievers.fusion_retriever import FUSION_MODES
from llama_index.core.schema import MetadataMode, NodeWithScore
from llama_index.retrievers.bm25 import BM25Retriever

from app.chunk_articles import load_article_nodes
from app.config import EMBED_API_BASE, PDF_DIR, RERANK_MODEL, api_key
from app.embed_index import build_embed_model, load_index, quiet_logs
from app.query import LAW_QA_TEMPLATE, build_llm
from app.retrieve import brief

QUESTION = "试用期最长多久"
#: BM25 的分词正则：默认的 \b\w\w+\b 会把一整句没有空格的中文当成一个词，中文得按单字切
CHINESE_TOKEN_PATTERN = r"(?u)[\u4e00-\u9fff]|[a-zA-Z0-9]+"
TOP_K = 5  #: 粗排召回几条
TOP_N = 2  #: 精排后留几条给大模型


def build_bm25(nodes) -> BM25Retriever:
    """关键词检索：BM25 按词频和逆文档频率打分，完全不看语义。

    它和向量检索是互补的：向量擅长"换种说法也能搜到"，BM25 擅长"字面必须对上"。
    """
    return BM25Retriever.from_defaults(
        nodes=nodes,
        similarity_top_k=TOP_K,
        skip_stemming=True,  # 英文词干提取对中文没意义
        token_pattern=CHINESE_TOKEN_PATTERN,
    )


def build_fusion(vector, bm25, llm) -> QueryFusionRetriever:
    """两路召回融合成一路。

    RRF（倒数排名融合）只看名次不看分数：每条的结果按 1/(k+名次) 累加。
    所以向量相似度 0.72 和 BM25 得分 12.3 这种量纲完全不同的分数，才能直接合并。
    """
    return QueryFusionRetriever(
        [vector, bm25],
        llm=llm,  # num_queries=1 时不会真的调它，但构造函数要求能解析出一个 LLM
        mode=FUSION_MODES.RECIPROCAL_RANK,
        similarity_top_k=TOP_K,
        num_queries=1,  # 1 = 不让 LLM 改写问题，只融合两路；想改写就设 4
        use_async=False,
    )


class SiliconFlowRerank(BaseNodePostprocessor):
    """用硅基流动的 bge-reranker-v2-m3 精排。

    LlamaIndex 没有这个模型的官方集成，所以自己实现一个后处理器：
    继承 BaseNodePostprocessor，实现 _postprocess_nodes——框架在"检索之后、生成之前"调用它。

    重排模型和向量模型的区别：向量模型把问题和条文**分开**编码成向量再比距离，
    重排模型把"问题 + 条文"**拼在一起**过一遍交叉注意力，直接输出相关性分数，所以更准但更慢。
    """

    top_n: int = TOP_N
    model: str = RERANK_MODEL
    api_base: str = EMBED_API_BASE

    def _postprocess_nodes(self, nodes, query_bundle=None, query_str=None) -> list[NodeWithScore]:
        query = query_str or (query_bundle.query_str if query_bundle else "")
        response = httpx.post(
            f"{self.api_base}/rerank",
            headers={"Authorization": f"Bearer {api_key('SILICONFLOW_API_KEY')}"},
            json={
                "model": self.model,
                "query": query,
                "documents": [item.node.get_content(MetadataMode.LLM) for item in nodes],
                "top_n": len(nodes),
            },
            timeout=60,
        )
        response.raise_for_status()
        ranked = sorted(response.json()["results"], key=lambda item: item["relevance_score"], reverse=True)
        return [
            NodeWithScore(node=nodes[item["index"]].node, score=item["relevance_score"])
            for item in ranked[: self.top_n]
        ]


def show_three_ways(vector, bm25, fusion) -> None:
    """1. 同一个问题，三种检索器各返回什么。"""
    print("\n----- 1. 向量 / BM25 / 融合 -----")
    for name, retriever in (("向量", vector), ("BM25", bm25), ("融合", fusion)):
        print(f"{name}：{brief(retriever.retrieve(QUESTION))}")
    print("融合后的名次是两路名次折算出来的，分数（0.0x）已经不是余弦相似度了")


def show_rerank(fusion) -> None:
    """2. Rerank：粗排 5 条交给重排模型，按"问题和这条配不配"重新打分。"""
    print("\n----- 2. Rerank 精排 -----")
    rough = fusion.retrieve(QUESTION)
    print("粗排（RRF 融合名次）：")
    for item in rough:
        print(f"  {item.node.metadata['article']}  {item.score:.4f}")
    fine = SiliconFlowRerank(top_n=TOP_N).postprocess_nodes(rough, query_str=QUESTION)
    print("精排（重排模型的相关性分数）：")
    for item in fine:
        print(f"  {item.node.metadata['article']}  {item.score:.4f}")


def show_pipeline(fusion, llm) -> None:
    """3. 三段式串起来：融合召回 -> 重排 -> 生成。"""
    print("\n----- 3. 混合检索 + 重排 + 生成 -----")
    engine = RetrieverQueryEngine.from_args(
        retriever=fusion,
        llm=llm,
        node_postprocessors=[SiliconFlowRerank(top_n=TOP_N)],
        text_qa_template=LAW_QA_TEMPLATE,
    )
    response = engine.query(QUESTION)
    print(f"问：{QUESTION}")
    print(f"答：{response}")
    print("最终喂给模型的条文：" + "  ".join(item.node.metadata["article"] for item in response.source_nodes))


def main() -> None:
    """粗排（融合）-> 精排（重排）-> 生成，逐步演示每一段改变了什么。"""
    quiet_logs()

    nodes: list = []
    for path in sorted(PDF_DIR.glob("*.pdf")):
        nodes = load_article_nodes(path)
        if nodes:
            break
    if not nodes:
        raise SystemExit("data/pdf 下没有带文本层的 PDF")

    index = load_index(build_embed_model())
    llm = build_llm()
    vector = index.as_retriever(similarity_top_k=TOP_K)
    bm25 = build_bm25(nodes)  # BM25 是内存里的倒排索引，直接吃 Node，不走 Qdrant
    fusion = build_fusion(vector, bm25, llm)

    show_three_ways(vector, bm25, fusion)
    show_rerank(fusion)
    show_pipeline(fusion, llm)
    index.vector_store.client.close()


if __name__ == "__main__":
    main()
