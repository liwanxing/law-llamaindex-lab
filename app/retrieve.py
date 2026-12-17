"""第 5 层：Retriever 检索 —— 只做"找"，不做"答"。

    python -m app.retrieve        # 需要先跑第 4 层入库

第 4 层把条文变成向量存进了 Qdrant；这一层把问题也变成向量，去库里找最相近的几条。
Retriever 的输出是"带分数的 Node 列表"，不是答案——把条文交给大模型生成答案是第 6 层的事。

    问题 --embed_model--> 向量 --余弦相似度--> Qdrant 里最近的 top_k 个点 --> NodeWithScore
"""

from __future__ import annotations

from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.core.schema import NodeWithScore
from llama_index.core.vector_stores import FilterOperator, MetadataFilter, MetadataFilters

from app.embed_index import build_embed_model, load_index, quiet_logs

QUESTION = "试用期最长多久"
OUT_OF_SCOPE = "公司年假有几天"  #: 劳动法里没有这条，检索只能硬凑出几条不相干的
CUTOFF = 0.6  #: 相似度阈值，低于它的直接丢掉
CHAPTER = "第三章 劳动合同和集体合同"


def brief(found: list[NodeWithScore]) -> str:
    """把检索结果压成一行：条号(分数)。"""
    return "  ".join(f"{item.node.metadata['article']}({item.score:.3f})" for item in found)


def show_top_k(index) -> None:
    """1. top_k：要最相近的前几条。"""
    print("\n----- 1. top_k：只取最相近的前几条 -----")
    for k in (1, 3, 5):
        found = index.as_retriever(similarity_top_k=k).retrieve(QUESTION)
        print(f"top_k={k}：{brief(found)}")
    print("注意 top_k=1 的那条在 top_k=3 里还是第一名——向量检索是「排序」，不是「筛选」")


def show_detail(found: list[NodeWithScore]) -> None:
    """2. 检索结果长什么样：分数 + 出处 + 原文。"""
    print("\n----- 2. 一条检索结果包含什么 -----")
    for i, item in enumerate(found):
        node = item.node
        print(f"[{i}] 相似度 {item.score:.4f}  {node.metadata['article']}  {node.metadata['chapter']}  第 {node.metadata['page']} 页")
        print(f"    {node.text[:60]!r}")


def show_cutoff(found: list[NodeWithScore]) -> None:
    """3. 相似度阈值：分数太低的丢掉，别把凑数的结果喂给大模型。"""
    print("\n----- 3. 相似度阈值 -----")
    kept = SimilarityPostprocessor(similarity_cutoff=CUTOFF).postprocess_nodes(found, query_str=QUESTION)
    print(f"阈值 {CUTOFF}：{len(found)} 条 -> 留下 {len(kept)} 条")
    print(f"丢掉的是：{[item.node.metadata['article'] for item in found if item not in kept]}")


def show_filters(index) -> None:
    """4. metadata 过滤：先按条件缩小范围，再在范围里做向量检索。

    过滤条件会被翻译成 Qdrant 的 payload 过滤——因为第 4 层把 metadata 和向量存在同一条记录里。
    """
    print("\n----- 4. metadata 过滤 -----")
    filters = MetadataFilters(
        filters=[MetadataFilter(key="chapter", value=CHAPTER, operator=FilterOperator.EQ)]
    )
    found = index.as_retriever(similarity_top_k=3, filters=filters).retrieve(QUESTION)
    print(f"限定在「{CHAPTER}」：{brief(found)}")


def show_out_of_scope(index) -> None:
    """5. 库里没有答案的问题：照样返回 top_k 条，但分数都低。"""
    print("\n----- 5. 库里没有答案时 -----")
    found = index.as_retriever(similarity_top_k=3).retrieve(OUT_OF_SCOPE)
    print(f"问「{OUT_OF_SCOPE}」：{brief(found)}")
    print("分数看着并不低（0.69，和正确答案的 0.72 只差 0.03）——相似度衡量的是「像不像」，不是「有没有答案」。")
    print("所以拒答不能靠检索器：要么用阈值砍掉（会误伤），要么在 prompt 里要求模型「找不到就说没有」（第 6 层）。")


def main() -> None:
    """从 Qdrant 读出第 4 层入库的向量库，逐个演示检索器的用法。"""
    quiet_logs()
    index = load_index(build_embed_model())
    found = index.as_retriever(similarity_top_k=5).retrieve(QUESTION)
    show_top_k(index)
    show_detail(found[:3])
    show_cutoff(found)
    show_filters(index)
    show_out_of_scope(index)
    index.vector_store.client.close()  # 本地模式持有文件锁，显式关掉


if __name__ == "__main__":
    main()
