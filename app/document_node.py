"""第 2 层：Document 与 Node —— 切分前后的两种数据结构。

    python -m app.document_node

Document 是"读进来的整体"，Node 是"能被检索的单位"。
这一层不关心切得好不好（那是第 3 层的事），只看清两件事：
Document 里装了什么；Node 从哪来、比 Document 多了什么。
"""

from __future__ import annotations

from pathlib import Path

from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import (
    Document,
    MetadataMode,
    Node,
    NodeRelationship,
    TextNode,
)

from app.config import PDF_DIR
from app.parse_pdf import load_pdf

PAGE = 0  #: 拿第几页做示范（从 0 数）
CHUNK_SIZE = 120  #: 只是为了切出几个 Node 看结构，不是认真的切分参数
SHOW = 6  #: 表格最多打印几个 Node


def load_text_pdf(path: Path) -> list[Document]:
    """读一份 PDF，丢掉空文本页——扫描页没有文字，留着只会切出空 Node。"""
    return [doc for doc in load_pdf(path) if doc.text.strip()]


def split(doc: Document, chunk_size: int = CHUNK_SIZE) -> list[TextNode]:
    """Document -> Node。切分策略不是这一层的重点，用默认的句子切分器即可。"""
    splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=0)
    return splitter.get_nodes_from_documents([doc])


def mro(obj: object) -> str:
    """类型名 + 继承链，例如 Document -> Node -> BaseNode（框架基类不显示）。"""
    skip = {"BaseComponent", "BaseModel", "object"}
    return " -> ".join(c.__name__ for c in type(obj).__mro__ if c.__name__ not in skip)


def rel_id(node: TextNode, rel: NodeRelationship) -> str:
    """某种关系指向的节点 id（取前 8 位）；没有这种关系就显示 -。"""
    info = node.relationships.get(rel)
    return info.node_id[:8] if info else "-"


def show_document(doc: Document) -> None:
    """1. Document 里有什么。"""
    print("\n----- 1. Document 里有什么 -----")
    print(f"继承链：{mro(doc)}")
    # Document 本身就是一个 Node：它是这棵"节点树"的根，所以下面的 relationships 是空的
    print(f"isinstance(doc, Node)：{isinstance(doc, Node)}")
    print(f"全部字段：{list(type(doc).model_fields)}")
    print(f"id_：{doc.id_}")
    print(f"metadata：{doc.metadata}")
    print(f"relationships：{doc.relationships}")
    # 文字真正存在 doc.text_resource.text 里，doc.text 只是取它的属性（兼容旧版写法）
    print(f"text 长度：{len(doc.text)}")


def show_nodes(nodes: list[TextNode]) -> None:
    """2. 切分之后：Node 长什么样。"""
    print(f"\n----- 2. 切分之后：1 个 Document -> {len(nodes)} 个 Node -----")
    print(f"继承链：{mro(nodes[0])}")
    print("  #  长度  start    end  SOURCE    PREVIOUS  NEXT      text")
    for i, node in enumerate(nodes[:SHOW]):
        print(
            f"{i:>3}  {len(node.text):>4}  {node.start_char_idx:>5}  {node.end_char_idx:>5}"
            f"  {rel_id(node, NodeRelationship.SOURCE)}"
            f"  {rel_id(node, NodeRelationship.PREVIOUS)}"
            f"  {rel_id(node, NodeRelationship.NEXT)}  {node.text[:20]!r}"
        )
    if len(nodes) > SHOW:
        print(f"      ……（共 {len(nodes)} 个）")


def show_what_nodes_add(doc: Document, nodes: list[TextNode]) -> None:
    """3. Node 比 Document 多了什么：切分器切的时候顺手挂上的三样东西。"""
    print("\n----- 3. Node 比 Document 多了什么 -----")
    in_range = sum(doc.text[n.start_char_idx : n.end_char_idx] == n.text for n in nodes)
    print(f"字符区间：{in_range}/{len(nodes)} 个 Node 满足 doc.text[start_char_idx:end_char_idx] == node.text")
    source_ok = all(n.ref_doc_id == doc.id_ for n in nodes)
    linked = sum(
        a.relationships[NodeRelationship.NEXT].node_id == b.id_
        for a, b in zip(nodes, nodes[1:])
    )
    print(f"关系：SOURCE 全部指向 Document 的 id_（{source_ok}）；相邻 Node 用 PREVIOUS/NEXT 串成链（{linked}/{len(nodes) - 1} 对）")
    print(f"metadata：{sum(n.metadata == doc.metadata for n in nodes)}/{len(nodes)} 个 Node 原样继承了 Document 的 metadata")


def show_get_content(doc: Document) -> None:
    """4. get_content：真正送给模型的文本不是 node.text，而是 metadata + text 拼出来的。

    MetadataMode 决定拼哪些 metadata：EMBED 是给 embedding 模型看的，LLM 是给大模型看的。
    文件路径对"这句话是什么意思"没有帮助，却会占 embedding 的输入——可以只对 EMBED 排除它。
    """
    print("\n----- 4. get_content：送给模型看的文本 -----")
    plain = split(doc)[0]
    quiet = split(Document(text=doc.text, metadata=dict(doc.metadata), excluded_embed_metadata_keys=["file_path"]))[0]
    print(f"NONE                ：{plain.get_content(MetadataMode.NONE)!r}")
    print(f"EMBED                ：{plain.get_content(MetadataMode.EMBED)!r}")
    print(f"LLM                  ：{plain.get_content(MetadataMode.LLM)!r}")
    print("把 file_path 加进 excluded_embed_metadata_keys 之后再切：")
    print(f"EMBED                ：{quiet.get_content(MetadataMode.EMBED)!r}")
    print(f"LLM                  ：{quiet.get_content(MetadataMode.LLM)!r}")


def show_id_and_hash(path: Path, doc: Document) -> None:
    """5. id_ 是随机生成的，hash 才是由内容算出来的。"""
    print("\n----- 5. id_ 与 hash -----")
    again = load_text_pdf(path)[PAGE]
    print(f"同一个文件读两次：id_ 相同？{again.id_ == doc.id_}    hash 相同？{again.hash == doc.hash}")


def show_page_boundaries(docs: list[Document]) -> None:
    """6. 一页一个 Document 的后果：PREVIOUS/NEXT 链每到页尾就断一次。"""
    print("\n----- 6. 一页一个 Document 的后果 -----")
    nodes = [node for doc in docs for node in split(doc)]
    breaks = sum(NodeRelationship.NEXT not in node.relationships for node in nodes)
    print(f"{len(docs)} 页 -> {len(nodes)} 个 Node；其中 NEXT 为空的 {breaks} 个（= 每一页的最后一个 Node）")


def main() -> None:
    """挑有文本层的 PDF，逐步打印 Document 与 Node 的结构。"""
    for path in sorted(PDF_DIR.glob("*.pdf")):
        docs = load_text_pdf(path)
        if not docs:
            print(f"\n===== {path.name}：没有文本层，跳过（见第 1 层笔记） =====")
            continue
        print(f"\n===== {path.name}：{len(docs)} 个有文字的页 =====")
        doc = docs[PAGE]
        nodes = split(doc)
        show_document(doc)
        show_nodes(nodes)
        show_what_nodes_add(doc, nodes)
        show_get_content(doc)
        show_id_and_hash(path, doc)
        show_page_boundaries(docs)


if __name__ == "__main__":
    main()
