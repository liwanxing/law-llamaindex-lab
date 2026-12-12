"""第 1 层：PDF 文档解析 —— 用 LlamaIndex 的 reader 把 PDF 读成 Document。

    python -m app.parse_pdf

reader 做的事：把各种格式的文件（PDF/Word/HTML...）统一读成 Document 对象，
下游的切分、向量化、检索只认 Document，不用关心原文是什么格式。
"""

from __future__ import annotations

from pathlib import Path

from llama_index.core import Document
from llama_index.readers.file import PyMuPDFReader

from app.config import PDF_DIR


def load_pdf(path: Path) -> list[Document]:
    """读一份 PDF，返回 Document 列表（PyMuPDFReader 一页一个 Document）。"""
    return PyMuPDFReader().load_data(path)


def report(path: Path, docs: list[Document]) -> None:
    """打印一份 PDF 的解析结果：Document 数、字符数、空文本页、首个非空页的原文形态。"""
    total = sum(len(d.text) for d in docs)
    empty = [d.metadata.get("source") for d in docs if not d.text.strip()]
    print(f"\n===== {path.name} =====")
    print(f"Document 数：{len(docs)}（一页一个）")
    print(f"总字符数：{total}")
    print(f"空文本页：{len(empty)} 页 {empty}")

    first = next((d for d in docs if d.text.strip()), None)
    if first is None:
        print("  这份 PDF 一页文字都没提取出来——它没有文本层。")
        return
    print(f"  首个非空页 metadata：{first.metadata}")
    print(f"  文本前 300 字（repr 能看到真实换行位置）：\n{first.text[:300]!r}")


def main() -> None:
    """解析 data/pdf 下所有 PDF 并打印解析报告。"""
    for path in sorted(PDF_DIR.glob("*.pdf")):
        report(path, load_pdf(path))


if __name__ == "__main__":
    main()
