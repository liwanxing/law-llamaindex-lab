"""第 3 层：文本切分与 Metadata —— 按条文切，每块带出处。

    python -m app.chunk_articles

第 1 层把 PDF 读成"一页一个 Document"，第 2 层看清了 Document -> Node 的结构。
这一层解决第 1 层笔记里留下的两个真问题：

  1. PDF 的文字是按版面宽度断行的（"试\\n用期"），直接切会把词劈开；
  2. 一页一个 Document，条文会被页拦腰截断，出处也只剩粗糙的"第几页"。

做法分三步，每一步都是下一层（embedding / 检索）的前置条件：

  清洗  去页码页脚、接回断行、整份法律合成一个 Document（页不再切断条文）
    ↓
  切分  自己写一个 TextSplitter，一条一个 Node（框架负责补 id / 关系 / 字符区间）
    ↓
  出处  用框架算好的 start_char_idx 回查页码和章，写进 metadata

为什么不用框架自带的 SentenceSplitter：它是"按 token 数切"的，不懂法律条文的边界，
会把条文拦腰劈开（见 show_compare 的实测）。切分策略是这一层的核心。
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from llama_index.core.node_parser import SentenceSplitter, TextSplitter
from llama_index.core.schema import Document, MetadataMode, NodeRelationship, TextNode

from app.config import PDF_DIR
from app.document_node import load_text_pdf

# ---- 文本规律（都来自实跑 data/pdf/劳动法.pdf 得到的真实形态）----

# 条标题：必须顶格，且"条"后面紧跟一个全角空格。
# 全角空格这个条件不能省：正文里有"第三十六条、第三十八条规定的"这种交叉引用也顶格，
# 但它"条"后面是顿号，不匹配，所以不会被误认成一条的标题。
ARTICLE_HEAD = re.compile(r"^第[一二三四五六七八九十百零]+条　", re.MULTILINE)

# 章标题：同样顶格 + 全角空格。注意目录里也有 13 个一模一样的章标题，得靠位置区分（见 body_start）。
CHAPTER_HEAD = re.compile(r"^第[一二三四五六七八九十百零]+章　", re.MULTILINE)
CHAPTER_LINE = re.compile(r"^(第[一二三四五六七八九十百零]+章)　+(.*)$")

# PDF 排版垃圾：页码被拆成"—""９""１""—"好几行；页脚是"全国人民代表大会常务委员会公报２０１９·１"
PAGE_NUMBER = re.compile(r"[—－\-0-9０-９]+")
FOOTER = re.compile(r"公报[０-９0-9]{4}")

# 段落边界：上一行以这些标点收尾，说明话说完了；下一行以"（一）"开头，说明是新的列举项
PARAGRAPH_END = "。；：？！”"
ITEM_HEAD = re.compile(r"^（[一二三四五六七八九十]+）")

SHOW = 6  #: 表格最多打印几个 Node
COMPARE_CHUNK_SIZE = 200  #: 对照组 SentenceSplitter 的 chunk_size（单位是 token，不是字数）


@dataclass
class Block:
    """清洗后的一个自然段。page 是它从 PDF 第几页开始（从 1 数），end_page 是在第几页结束。"""

    text: str
    page: int
    end_page: int


# ---------------------------------------------------------------- 1. 清洗


def is_noise(line: str) -> bool:
    """这一行是不是 PDF 排版留下的垃圾：空行、页码、页脚。"""
    stripped = line.strip()
    if not stripped:
        return True
    if PAGE_NUMBER.fullmatch(stripped):
        return True
    return bool(FOOTER.search(stripped))


def read_lines(docs: list[Document]) -> Iterator[tuple[str, int]]:
    """把"一页一个 Document"摊平成 (行, 页码) 的流。

    页码直接用 reader 写在 metadata["source"] 里的那个（第 1 层打印过），不自己数：
    load_text_pdf 丢掉了空文本页，自己数页码会错位。
    """
    for doc in docs:
        page = int(doc.metadata["source"])
        for line in doc.text.splitlines():
            if not is_noise(line):
                yield line.strip(), page


def starts_new_paragraph(prev: str, line: str) -> bool:
    """line 是不是新段落的开头？prev 是已经接好的上一段文本（它的结尾就是上一行的结尾）。

    PDF 只记录"每个字画在纸上什么位置"，不记录"哪句话在哪一行"，所以只能靠标点和版式猜。
    """
    if ARTICLE_HEAD.match(line) or CHAPTER_HEAD.match(line):
        return True  # 条、章一律顶格另起
    if CHAPTER_HEAD.match(prev):
        return True  # 章标题自己占一行，不和后面的条文粘在一起
    if prev.endswith(PARAGRAPH_END):
        return True  # 上一行以句末标点收尾，话说完了
    return bool(ITEM_HEAD.match(line))  # （一）（二）… 各项另起


def reflow(lines: Iterable[tuple[str, int]]) -> list[Block]:
    """把 PDF 的视觉断行接回自然段。

    "试\\n用期"这种断法不是 bug，是 PDF 的本来面目；接回去之后才是"能切"的文本。
    中文之间不补空格——补了反而把词拆开。
    """
    blocks: list[Block] = []
    for line, page in lines:
        if blocks and not starts_new_paragraph(blocks[-1].text, line):
            blocks[-1].text += line
            blocks[-1].end_page = page
        else:
            blocks.append(Block(line, page, page))
    return blocks


def build_document(blocks: list[Block], path: Path) -> tuple[Document, list[tuple[int, int]]]:
    """整份法律合成一个 Document，顺手记下每一页从全文第几个字符开始。

    第 1 层是一页一个 Document，代价是：条文被页切断、PREVIOUS/NEXT 链每页断一次（第 2 层笔记）。
    合成一个之后条文连续了，出处也能精确到"这条在第几页"——page_marks 就是查页码用的目录。
    """
    texts: list[str] = []
    page_marks: list[tuple[int, int]] = []  # (这一页从第几个字符开始, 页码)
    offset = 0
    for block in blocks:
        if not page_marks or page_marks[-1][1] != block.page:
            page_marks.append((offset, block.page))
        texts.append(block.text)
        offset += len(block.text) + 1  # +1 是段与段之间那个换行

    doc = Document(
        text="\n".join(texts),
        metadata={"file_name": path.name, "file_path": str(path)},
        # metadata 不是越多越好：embedding 看到的是"metadata + 正文"拼出来的文本（第 2 层笔记），
        # 路径和页码对"这句话什么意思"没有帮助，只会稀释语义，所以不给 embedding 看；
        # 但页码是出处，回答里要写"第二十一条，第 3 页"，所以给 LLM 看。
        # file_path 两条都排除，只是留着做溯源（程序里能点回原文件），不进模型输入。
        excluded_embed_metadata_keys=["file_path", "page"],
        excluded_llm_metadata_keys=["file_path"],
    )
    return doc, page_marks


def body_start(text: str) -> int:
    """正文从全文第几个字符开始：紧挨在第一条前面的那个章标题。

    目录里的 13 个章标题和正文的一模一样，只能靠位置区分：
    正文的第一章紧贴着第一条，所以"第一条之前最后一个章标题"就是正文起点。
    """
    first_article = ARTICLE_HEAD.search(text)
    if first_article is None:
        return 0
    before = [m.start() for m in CHAPTER_HEAD.finditer(text) if m.start() < first_article.start()]
    return before[-1] if before else first_article.start()


def find_chapters(text: str) -> list[tuple[int, str]]:
    """正文里的章标题表：[(章标题在全文的偏移, "第三章 劳动合同和集体合同"), ...]。"""
    start = body_start(text)
    marks: list[tuple[int, str]] = []
    for match in CHAPTER_HEAD.finditer(text):
        if match.start() < start:
            continue  # 目录里的章标题
        line = text[match.start() : text.find("\n", match.start())]
        number, title = CHAPTER_LINE.match(line).groups()
        marks.append((match.start(), f"{number} {title.replace('　', '')}"))  # "第五章　工　　资" -> "第五章 工资"
    return marks


def page_at(page_marks: list[tuple[int, int]], offset: int) -> int:
    """某个字符偏移落在 PDF 的第几页：取最后一个"起始偏移 <= offset"的页。"""
    page = page_marks[0][1]
    for start, page_no in page_marks:
        if start > offset:
            break
        page = page_no
    return page


def chapter_at(chapter_marks: list[tuple[int, str]], offset: int) -> str:
    """某个字符偏移属于哪一章：取最后一个"起始偏移 <= offset"的章标题。"""
    chapter = ""
    for start, title in chapter_marks:
        if start > offset:
            break
        chapter = title
    return chapter


# ---------------------------------------------------------------- 2. 切分


class ArticleSplitter(TextSplitter):
    """按"第X条"切：一条一个 Node。

    继承 TextSplitter 只需要实现 split_text(text) -> list[str]，返回的每一段就是一个 Node 的正文。
    剩下的是框架的活（NodeParser._postprocess_parsed_nodes）：
      - 在 Document 里 find 出每段，算出 start_char_idx / end_char_idx；
      - 挂 SOURCE（指向 Document）和相邻 Node 的 PREVIOUS / NEXT；
      - 把 Document 的 metadata 和 excluded_*_metadata_keys 继承给每个 Node。

    所以"切"和"补出处"是两件事：这里只管切，出处在 attach_citations 里补。
    """

    def split_text(self, text: str) -> list[str]:
        # 第一条之前是修改决定、标题、修正记录、目录——不是条文，不切进来
        starts = [match.start() for match in ARTICLE_HEAD.finditer(text)]
        chunks: list[str] = []
        for i, start in enumerate(starts):
            end = starts[i + 1] if i + 1 < len(starts) else len(text)
            chunk = text[start:end]
            # 下一章的标题行会跟在上一条的屁股后面，切掉（章信息进 metadata，不重复进正文）
            chapter = CHAPTER_HEAD.search(chunk)
            if chapter:
                chunk = chunk[: chapter.start()]
            chunks.append(chunk.strip())
        return chunks


# ---------------------------------------------------------------- 3. 出处


def attach_citations(
    nodes: list[TextNode],
    page_marks: list[tuple[int, int]],
    chapter_marks: list[tuple[int, str]],
) -> None:
    """给每个 Node 补出处：条号、所属章、起始页码。

    框架只保证"切出来的正文是 Document 的子串"，它不懂条号和章。
    这里借它算好的 start_char_idx 去两张表里回查——这就是第 2 层里那两个字符区间真正的用处。
    """
    for node in nodes:
        node.metadata["article"] = node.text.split("　", 1)[0]
        node.metadata["chapter"] = chapter_at(chapter_marks, node.start_char_idx)
        node.metadata["page"] = page_at(page_marks, node.start_char_idx)


def parse_articles(doc: Document, page_marks: list[tuple[int, int]]) -> list[TextNode]:
    """第 3 层的产出：清洗后的整份 Document -> 带出处的条文 Node 列表。"""
    nodes = ArticleSplitter().get_nodes_from_documents([doc])
    attach_citations(nodes, page_marks, find_chapters(doc.text))
    return nodes


def load_article_nodes(path: Path) -> list[TextNode]:
    """一份 PDF -> 带出处的条文 Node 列表。第 4 层起直接复用，不用再关心清洗细节。"""
    blocks = reflow(read_lines(load_text_pdf(path)))
    doc, page_marks = build_document(blocks, path)
    return parse_articles(doc, page_marks)


def parse_articles(doc: Document, page_marks: list[tuple[int, int]]) -> list[TextNode]:
    """第 3 层的产出：清洗后的整份 Document -> 带出处的条文 Node 列表。"""
    nodes = ArticleSplitter().get_nodes_from_documents([doc])
    attach_citations(nodes, page_marks, find_chapters(doc.text))
    return nodes


def load_article_nodes(path: Path) -> list[TextNode]:
    """一份 PDF -> 带出处的条文 Node 列表。第 4 层起直接复用这一份，不用再关心清洗细节。"""
    blocks = reflow(read_lines(load_text_pdf(path)))
    doc, page_marks = build_document(blocks, path)
    return parse_articles(doc, page_marks)


# ---------------------------------------------------------------- 4. 演示


def show_raw_problems(docs: list[Document]) -> None:
    """1. 清洗前：PDF 提取出来的文本长什么样。"""
    print("\n----- 1. 清洗前：PDF 文本的毛病 -----")
    raw = "\n".join(doc.text for doc in docs)
    lines = raw.splitlines()
    broken = sum(
        1
        for line in lines
        if line and not line.endswith(PARAGRAPH_END) and not CHAPTER_HEAD.match(line)
    )
    noise = [line for line in lines if is_noise(line)]
    print(f"原始文本：{len(docs)} 页 / {len(raw)} 字符 / {len(lines)} 行")
    print(f"不以句末标点结尾的行：{broken} 行（绝大多数是被版面宽度切断的半句话）")
    print(f"页码/页脚噪声行：{len(noise)} 行，例如 {noise[1:7]}")
    at = raw.find("第二十一条")
    print(f"第二十一条在原文里：{raw[at : at + 32]!r}")


def show_cleaned(blocks: list[Block], page_marks: list[tuple[int, int]]) -> None:
    """2. 清洗后：断行接回去了，整份法律是一个 Document。"""
    print("\n----- 2. 清洗后：断行接回自然段，页不再是边界 -----")
    cross = [block for block in blocks if block.page != block.end_page]
    print(f"自然段：{len(blocks)} 个；跨页的 {len(cross)} 个（页尾没写完，下一页接着写）")
    print(f"页码表 page_marks（偏移, 页码）：{page_marks}")
    if cross:
        print(f"跨页例子（第 {cross[0].page}~{cross[0].end_page} 页）：{cross[0].text[:50]!r}")


def pick(nodes: list[TextNode], article: str) -> TextNode:
    """按条号取一个 Node（演示用）。"""
    return next(node for node in nodes if node.metadata["article"] == article)


def show_nodes(doc: Document, nodes: list[TextNode]) -> None:
    """3. 切分结果：一条一个 Node，每块带出处。"""
    print(f"\n----- 3. 按条文切：1 个 Document -> {len(nodes)} 个 Node -----")
    print(f"正文之前的前言/目录 {body_start(doc.text)} 字符没有切进来（修改决定、目录、修正记录都不是条文）")
    print("  #   长度   页  条号        章                        开头")
    for i, node in enumerate(nodes[:SHOW]):
        meta = node.metadata
        print(
            f"{i:>3}  {len(node.text):>5}  {meta['page']:>3}  {meta['article']:<10}"
            f"  {meta['chapter']:<22}  {node.text[:22]!r}"
        )
    if len(nodes) > SHOW:
        print(f"      ……（共 {len(nodes)} 个）")


def show_citation_check(nodes: list[TextNode], doc: Document, docs: list[Document]) -> None:
    """4. 出处对不对：字符区间、页码、章、是否丢字，四样都回原文核对一遍。"""
    print("\n----- 4. 出处核对 -----")
    pages = {int(d.metadata["source"]): d for d in docs}
    in_range = sum(doc.text[n.start_char_idx : n.end_char_idx] == n.text for n in nodes)
    page_ok = sum(n.metadata["article"] in pages[n.metadata["page"]].text for n in nodes)
    flat = re.sub(r"\s|　", "", doc.text)  # 把空白全去掉再比对，避开排版差异
    chapter_ok = sum(
        bool(n.metadata["chapter"]) and n.metadata["chapter"].replace(" ", "") in flat
        for n in nodes
    )
    print(f"字符区间：{in_range}/{len(nodes)} 个 Node 满足 doc.text[start:end] == node.text")
    print(f"页码：{page_ok}/{len(nodes)} 个 Node 的条号确实出现在它标的那一页原文里")
    print(f"章：{chapter_ok}/{len(nodes)} 个 Node 的章标题非空且确实出自全文")
    # 相邻两条之间只允许隔着换行和章标题行——有别的内容就说明切漏了
    gaps = [doc.text[a.end_char_idx : b.start_char_idx] for a, b in zip(nodes, nodes[1:])]
    gap_pattern = re.compile(r"\s*(第[一二三四五六七八九十百零]+章　[^\n]*)?\s*")
    lost = [gap for gap in gaps if not gap_pattern.fullmatch(gap)]
    print(f"漏字检查：相邻两条之间的空隙只有换行和章标题行：{not lost}（{len(gaps)} 处）")
    linked = sum(NodeRelationship.NEXT in node.relationships for node in nodes[:-1])
    print(f"PREVIOUS/NEXT 链：{linked}/{len(nodes) - 1} 对相邻 Node 串上了（页不再断链，对比第 2 层）")
    print(f"一个 Node 的完整 metadata：{pick(nodes, '第二十一条').metadata}")


def show_long_articles(nodes: list[TextNode]) -> None:
    """5. 条文长度：下一层 embedding 有 token 上限，超长的要再切。"""
    print("\n----- 5. 条文长度分布 -----")
    lengths = sorted(len(node.text) for node in nodes)
    print(f"最短 {lengths[0]} / 中位 {lengths[len(lengths) // 2]} / 最长 {lengths[-1]} 字符")
    for node in sorted(nodes, key=lambda n: len(n.text), reverse=True)[:3]:
        print(f"  {node.metadata['article']}：{len(node.text)} 字符  {node.text[:28]!r}")
    print("  一个汉字通常 1~2 个 token，常见 embedding 模型上限 512 token——这个长度下一层不用再切")


def show_metadata_modes(nodes: list[TextNode]) -> None:
    """6. 同一块文本，embedding 和 LLM 看到的不是同一份：metadata 的取舍在这里生效。"""
    print("\n----- 6. 同一块文本，两种读法 -----")
    node = pick(nodes, "第二十一条")
    print(f"EMBED（给向量模型）：{node.get_content(MetadataMode.EMBED)!r}")
    print(f"LLM  （给大模型）  ：{node.get_content(MetadataMode.LLM)!r}")


def show_compare(doc: Document) -> None:
    """7. 对照组：同一份清洗后的文本交给按 token 数切的 SentenceSplitter。

    SentenceSplitter 的做法：先按段落、句子切开，再把相邻句子合并到 chunk_size 个 token 为止。
    它眼里只有"句子"和"token 数"，没有"第X条"这个概念，所以条文边界对它不存在。
    """
    print("\n----- 7. 对照：SentenceSplitter 按 token 数切 -----")
    text = doc.text
    chunks = SentenceSplitter(chunk_size=COMPARE_CHUNK_SIZE, chunk_overlap=0).split_text(text)
    all_articles = {match.group().rstrip("　") for match in ARTICLE_HEAD.finditer(text)}
    at_start = {
        ARTICLE_HEAD.match(chunk).group().rstrip("　")
        for chunk in chunks
        if ARTICLE_HEAD.match(chunk)
    }
    broken = all_articles - at_start
    print(f"{len(chunks)} 块；{len(broken)}/{len(all_articles)} 条的条号没落在块开头（= 这条被劈开了）")

    # 找一处真正劈在条文中间的边界：某一条的字符区间里落进了下一块的开头
    offsets, cursor = [], 0
    for chunk in chunks:
        at = text.find(chunk, cursor)
        offsets.append(at)
        cursor = at + 1 if at >= 0 else cursor
    starts = [match.start() for match in ARTICLE_HEAD.finditer(text)]
    for start, end in zip(starts, starts[1:] + [len(text)]):
        article = ARTICLE_HEAD.match(text[start:]).group().rstrip("　")
        for i in range(1, len(chunks)):
            if start < offsets[i] < end:
                print(f"{article}被劈成两块：前一块结尾 {chunks[i - 1][-16:]!r}，后一块开头 {chunks[i][:16]!r}")
                return


def main() -> None:
    """清洗 -> 按条文切 -> 补出处，逐步打印每一步的变化。"""
    for path in sorted(PDF_DIR.glob("*.pdf")):
        docs = load_text_pdf(path)
        if not docs:
            print(f"\n===== {path.name}：没有文本层，跳过（见第 1 层笔记） =====")
            continue
        print(f"\n===== {path.name} =====")
        blocks = reflow(read_lines(docs))
        doc, page_marks = build_document(blocks, path)
        nodes = parse_articles(doc, page_marks)

        show_raw_problems(docs)
        show_cleaned(blocks, page_marks)
        show_nodes(doc, nodes)
        show_citation_check(nodes, doc, docs)
        show_long_articles(nodes)
        show_metadata_modes(nodes)
        show_compare(doc)


if __name__ == "__main__":
    main()
