# law-llamaindex-lab —— 用 LlamaIndex 重做一遍法律知识库

和 [law-wiki-lab](https://github.com/liwanxing/law-wiki-lab) 同一份法律数据、同一套目标（RAG 法律咨询），
区别只在实现方式：那边是手写切块/向量化/检索，这边全部交给 LlamaIndex。
目的不是换个工具，而是**同一个问题两套实现逐层对照**，看清 LlamaIndex 每一层替你做了什么。

数据：`data/pdf/` 下两部法律的**官方 PDF**（国家法律法规数据库 flk.npc.gov.cn 下载）。
选 PDF 而不是 markdown，是因为真实 PDF 才有解析的坑可踩。

## 怎么跑

```powershell
# 1. 建虚拟环境并装依赖
python -m venv venv
venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. 第 1 层：解析 PDF，打印解析报告
venv\Scripts\python.exe -m app.parse_pdf

# 3. 第 2 层：Document 与 Node 的结构
venv\Scripts\python.exe -m app.document_node

# 4. 第 3 层：按条文切分，每块带出处
venv\Scripts\python.exe -m app.chunk_articles
```

## 文件结构

```
app/
  config.py           配置：项目里所有路径集中在这里
  parse_pdf.py        第 1 层：PDF -> Document，打印解析报告
  document_node.py    第 2 层：Document -> Node，看清切分前后的数据结构
  chunk_articles.py   第 3 层：清洗 -> 按条文切 -> 补出处 metadata
data/pdf/             官方法律 PDF
```

## 路线（逐层演进，每层一个提交）

- [x] 第 1 层：PDF 文档解析 —— reader 把 PDF 读成 Document
- [x] 第 2 层：Document 与 Node —— 切分前后的数据结构
- [x] 第 3 层：文本切分与 Metadata —— 按条文切、每块带出处
- [ ] 第 4 层：Embedding 与 Qdrant 入库
- [ ] 第 5 层：Retriever 检索
- [ ] 第 6 层：Query Engine 查询
- [ ] 第 7 层：混合检索与 Rerank

## 每层笔记

### 第 1 层：PDF 文档解析

**LlamaIndex 替我做了什么**：`PyMuPDFReader().load_data(path)` 一行，把 PDF 读成 `Document` 列表。
`Document` 只有两样东西：`text`（这页的文字）和 `metadata`（这页来自哪个文件、第几页）。
就这么简单——它不切分、不向量化、不建索引，纯粹是"把文件读成统一格式"。
手写版对应的是 `path.read_text(encoding="utf-8").splitlines()`，只是那边读的是 md、这边读的是 PDF。

**这层踩到的两个真坑**（实跑 `parse_pdf.py` 得到）：

1. **劳动合同法.pdf 提取出 0 个字符**。它 11 页全是扫描图片（每页一张 300dpi JPEG），没有文本层，
   任何基于文本层的 reader 都只能拿到空字符串。要救它得走 OCR，那是另一条路。
2. **劳动法.pdf 按视觉换行断裂**。PDF 记录的是"每个字画在纸上的哪个位置"，不是"哪句话在哪一行"，
   所以提取出来是按版面宽度断的：`第二十一条　劳动合同可以约定试用期。试\n用期最长不得超过六个月。`
   ——"试用期"三个字被劈成两行。这不是 bug，是 PDF 的本来面目，第 3 层切分时要处理。

**为什么一页一个 Document 是个问题**：一份法律是一个逻辑整体，按页切开等于把条文拦腰截断，
而且页与页之间没有任何关联。`Document` 只是"读进来了"，还不是"能检索的单位"——那是第 2、3 层的事。

### 第 2 层：Document 与 Node

**LlamaIndex 替我做了什么**：`SentenceSplitter(...).get_nodes_from_documents([doc])` 一行把 Document 切成 Node，
并且顺手挂上三样东西：字符区间 `start_char_idx / end_char_idx`、关系（SOURCE 指向 Document，相邻 Node 用
PREVIOUS/NEXT 串成链）、以及从 Document 继承来的 metadata。切分策略它不管，只要求实现 `split_text`。

**这层看清的两件事**：

1. **真正送给模型的不是 `node.text`**，而是 `get_content(MetadataMode.EMBED / LLM)`——metadata 和正文拼出来的文本。
   `excluded_embed_metadata_keys` 能让 `file_path` 只给 LLM 看、不给 embedding 看。
2. **`id_` 是随机 uuid，`hash` 才是内容算出来的**。同一个文件读两次，`id_` 变了、`hash` 没变。

**一页一个 Document 的代价**：每页最后一个 Node 的 NEXT 是空的，链每到页尾断一次——第 3 层把整份法律合成一个 Document 解决。

### 第 3 层：文本切分与 Metadata

**LlamaIndex 替我做了什么**：切分策略它不管（继承 `TextSplitter` 只要求实现 `split_text`），但切完的脏活全包：
在 Document 里 find 出每一段算出字符区间、挂 SOURCE / PREVIOUS / NEXT、继承 metadata 和 excluded 名单。
所以"切"和"补出处"是两步：切分器只返回字符串，出处靠框架算好的 `start_char_idx` 回查。

**三步走**（实跑 `chunk_articles.py`）：

1. **清洗**。丢掉 55 行排版垃圾（页码被拆成"—""９""１"四行、页脚"全国人民代表大会常务委员会公报２０１９·１"）；
   把按版面宽度断开的行接回自然段（591 行 → 184 段，其中 4 段跨页）；整份法律合成一个 Document，
   用 `page_marks` 记下每一页从全文第几个字符开始。
2. **切分**。`ArticleSplitter(TextSplitter)` 按 `^第X条　` 切，一条一个 Node：劳动法 107 条 → 107 个 Node，
   最短 23 / 中位 67 / 最长 194 字符，下一层 embedding 不用再切。
3. **出处**。每个 Node 的 metadata = `file_name` + `article` + `chapter` + `page`。
   `file_path` 两条名单都排除（只留着溯源），`page` 只给 LLM 看、不给 embedding 看（"第 3 页"对语义是噪声）。

**这层踩到的三个真坑**：

1. **条号正则必须带全角空格**。正文里有"第三十六条、第三十八条规定的"这种顶格的交叉引用，
   只认 `第X条` 会把它当成一条的标题。
2. **目录里有 13 个和正文一模一样的章标题**。只能靠位置区分：紧贴第一条之前的那个章标题才是正文起点。
3. **按 token 数切会劈条文**。同一份文本交给 `SentenceSplitter(chunk_size=200)`，107 条里 69 条的条号没落在块开头，
   第十条被劈成"……扩大就业机会。"和"国家鼓励企业……"两块。

**验证**：107/107 个 Node 的字符区间对得上；107/107 个页码回原文核对通过；相邻两条之间只隔着换行和章标题行（没丢字）；
106/106 对相邻 Node 串成链（页不再断链）。

**没做的**：正文之前的前言（修改决定、标题、修正记录、目录）540 字符不是条文，没切进来；劳动合同法.pdf 仍然没有文本层。
