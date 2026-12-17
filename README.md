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

# 2. 配模型 key（从环境变量读，不写进代码；两家都是免费模型）
$env:SILICONFLOW_API_KEY = "..."   # 硅基流动：向量 bge-m3 + 重排 bge-reranker-v2-m3
$env:LLM_API_KEY = "..."           # 智谱 GLM：对话 glm-4-flash

# 3. 逐层跑（第 4 层之后要先入库，第 5~7 层直接读库）
venv\Scripts\python.exe -m app.parse_pdf        # 第 1 层：解析 PDF
venv\Scripts\python.exe -m app.document_node    # 第 2 层：Document 与 Node
venv\Scripts\python.exe -m app.chunk_articles   # 第 3 层：按条文切 + 出处
venv\Scripts\python.exe -m app.embed_index      # 第 4 层：向量 + Qdrant 入库
venv\Scripts\python.exe -m app.retrieve         # 第 5 层：检索
venv\Scripts\python.exe -m app.query            # 第 6 层：问答
venv\Scripts\python.exe -m app.hybrid_rerank    # 第 7 层：混合检索 + 重排
```

## 文件结构

```
app/
  config.py           配置：路径、向量库、模型名（key 从环境变量读）
  parse_pdf.py        第 1 层：PDF -> Document，打印解析报告
  document_node.py    第 2 层：Document -> Node，看清切分前后的数据结构
  chunk_articles.py   第 3 层：清洗 -> 按条文切 -> 补出处 metadata
  embed_index.py      第 4 层：Node -> 向量 -> Qdrant；也提供"从库加载"
  retrieve.py         第 5 层：Retriever 检索（只找不答）
  query.py            第 6 层：Query Engine 问答（检索 + 生成）
  hybrid_rerank.py    第 7 层：向量 + BM25 融合，重排后生成
data/pdf/             官方法律 PDF
data/qdrant/          Qdrant 本地存储（每次跑第 4 层重建，不进版本库）
```

## 路线（逐层演进，每层一个提交）

- [x] 第 1 层：PDF 文档解析 —— reader 把 PDF 读成 Document
- [x] 第 2 层：Document 与 Node —— 切分前后的数据结构
- [x] 第 3 层：文本切分与 Metadata —— 按条文切、每块带出处
- [x] 第 4 层：Embedding 与 Qdrant 入库
- [x] 第 5 层：Retriever 检索
- [x] 第 6 层：Query Engine 查询
- [x] 第 7 层：混合检索与 Rerank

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

### 第 4 层：Embedding 与 Qdrant 入库

**LlamaIndex 替我做了什么**：`VectorStoreIndex(nodes, storage_context=..., embed_model=...)` 一行把"算向量 + 写库"串起来，
`VectorStoreIndex.from_vector_store(...)` 又能只读库、不重算向量。向量库用 Qdrant 的**本地文件模式**（`QdrantClient(path=...)`），不用起服务。
向量模型是硅基流动 `BAAI/bge-m3`（免费，1024 维），走 OpenAI 兼容接口。

**这层踩到的三个真坑**：

1. `OpenAIEmbedding` 的 `model` 参数只认 OpenAI 官方模型名（是个枚举），第三方模型名要传 `model_name`，否则直接 ValueError。
2. 本地 Qdrant 的 `delete_collection` 不落盘：删完新进程里旧数据又回来（实测 107 → 214 → 321）。改成每次删掉存储目录重建。
3. `excluded_embed_metadata_keys` 到这一步才真正生效：被嵌入的是 `get_content(MetadataMode.EMBED)`，不是 `node.text`。

**库里存了什么**：107 个点，每个点 = 1024 维向量 + payload（`article` / `chapter` / `page` / `file_name`，外加 `_node_content`——整个 Node 的 JSON）。
所以第 5 层只读库也能拿回原文和出处，不必重新切分。

### 第 5 层：Retriever 检索

**LlamaIndex 替我做了什么**：`index.as_retriever(similarity_top_k=3).retrieve(问题)` 把问题也变成向量，去库里取最近的 k 个点，
返回 `NodeWithScore`（分数 + Node）。它只"找"，不"答"。

**实测**（问"试用期最长多久"）：第二十一条 0.719 一枝独秀，其余都在 0.5 上下；阈值 0.6 只留 1 条；
metadata 过滤（`MetadataFilters`）能把结果限定在某一章里。

**最重要的一个发现**：问库里没有的"公司年假有几天"，最高分也有 0.691，和正确答案的 0.719 只差 0.03。
相似度衡量的是"像不像"，不是"有没有答案"——所以拒答不能靠检索器，要么阈值（会误伤），要么靠 prompt（第 6 层）。

### 第 6 层：Query Engine 查询

**LlamaIndex 替我做了什么**：`RetrieverQueryEngine.from_args(retriever, llm, text_qa_template)` = 检索 + 合成。
默认 prompt 模板是英文的（"You are an expert Q&A system…"），把检索到的条文塞进 `{context_str}`、问题塞进 `{query_str}`。
对话模型是智谱 `glm-4-flash`（免费），用 `OpenAILike` 接——`OpenAI` 类靠模型名判断是不是对话模型，第三方模型名会走错到 `/completions`。

**换 prompt 的效果**（同一个问题"试用期最长多久"）：

| prompt | 回答 |
|---|---|
| 默认 | 六个月 |
| 自定义（要求引用条号 + 找不到就说没有） | 试用期最长不得超过六个月（第二十一条）。 |
| 自定义 + 问"探亲假有几天" | 条文中没有规定。 |

**抓 prompt 的办法**：写一个 `BaseCallbackHandler`，挂到 `Settings.callback_manager` 上（要在建 LLM 之前挂；挂在 LLM 构造参数上实测抓不到）。

### 第 7 层：混合检索与 Rerank

**LlamaIndex 替我做了什么**：`QueryFusionRetriever([向量, BM25], mode=RECIPROCAL_RANK)` 用 RRF 把两路召回融合成一路；
重排没有官方集成，自己实现了一个 `BaseNodePostprocessor` 调硅基流动 `bge-reranker-v2-m3`（免费）。

**实测**（同一个问题）：

| 阶段 | 结果 |
|---|---|
| 向量 | 第二十一条(0.720) 第四十一条(0.525) 第二十条(0.518) |
| BM25 | 第二十一条(6.537) 第四十八条(2.356) 第二十五条(2.178) |
| 融合 | 第二十一条(0.033) 第四十一条(0.016) 第四十八条(0.016) |
| 重排 | 第二十一条(0.9512) 第二十条(0.0530) |

融合分数是 RRF 折算出来的（0.0x），已经不是余弦相似度；重排模型把"问题 + 条文"拼在一起过交叉注意力，
分数的区分度远高于向量余弦（0.95 vs 0.05）。

**这层踩到的两个坑**：

1. BM25 默认分词正则 `\b\w\w+\b` 会把没有空格的一整句中文当成一个词，得传 `token_pattern` 按单字切，并 `skip_stemming=True`。
2. `QueryFusionRetriever` 构造时会去解析 `Settings.llm`，没有 OPENAI_API_KEY 直接报错——即使 `num_queries=1` 根本不调它，也得传一个 llm 进去。
