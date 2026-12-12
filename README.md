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

# 2. 解析 PDF，打印解析报告
venv\Scripts\python.exe -m app.parse_pdf
```

## 文件结构

```
app/
  config.py      配置：项目里所有路径集中在这里
  parse_pdf.py   第 1 层：PDF -> Document，打印解析报告
data/pdf/        官方法律 PDF
```

## 路线（逐层演进，每层一个提交）

- [x] 第 1 层：PDF 文档解析 —— reader 把 PDF 读成 Document
- [ ] 第 2 层：Document 与 Node —— 切分前后的数据结构
- [ ] 第 3 层：文本切分与 Metadata —— 按条文切、每块带出处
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
