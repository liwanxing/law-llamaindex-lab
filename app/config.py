"""全局配置：项目里所有"路径"和"模型"都集中在这里定义。

为什么要单独一个文件：路径一旦散落在各个模块里，以后挪目录就要全局搜代码逐个改；
集中在这里，调整目录结构只动这一个文件，其他模块一律从这里 import。

路径是怎么推出来的（拿本文件举例）：
    __file__        = <项目根>/app/config.py      # 本文件的完整路径（Python 自带变量）
    .parent         = <项目根>/app                # 往上一级：app 目录
    .parent.parent  = <项目根>                    # 再往上一级：项目根目录
"""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

#: 官方法律 PDF 目录。parse_pdf.py 读这里所有 .pdf 文件。
PDF_DIR = PROJECT_ROOT / "data" / "pdf"

#: Qdrant 本地存储目录。QdrantClient(path=...) 把向量库存成普通文件，不需要起服务。
QDRANT_DIR = PROJECT_ROOT / "data" / "qdrant"
COLLECTION = "law_articles"  #: 向量库里的集合名，相当于一张表

# ---- 模型：全部走 OpenAI 兼容接口（同一个 LlamaIndex 适配类，换厂商只改这三行）----

#: 向量模型：硅基流动 BAAI/bge-m3（免费，1024 维）。第 4 层用。
EMBED_API_BASE = "https://api.siliconflow.cn/v1"
EMBED_MODEL = "BAAI/bge-m3"

#: 重排模型：硅基流动 BAAI/bge-reranker-v2-m3（免费）。第 7 层用。
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"

#: 对话模型：智谱 GLM glm-4-flash（免费）。第 6、7 层用。
LLM_API_BASE = "https://open.bigmodel.cn/api/paas/v4"
LLM_MODEL = "glm-4-flash"


def api_key(env_name: str) -> str:
    """按环境变量名取 key；没配就立刻报错——总比跑到一半被 401 打断强。

    key 绝不写进代码：写进代码就等于写进 git 历史，撤不干净。
    """
    key = os.environ.get(env_name, "")
    if not key:
        raise RuntimeError(f"请先设置环境变量 {env_name}（见 README「怎么跑」）")
    return key
