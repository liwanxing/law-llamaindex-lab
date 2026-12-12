"""全局配置：项目里所有"路径"都集中在这里定义。

为什么要单独一个文件：路径一旦散落在各个模块里，以后挪目录就要全局搜代码逐个改；
集中在这里，调整目录结构只动这一个文件，其他模块一律从这里 import。

路径是怎么推出来的（拿本文件举例）：
    __file__        = <项目根>/app/config.py      # 本文件的完整路径（Python 自带变量）
    .parent         = <项目根>/app                # 往上一级：app 目录
    .parent.parent  = <项目根>                    # 再往上一级：项目根目录
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

#: 官方法律 PDF 目录。parse_pdf.py 读这里所有 .pdf 文件。
PDF_DIR = PROJECT_ROOT / "data" / "pdf"
