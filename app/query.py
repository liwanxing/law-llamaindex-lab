"""第 6 层：Query Engine 查询 —— 检索 + 生成：把条文拼进 prompt，交给大模型回答。

    python -m app.query        # 需要先跑第 4 层入库

第 5 层的 Retriever 只负责"找"；Query Engine 把"找"和"答"串起来：

    问题 -> Retriever 找 top_k 条 -> 拼成 prompt（条文 + 问题） -> LLM -> 回答

这一层最该看清的是 prompt：模型看到的东西完全取决于你喂了什么，
喂了哪几条、怎么要求它引用出处、有没有要求它"找不到就说没有"，答案就完全不同。
"""

from __future__ import annotations

from llama_index.core import PromptTemplate, Settings
from llama_index.core.callbacks import CBEventType, CallbackManager, EventPayload
from llama_index.core.callbacks.base import BaseCallbackHandler
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.llms.openai_like import OpenAILike

from app.config import LLM_API_BASE, LLM_MODEL, api_key
from app.embed_index import build_embed_model, load_index, quiet_logs

QUESTION = "试用期最长多久"
OUT_OF_SCOPE = "探亲假有几天"

#: 自定义 prompt：默认模板是英文的，也不要求引用出处。法律问答这两样都得改。
LAW_QA_TEMPLATE = PromptTemplate(
    "以下是检索到的法律条文：\n"
    "{context_str}\n"
    "\n"
    "问题：{query_str}\n"
    "\n"
    "请只依据上面的条文用中文回答，并在每个结论后面用（第二十一条）这样的格式标注依据的条号；"
    "如果上面的条文里没有规定，就直接回答「条文中没有规定」，不要凭常识补充。"
)


def build_llm(callback_manager: CallbackManager | None = None) -> OpenAILike:
    """对话模型：智谱 GLM 的 OpenAI 兼容接口。

    用 OpenAILike 而不是 OpenAI：OpenAI 类靠模型名判断"是不是对话模型"，
    第三方模型名不在它的名单里，会走错到 /completions 接口；OpenAILike 让你自己声明。
    """
    return OpenAILike(
        model=LLM_MODEL,
        api_base=LLM_API_BASE,
        api_key=api_key("LLM_API_KEY"),
        is_chat_model=True,
        is_function_calling_model=False,
        context_window=128000,
        temperature=0.1,
        callback_manager=callback_manager,
    )


def build_engine(index, llm, top_k: int = 3, **kwargs) -> RetrieverQueryEngine:
    """检索器 + 合成器 = 查询引擎。"""
    return RetrieverQueryEngine.from_args(retriever=index.as_retriever(similarity_top_k=top_k), llm=llm, **kwargs)


def show_answer(index, llm) -> None:
    """1. 一次完整的问答：检索到的条文 + 模型的回答。"""
    print("\n----- 1. 一次完整的问答 -----")
    response = build_engine(index, llm).query(QUESTION)
    print(f"问：{QUESTION}")
    print(f"答：{response}")
    print("依据的条文：")
    for item in response.source_nodes:
        print(f"  {item.node.metadata['article']}（相似度 {item.score:.3f}，第 {item.node.metadata['page']} 页）")


class PromptSpy(BaseCallbackHandler):
    """只干一件事：把每次 LLM 调用真正发出去的 messages 记下来。

    LlamaIndex 的回调接口就四个方法（事件开始/结束、trace 开始/结束），这里只用第一个。
    LLM 事件开始时的 payload 里，就是发给模型的完整 prompt。
    """

    def __init__(self) -> None:
        # 基类要求声明"忽略哪些事件"，这里一个都不忽略
        super().__init__(event_starts_to_ignore=[], event_ends_to_ignore=[])
        self.prompts: list[str] = []

    def on_event_start(self, event_type, payload=None, event_id=None, parent_id=None, **kwargs) -> str:
        if event_type == CBEventType.LLM:
            messages = (payload or {}).get(EventPayload.MESSAGES) or []
            self.prompts.append("\n".join(message.content for message in messages))
        return event_id or ""

    def on_event_end(self, event_type, payload=None, event_id=None, **kwargs) -> None:
        pass

    def start_trace(self, trace_id=None) -> None:
        pass

    def end_trace(self, trace_id=None, trace_map=None) -> None:
        pass


def show_prompt(index) -> None:
    """2. 模型到底看到了什么：挂个全局回调，把真正发出去的 prompt 抓下来。"""
    print("\n----- 2. 真正发给模型的 prompt -----")
    spy = PromptSpy()
    # 回调要挂在全局 Settings 上，而且要在建 LLM 之前挂：
    # LLM 构造时会把当时的 Settings.callback_manager 拿走，挂在构造参数上实测抓不到事件。
    Settings.callback_manager = CallbackManager([spy])
    build_engine(index, build_llm()).query(QUESTION)
    Settings.callback_manager = CallbackManager([])  # 用完摘掉，别影响后面几段
    for prompt in spy.prompts:
        print(prompt)
        print("-" * 40)
    print("检索到的条文被塞进 {context_str}，问题塞进 {query_str}——prompt 是模板 + 这两块拼出来的。")


def show_custom_template(index, llm) -> None:
    """3. 换 prompt：要求引用条号、要求找不到就说没有。"""
    print("\n----- 3. 换成自己的 prompt 模板 -----")
    response = build_engine(index, llm, text_qa_template=LAW_QA_TEMPLATE).query(QUESTION)
    print(f"答：{response}")


def show_out_of_scope(index, llm) -> None:
    """4. 库里没有的问题：靠 prompt 约束让模型拒答，而不是硬编。"""
    print("\n----- 4. 条文里没有规定时 -----")
    response = build_engine(index, llm, text_qa_template=LAW_QA_TEMPLATE).query(OUT_OF_SCOPE)
    print(f"问：{OUT_OF_SCOPE}")
    print(f"答：{response}")
    print("检索器照样塞了 3 条不相干的条文进来（见第 5 层），拒答只能靠 prompt 约束。")


def main() -> None:
    """从 Qdrant 读出向量库，接上对话模型，逐步演示：默认 prompt -> 抓 prompt -> 换 prompt。"""
    quiet_logs()
    index = load_index(build_embed_model())
    llm = build_llm()
    show_answer(index, llm)
    show_prompt(index)
    show_custom_template(index, llm)
    show_out_of_scope(index, llm)
    index.vector_store.client.close()


if __name__ == "__main__":
    main()
