"""
LangGraph 基础教程：单个 ReAct Agent + 工具调用
展示 State, Node, Edge, Tool Calling 核心概念
"""
import os
from typing import Annotated, Literal
from dotenv import load_dotenv
load_dotenv()

from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, ToolMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from typing_extensions import TypedDict

# ============================================================
# 1. 初始化 LLM (.env 中配置 OPENAI_API_KEY + OPENAI_BASE_URL)
# ============================================================
llm = ChatOpenAI(
    model="qwen-plus",
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL"),
    temperature=0,
)

# ============================================================
# 2. 定义工具
# ============================================================
@tool
def calculator(expression: str) -> str:
    """计算数学表达式，例如 '2 + 3 * 4'"""
    try:
        return f"结果: {eval(expression)}"
    except Exception as e:
        return f"计算出错: {e}"

@tool
def search(query: str) -> str:
    """搜索信息（模拟），输入搜索关键词"""
    knowledge = {
        "langgraph": "LangGraph 是 LangChain 推出的图编排框架，用于构建有状态的、多角色的 AI Agent。",
        "agent": "AI Agent 是能够自主感知环境、推理规划、调用工具、执行任务的智能体系统。",
        "prompt injection": "提示注入是一种攻击手段，攻击者在不可信数据中嵌入恶意指令来劫持 LLM 的行为。",
        "deepseek": "DeepSeek 是中国开发的开源大语言模型，支持工具调用，API 与 OpenAI 兼容。",
    }
    for k, v in knowledge.items():
        if k in query.lower():
            return v
    return f"关于 '{query}' 未找到相关信息。"

# 绑定工具到 LLM
tools = [calculator, search]
llm_with_tools = llm.bind_tools(tools)

# ============================================================
# 3. 定义状态 (State)
# ============================================================
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]  # 消息历史，自动追加

# ============================================================
# 4. 定义节点 (Nodes)
# ============================================================
SYSTEM_PROMPT = """你是一个有用的 AI 助手。你可以使用计算器和搜索工具来帮助用户。
使用中文回答。"""

def agent_node(state: AgentState) -> dict:
    """Agent 推理节点：LLM 决定下一步是调用工具还是直接回答"""
    messages = state["messages"]
    if not any(isinstance(m, SystemMessage) for m in messages):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + list(messages)
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}

def tool_node(state: AgentState) -> dict:
    """工具执行节点：执行 LLM 请求的工具调用"""
    messages = state["messages"]
    last_message = messages[-1]
    tool_messages = []
    for tool_call in last_message.tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]
        print(f"  [Tool] 调用 {tool_name}({tool_args})")
        for t in tools:
            if t.name == tool_name:
                result = t.invoke(tool_args)
                break
        tool_messages.append(ToolMessage(content=str(result), tool_call_id=tool_call["id"]))
    return {"messages": tool_messages}

# ============================================================
# 5. 路由逻辑：判断是否需要调用工具
# ============================================================
def should_continue(state: AgentState) -> Literal["tool_node", END]:
    """如果 LLM 请求了工具调用，就去 tool_node；否则结束"""
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tool_node"
    return END

# ============================================================
# 6. 构建图 (Graph)
# ============================================================
workflow = StateGraph(AgentState)

workflow.add_node("agent", agent_node)
workflow.add_node("tool_node", tool_node)

workflow.set_entry_point("agent")
workflow.add_conditional_edges("agent", should_continue, {"tool_node": "tool_node", END: END})
workflow.add_edge("tool_node", "agent")  # 工具执行后回到 agent 继续推理

agent_graph = workflow.compile()

# ============================================================
# 7. 运行
# ============================================================
import sys
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

if __name__ == "__main__":
    print("=" * 60)
    print("LangGraph 基础 Agent Demo (ReAct 模式)")
    print(f"模型: qwen-plus  |  base_url: {os.getenv('OPENAI_BASE_URL')}")
    print("=" * 60)

    queries = [
        "计算 (123 + 456) * 7 的结果",
        "什么是 LangGraph？",
        "prompt injection 是什么攻击？请解释一下",
    ]

    for q in queries:
        print(f"\n>>> 用户: {q}")
        result = agent_graph.invoke({"messages": [HumanMessage(content=q)]})
        final_msg = result["messages"][-1]
        print(f"<<< Agent: {final_msg.content}")
