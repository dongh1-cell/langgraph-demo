"""
LangGraph 进阶教程：多 Agent 协作 (软件开发团队模拟)
展示 Subgraph, Parallel Execution, 角色分工 核心概念

Agent 团队:
  - Product Manager: 分析需求，写 PRD
  - Architect: 系统设计，技术选型
  - Developer: 写代码
  - Tester: 审查代码，写测试
"""
import os
from typing import Annotated, TypedDict
from dotenv import load_dotenv
load_dotenv()

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages

# ============================================================
# LLM 工厂 (.env 中配置 OPENAI_API_KEY + OPENAI_BASE_URL)
# ============================================================
def create_llm(temperature=0.3) -> ChatOpenAI:
    return ChatOpenAI(
        model="qwen-plus",
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_BASE_URL"),
        temperature=temperature,
    )

# ============================================================
# 共享状态
# ============================================================
class TeamState(TypedDict):
    messages: Annotated[list, add_messages]
    requirement: str       # 用户原始需求
    prd: str               # 产品需求文档
    architecture: str      # 架构设计
    code: str              # 代码
    test_report: str       # 测试报告

# ============================================================
# Agent 1: Product Manager
# ============================================================
PM_PROMPT = """你是一位资深产品经理。收到用户需求后，撰写一份简洁的产品需求文档(PRD)。
内容包括: 功能概述、用户故事、验收标准。
用中文输出，控制在200字以内。"""

def pm_node(state: TeamState) -> dict:
    llm = create_llm(0.3)
    req = state["requirement"]
    resp = llm.invoke([
        SystemMessage(content=PM_PROMPT),
        HumanMessage(content=f"用户需求: {req}")
    ])
    print(f"\n[Product Manager] 已生成 PRD:\n{resp.content[:200]}...")
    return {"prd": resp.content, "messages": [resp]}

# ============================================================
# Agent 2: Architect
# ============================================================
ARCH_PROMPT = """你是一位系统架构师。根据PRD进行技术选型和架构设计。
说明: 技术栈、核心模块、数据流、API 设计思路。
用中文输出，控制在200字以内。"""

def architect_node(state: TeamState) -> dict:
    llm = create_llm(0.3)
    resp = llm.invoke([
        SystemMessage(content=ARCH_PROMPT),
        HumanMessage(content=f"PRD: {state['prd']}")
    ])
    print(f"\n[Architect] 已生成架构设计:\n{resp.content[:200]}...")
    return {"architecture": resp.content, "messages": [resp]}

# ============================================================
# Agent 3: Developer
# ============================================================
DEV_PROMPT = """你是一个Python开发者。根据架构设计编写代码。
要求: 代码完整可运行、有注释、有简单的错误处理。
只输出代码，不要解释。"""

def developer_node(state: TeamState) -> dict:
    llm = create_llm(0.1)  # 代码生成用低温度
    resp = llm.invoke([
        SystemMessage(content=DEV_PROMPT),
        HumanMessage(content=f"PRD: {state['prd']}\n\n架构设计: {state['architecture']}")
    ])
    print(f"\n[Developer] 已生成代码:\n{resp.content[:300]}...")
    return {"code": resp.content, "messages": [resp]}

# ============================================================
# Agent 4: Tester
# ============================================================
TESTER_PROMPT = """你是一个代码审查员兼测试工程师。审查代码并给出报告。
检查: 代码是否完整、有无明显 bug、是否满足 PRD 要求。
用中文输出报告，控制在200字以内。"""

def tester_node(state: TeamState) -> dict:
    llm = create_llm(0.3)
    resp = llm.invoke([
        SystemMessage(content=TESTER_PROMPT),
        HumanMessage(content=f"PRD: {state['prd']}\n\n代码:\n{state['code']}")
    ])
    print(f"\n[Tester] 已生成测试报告:\n{resp.content[:200]}...")
    return {"test_report": resp.content, "messages": [resp]}

# ============================================================
# 构建图
# ============================================================
workflow = StateGraph(TeamState)

workflow.add_node("pm", pm_node)
workflow.add_node("architect", architect_node)
workflow.add_node("developer", developer_node)
workflow.add_node("tester", tester_node)

workflow.set_entry_point("pm")
workflow.add_edge("pm", "architect")
workflow.add_edge("architect", "developer")
workflow.add_edge("developer", "tester")
workflow.add_edge("tester", END)

team_graph = workflow.compile()

# ============================================================
# 运行
# ============================================================
import sys
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

if __name__ == "__main__":
    print("=" * 60)
    print("LangGraph 多 Agent 协作 Demo (软件开发团队)")
    print(f"模型: qwen-plus  |  base_url: {os.getenv('OPENAI_BASE_URL')}")
    print("=" * 60)

    task = "开发一个简单的 TODO 命令行应用，能添加、查看、删除任务，数据保存在本地 JSON 文件"

    print(f"\n>>> 用户需求: {task}")
    result = team_graph.invoke({
        "messages": [],
        "requirement": task,
        "prd": "",
        "architecture": "",
        "code": "",
        "test_report": "",
    })

    print("\n" + "=" * 60)
    print("最终交付物:")
    print(f"  PRD 长度: {len(result['prd'])} 字")
    print(f"  架构设计长度: {len(result['architecture'])} 字")
    print(f"  代码长度: {len(result['code'])} 字 ({result['code'].count(chr(10))} 行)")
    print(f"  测试报告长度: {len(result['test_report'])} 字")
