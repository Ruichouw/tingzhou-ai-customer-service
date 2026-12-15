"""本地模拟售后工作台。每个演示会话是一份独立的零售沙盒。"""

import json
import os
import re
import secrets
import sqlite3
from pathlib import Path
from contextlib import asynccontextmanager, closing
from typing import TypedDict
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from langchain.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import START, END, StateGraph
from retrieval import PolicyIndex, grams
from tau_bench.envs.retail.tools.get_order_details import GetOrderDetails
from tau_bench.envs.retail.tools.exchange_delivered_order_items import (
    ExchangeDeliveredOrderItems,
)

ROOT = Path(__file__).resolve().parent
DB = ROOT / "demo.sqlite"

POLICIES = [
    (
        "P01",
        "运费 邮费 物流费 谁出 承担",
        "经核实的质量问题由商家承担往返运费，其他原因需人工核定。",
    ),
    (
        "P02",
        "换货 条件 耳机 没声音 故障 坏了 质量",
        "耳机签收后七天内出现故障，可申请同款换货，需经客服复核。",
    ),
    (
        "P03",
        "凭证 材料 视频 照片 证明",
        "请保留包装和故障视频，客服复核时会联系您补充凭证。",
    ),
    ("P04", "物流 在途 发货 没收到 签收", "运输中的订单暂不能换货，请签收后再申请。"),
]


def init():
    with sqlite3.connect(DB) as db:
        db.executescript("""CREATE TABLE IF NOT EXISTS sessions(sid TEXT PRIMARY KEY,selected TEXT, pending TEXT);
        CREATE TABLE IF NOT EXISTS tickets(id INTEGER PRIMARY KEY,sid TEXT,oid TEXT,detail TEXT,state TEXT DEFAULT '待复核',UNIQUE(sid,oid));
        CREATE VIRTUAL TABLE IF NOT EXISTS docs USING fts5(code,terms,body,keywords);""")
        db.execute("DELETE FROM docs")
        db.executemany(
            "INSERT INTO docs VALUES(?,?,?,?)",
            [(k, grams(b), b, grams(t)) for k, t, b in POLICIES],
        )


def llm():
    url = os.getenv("SHOP_URL", "https://api.deepseek.com/chat/completions")
    return ChatOpenAI(
        api_key=os.environ["SHOP_API_KEY"],
        model=os.getenv("SHOP_MODEL", "deepseek-chat"),
        base_url=url.rstrip("/").removesuffix("/chat/completions"),
        max_retries=0,
        timeout=12,
    )


def generate(text, docs):
    if not os.getenv("SHOP_API_KEY"):
        return "离线检索", "请参考以下模拟售后条款。"
    try:
        answer = (
            llm()
            .invoke(
                [
                    (
                        "system",
                        "只依据提供的模拟条款简短回答。依据不足请说明。不得宣称已办理。",
                    ),
                    (
                        "human",
                        json.dumps({"条款": docs, "问题": text}, ensure_ascii=False),
                    ),
                ]
            )
            .content
        )
        if isinstance(answer, str) and answer.strip():
            return "模型回答", answer
    except Exception:
        pass
    return "模型不可用，已降级", "请参考以下模拟售后条款。"


def retail():
    data = {
        "orders": {},
        "products": {},
        "users": {"demo": {"payment_methods": {"card": {"source": "credit_card"}}}},
    }
    for n, color, days in [
        (1, "黑色", 2),
        (2, "白色", 4),
        (3, "蓝色", None),
        (4, "绿色", 10),
        (5, "红色", 2),
    ]:
        oid, sku = f"W10{n}", str(n)
        item = dict(item_id=sku, product_id=sku, price=299)
        data["orders"][oid] = dict(
            order_id=oid,
            user_id="other" if n == 5 else "demo",
            color=color,
            days=days,
            status="pending" if days is None else "delivered",
            items=[item],
        )
        data["products"][sku] = {"variants": {sku: dict(available=True, price=299)}}
    return data


@tool
def lookup_order(order_id: str) -> dict:
    """读取当前顾客的订单状态，订单号格式如 W101。"""
    data = retail()
    if data["orders"].get(order_id, {}).get("user_id") != "demo":
        return {}
    return json.loads(GetOrderDetails.invoke(data, order_id))


@tool
def exchange(order_id: str) -> str:
    """仅由显式确认节点提交同款换货。"""
    data = retail()
    order = lookup_order.invoke({"order_id": order_id})
    if not order or order["days"] is None or order["days"] > 7:
        return "Error: unavailable"
    sku = order["items"][0]["item_id"]
    return ExchangeDeliveredOrderItems.invoke(data, order_id, [sku], [sku], "card")


class State(TypedDict, total=False):
    sid: str
    msg: str
    docs: list
    route: str
    output: dict


def result(db, sid, reply, trace="流程判断", docs=()):
    state = db.execute("SELECT pending FROM sessions WHERE sid=?", (sid,)).fetchone()
    tickets = db.execute(
        "SELECT id,oid,state FROM tickets WHERE sid=? ORDER BY id DESC", (sid,)
    ).fetchall()
    return dict(
        reply=reply,
        trace=trace,
        docs=docs,
        confirm=bool(state and state[0] == "confirm"),
        tickets=tickets,
    )


def handle(db, sid, msg, search):
    db.execute("INSERT OR IGNORE INTO sessions(sid) VALUES(?)", (sid,))
    selected, pending = db.execute(
        "SELECT selected,pending FROM sessions WHERE sid=?", (sid,)
    ).fetchone()
    data = retail()

    def save(oid, phase):
        db.execute(
            "UPDATE sessions SET selected=?,pending=? WHERE sid=?", (oid, phase, sid)
        )

    def respond(*args):
        return result(db, sid, *args)

    if not msg:
        return respond(
            "请选择订单或询问售后政策。"
            if not pending
            else (
                "请确认是否申请 " + selected + " 同款换货。"
                if selected
                else "请提供订单号或颜色。"
            )
        )
    if re.search("取消|不换|不想换|算了|不用了|先等等|不要换", msg):
        save(None, None)
        return respond("已清除待确认操作，已创建的工单保持不变。")
    review = re.fullmatch(r"模拟复核通过 #(\d{1,9})", msg)
    if review:
        changed = db.execute(
            "UPDATE tickets SET state='复核通过' WHERE sid=? AND id=? AND state='待复核'",
            (sid, int(review[1])),
        )
        return respond(
            "模拟客服已复核，等待线下寄回。"
            if changed.rowcount
            else "没有可复核的工单。",
            "模拟客服操作",
        )
    if msg == "确认换货":
        if pending != "confirm" or not selected:
            return respond("没有待确认的申请，请查看工单记录。")
        detail = exchange.invoke({"order_id": selected})
        if detail.startswith("Error:"):
            return respond("换货校验失败，请联系人工客服。")
        db.execute(
            "INSERT OR IGNORE INTO tickets(sid,oid,detail) VALUES(?,?,?)",
            (sid, selected, detail),
        )
        save(None, None)
        return respond(
            selected + " 换货申请已记录，等待客服复核。",
            "τ-bench · exchange_delivered_order_items → SQLite",
        )
    ids = set(re.findall(r"W\d+", msg.upper()))
    ids.update(k for k, v in data["orders"].items() if v["color"][0] in msg)
    wants = bool(re.search("换货|换一|想换|申请换", msg)) and not re.search(
        "政策|条件|多久|怎么换|几天", msg
    )
    if len(ids) > 1:
        save(None, "choose" if wants or pending else None)
        return respond("请一次选择一个订单。")
    docs = search(db, msg)
    if ids or wants:
        oid = next(iter(ids), selected)
        if not oid:
            save(None, "choose")
            return respond("需要办理哪一单？请回复颜色或订单号。", "待选订单", docs)
        save(None, None)
        order = lookup_order.invoke({"order_id": oid})
        if not order:
            return respond("未找到可访问的订单。")
        label = oid + " · " + order["color"] + "耳机"
        trace = "τ-bench · get_order_details"
        if db.execute(
            "SELECT 1 FROM tickets WHERE sid=? AND oid=?", (sid, oid)
        ).fetchone():
            return respond(label + " 已有工单，请查看处理状态。", trace)
        if order["days"] is None:
            return respond(
                label + " 运输中，暂不能申请。", trace, search(db, "运输 物流")
            )
        label += f"，已签收 {order['days']} 天。"
        if order["days"] > 7:
            return respond(
                label + " 超过自助换货期限，请联系人工客服。", trace, search(db, "换货")
            )
        ask = bool(wants or pending)
        save(oid, "confirm" if ask else None)
        return respond(
            label
            + (
                "申请同款换货？确认后生成待复核工单。"
                if ask
                else "如需办理，请回复“申请换货”。"
            ),
            trace,
            search(db, "换货 运费") if ask else docs,
        )
    return respond("请重新选择订单。")


def build_graph(index):
    @tool
    def policy_search(question: str) -> list:
        """查询耳机换货政策、凭证和运费条款。"""
        with closing(sqlite3.connect(DB)) as db:
            return index.search(db, question)

    def plan(state):
        text = state["msg"]
        try:
            agent = llm().bind_tools([policy_search, lookup_order])
            response = agent.invoke(
                [
                    (
                        "system",
                        "选择查询工具。仅在用户明确给出 W 开头的订单号且要求查单时查订单。其余问题检索政策。",
                    ),
                    ("human", text),
                ]
            )
            for call in response.tool_calls:
                if call["name"] == "lookup_order":
                    oid = call["args"].get("order_id")
                    if oid in re.findall(r"W\d+", text.upper()):
                        return {"route": "order"}
                if call["name"] == "policy_search":
                    return {"route": "retrieve"}
        except Exception:
            pass
        return {"route": "order" if re.search(r"W\d+", text.upper()) else "retrieve"}

    def route(state):
        text = state["msg"]
        if not text or re.search(
            r"取消|不换|不想换|算了|不用了|先等等|不要换|模拟复核通过", text
        ):
            return {"route": "session"}
        if text == "确认换货":
            return {"route": "confirm"}
        if (
            os.getenv("SHOP_API_KEY")
            and not re.search("换|[黑白蓝绿红]", text)
            and len(re.findall(r"W\d+", text.upper())) <= 1
        ):
            return {"route": "plan"}
        if re.search(r"W\d+|[黑白蓝绿红]", text.upper()) or (
            re.search("换货|换一|想换|申请换", text)
            and not re.search("政策|条件|多久|怎么换|几天", text)
        ):
            return {"route": "order"}
        return {"route": "retrieve"}

    def business(state):
        with closing(sqlite3.connect(DB)) as db, db:
            output = handle(db, state["sid"], state["msg"], index.search)
        return {"output": output}

    def retrieve(state):
        return {"docs": policy_search.invoke({"question": state["msg"]})}

    def answer(state):
        docs = state["docs"]
        mode, reply = (
            generate(state["msg"], docs)
            if docs
            else ("未命中", "暂时没有匹配的条款，请联系人工客服。")
        )
        with closing(sqlite3.connect(DB)) as db:
            return {
                "output": result(
                    db, state["sid"], reply, "Milvus + BM25 · " + mode, docs
                )
            }

    graph = StateGraph(State)
    graph.add_node("route_turn", route)
    graph.add_edge(START, "route_turn")
    graph.add_conditional_edges(
        "route_turn",
        lambda s: s["route"],
        {k: k for k in ("session", "confirm", "order", "retrieve", "plan")},
    )
    graph.add_node("plan", plan)
    graph.add_conditional_edges(
        "plan", lambda s: s["route"], {"order": "order", "retrieve": "retrieve"}
    )
    for node in ["session", "confirm", "order"]:
        graph.add_node(node, business)
        graph.add_edge(node, END)
    graph.add_node("retrieve", retrieve)
    graph.add_node("answer", answer)
    graph.add_edge("retrieve", "answer")
    graph.add_edge("answer", END)
    return graph.compile()


@asynccontextmanager
async def lifespan(app):
    init()
    index = PolicyIndex(
        os.getenv("SHOP_MILVUS_URI", str(DB.with_suffix(".db"))), POLICIES
    )
    try:
        app.state.flow = build_graph(index)
        app.state.index = index
        yield
    finally:
        index.client.close()


app = FastAPI(title="听舟售后", lifespan=lifespan)


class Turn(BaseModel):
    sid: str | None = Field(None, pattern="^[a-f0-9]{32}$")
    msg: str = Field(max_length=500)


class Reply(BaseModel):
    sid: str
    reply: str
    trace: str
    docs: list[tuple[str, str]]
    confirm: bool
    tickets: list[tuple[int, str, str]]


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(ROOT / "index.html")


@app.post("/chat")
def chat(body: Turn) -> Reply:
    sid = body.sid or secrets.token_hex(16)
    state = app.state.flow.invoke({"sid": sid, "msg": body.msg.strip()})
    return Reply(sid=sid, **state["output"])


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8765)
