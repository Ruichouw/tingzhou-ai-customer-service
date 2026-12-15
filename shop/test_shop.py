import os, tempfile, unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
import app


class Demo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        app.DB = app.Path(tmp.name) / "test.sqlite"
        env = patch.dict(
            os.environ,
            SHOP_API_KEY="",
            SHOP_EMBED_MODEL="",
            SHOP_MILVUS_URI=str(app.DB.with_suffix(".db")),
            SHOP_MILVUS_TOKEN="",
        )
        env.start()
        cls.addClassCleanup(env.stop)
        cls.client = cls.enterClassContext(TestClient(app.app))

    def setUp(self):
        self.sids = {}

    def say(self, msg, sid="demo"):
        response = self.client.post(
            "/chat", json={"sid": self.sids.get(sid), "msg": msg}
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.sids[sid] = data["sid"]
        return data

    def test_policy(self):
        for q, k in [
            ("谁承担运费", "P01"),
            ("换货条件", "P02"),
            ("需要什么凭证", "P03"),
            ("物流", "P04"),
        ]:
            self.assertEqual(self.say(q)["docs"][0][0], k)
        self.assertFalse(self.say("发票抬头")["docs"])

    def test_cancel(self):
        self.say("W101 换货")
        self.say("我不想换了")
        self.assertFalse(self.say("确认换货")["tickets"])

    def test_switch(self):
        self.say("W101 换货")
        self.say("白色")
        self.assertEqual(self.say("确认换货")["tickets"][0][1], "W102")

    def test_restrictions(self):
        for code in ["W103", "W104", "W105", "W106", "黑色和白色"]:
            self.assertFalse(self.say(code + " 换货")["confirm"])
            self.assertFalse(self.say("确认换货")["tickets"])

    def test_replay(self):
        self.say("黑色换货")
        self.say("确认换货")
        self.assertEqual(len(self.say("确认换货")["tickets"]), 1)
        self.assertFalse(self.say("", "other")["tickets"])
        self.assertFalse(self.say("W101换货")["confirm"])

    def test_model(self):
        with (
            patch.dict(os.environ, SHOP_API_KEY="mock"),
            patch.object(app, "llm") as api,
        ):
            api.return_value.invoke.return_value.content = "回答"
            self.assertEqual(self.say("运费")["reply"], "回答")
            api.return_value.invoke.side_effect = TimeoutError()
            self.assertIn("降级", self.say("运费")["trace"])

    def test_agent(self):
        with (
            patch.dict(os.environ, SHOP_API_KEY="mock"),
            patch.object(app, "llm") as api,
        ):
            agent = api.return_value.bind_tools.return_value
            agent.invoke.return_value.tool_calls = [
                {"name": "lookup_order", "args": {"order_id": "W101"}}
            ]
            self.assertIn("W101", self.say("查 W101")["reply"])
            tools = api.return_value.bind_tools.call_args.args[0]
            self.assertEqual({t.name for t in tools}, {"lookup_order", "policy_search"})
            agent.invoke.return_value.tool_calls = [
                {"name": "exchange", "args": {"order_id": "W101"}}
            ]
            self.assertFalse(self.say("随便聊聊")["tickets"])

    def test_milvus(self):
        index = app.app.state.index
        self.assertIn("P01", index.nearest("运费"))
        self.assertEqual(index.client.get_collection_stats(index.name)["row_count"], 4)

    def test_review(self):
        self.say("申请换货 W101")
        num = self.say("确认换货")["tickets"][0][0]
        review = f"模拟复核通过 #{num}"
        self.assertIn("没有", self.say(review, "other")["reply"])
        self.assertEqual(self.say(review)["tickets"][0][2], "复核通过")
        self.assertIn("没有", self.say(review)["reply"])

    def test_http(self):
        self.assertIn("耳机售后工作台", self.client.get("/").text)
        self.assertIn("/chat", self.client.get("/openapi.json").json()["paths"])
        self.assertEqual(
            self.client.post("/chat", json={"msg": "x" * 501}).status_code, 422
        )
        for msg in ["申请换货", "黑色", "确认换货", ""]:
            data = self.say(msg)
        self.assertEqual(data["tickets"][0][1:], ["W101", "待复核"])
