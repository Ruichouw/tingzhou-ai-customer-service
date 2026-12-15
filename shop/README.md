# 听舟 · 电商客服与售后协同原型

在解压后的 shop 目录使用 Python 3.11 和带 FTS5 的 SQLite。本次验证环境为 Linux x86_64。建议使用虚拟环境，Windows 可使用 WSL2。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python app.py
```

浏览器打开 [本地工作台](http://127.0.0.1:8765/)。停止用 Ctrl+C。新演示会切换浏览器本地保存的会话编号，旧工单仍在本地数据库。仅供单机模拟，不要公开部署或输入真实客户资料。

## 90 秒演示

1. 点击“运费谁承担”，展示 P01。点击“申请换货”，回复“黑色的那款”。
2. 点击“取消”，再输入“确认换货”。观察右侧没有工单。
3. 再申请换货，选择黑色，改选白色并确认。重复输入“确认换货”，刷新后仍只有 W102 一张工单。点击模拟复核通过。
4. 点击蓝色和绿色订单，分别验证在途和超期。输入 W105 验证其他用户订单不会展示。

## 复用清单

- [Sierra τ-bench 固定版本](https://github.com/sierra-research/tau-bench/tree/59a200c6d575d595120f1cb70fea53cef0632f6b) 的 Tool、GetOrderDetails 和 ExchangeDeliveredOrderItems 原样引入。MIT 声明见 [LICENSE-tau-bench](<LICENSE-tau-bench>)。仅使用三个工具相关模块，模拟订单由本项目构造。
- [app.py](<app.py>) 使用 FastAPI 与 Pydantic 校验接口。运行后可访问 [交互式接口文档](http://127.0.0.1:8765/docs)。LangGraph 路由到政策检索、查单、会话操作和确认。SQLite 保存选单、确认状态与工单。LangChain 封装查询和换货工具，模型只可提议使用只读工具。写操作经固定确认流程执行。
- [retrieval.py](<retrieval.py>) 使用 Milvus Lite 和 SQLite FTS5，按加权倒数排名融合两路结果。离线向量为中文双字哈希特征，只反映词面重合。四条政策用于功能测试。

## 可选配置

在启动前设置环境变量。默认无密钥运行。保持单进程运行本地 Lite。

| 环境变量 | 用途 |
| --- | --- |
| SHOP_MILVUS_URI、SHOP_MILVUS_TOKEN | 使用独立 Milvus 时提供服务 URI（例如 `http://localhost:19530`）及所需令牌。启动会写入带内容摘要的演示集合。 |
| SHOP_API_KEY、SHOP_MODEL、SHOP_URL | 配置支持工具调用的聊天模型。URL 默认 `https://api.deepseek.com/chat/completions`。模型名请按服务商填写。 |
| SHOP_EMBED_KEY、SHOP_EMBED_MODEL、SHOP_EMBED_URL | 启用语义向量时同时填写，URL 为兼容 OpenAI 的 API 根地址，通常以 `/v1` 结尾。启动时编码条款，查询时编码提问。 |

启用远程服务会发送对应的模拟问题和政策。请勿填写真实客户信息。独立 Milvus、真实聊天和远程向量模型尚未实测。当前页面同时模拟用户和复核人员，没有独立账号权限体系。

## 阅读与验证

先读 [测试](<test_shop.py>) 中的 test_http、test_agent 和 test_milvus，再读 build_graph、handle 和 [上游换货工具](<tau_bench/envs/retail/tools/exchange_delivered_order_items.py>)。上游只改内存订单，应用将换货结果写入 SQLite。每个会话的订单唯一约束用于防止重复建单。模型选择和超时用模拟响应测试，Milvus Lite 真实建集合、写入和检索。
