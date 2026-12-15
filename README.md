# 听舟 · 电商智能客服与售后工单平台

基于开源零售工具组合的 AI 应用开发学习与面试演示项目。

## 当前实现

FastAPI 提供接口和自动文档，LangChain 封装工具，LangGraph 编排政策检索、查单与确认流程。Milvus Lite 与 BM25 进行双路检索，SQLite 保存会话和工单。支持改选订单、取消、重复确认与模拟客服复核。

目标业务数据库已确定为 **PostgreSQL（PGSQL）**，实际代码迁移尚未完成。真实聊天模型、远程 Embedding 和独立 Milvus 服务仍待联调。当前数据均为模拟数据，模型测试使用模拟响应，无真实交易与客服账号权限。

## 运行与文档

- [启动、配置及源码阅读指南](<shop/README.md>)
- [业务需求、技术亮点与七天开发规划](<听舟电商智能客服与售后工单平台-需求与项目规划.md>)
- [校招 JD 调研和项目验收清单](<2027届AI应用开发校招调研与项目验收清单.md>)
- [两个求职项目的选题记录](<AI应用开发求职项目选题记录.md>)

```bash
cd shop
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python app.py
```

浏览器访问 http://127.0.0.1:8765 ，接口文档位于 http://127.0.0.1:8765/docs 。仅供本地单进程演示。

## 开源来源

复用了 [τ-bench 固定提交](https://github.com/sierra-research/tau-bench/tree/59a200c6d575d595120f1cb70fea53cef0632f6b) 的订单查询、换货工具和基类，保留 [MIT 许可](<shop/LICENSE-tau-bench>)。本仓库保留历史 Bottle 框架文件及其[原始许可](<shop/LICENSE-bottle>)，当前服务使用 FastAPI。

新增部分包括中文页面、模拟数据、会话与工单状态、政策检索融合、工具适配、LangGraph 工作流和回归测试。简历描述请依据实际完成与验证的功能，注明开源复用及个人贡献。
