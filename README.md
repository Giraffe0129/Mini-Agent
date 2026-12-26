# Minimal Python Agent

一个从标准库数据契约起步的最小 Agent Runtime。实现包含显式事件循环、JSON Schema 工具校验、读写分段并发、按会话隔离的 JSON 持久化、Context 投影与离线演示。没有使用 LangChain、LangGraph、AutoGen 或其他 Agent 框架。

## 快速启动

使用 Python 3.11+ 和 Bash（Windows 推荐 Git Bash）。首次运行会在项目根目录创建 `.venv` 并安装依赖，需要联网。之后会复用环境，修改 `pyproject.toml` 后会重新安装依赖。

```bash
bash init.sh                         # 默认运行双窗口演示，无需密钥
bash init.sh --test                  # 离线测试，忽略 .env 和 LLM_API_KEY
bash init.sh --mock --session win1   # 本地规则模拟
bash init.sh --real --session win2   # 配置密钥后使用真实模型
```

两个终端请指定不同的 `--session`，省略时都会使用 `main`。再次传入原 ID 可恢复会话。ID 支持英文字母、数字、下划线和短横线。演示使用独立数据目录，交互模式的会话另行保存。

### PowerShell 手动运行

在项目根目录执行：

```powershell
py -3.12 -m pip install -e .
py -3.12 -c "import os, pytest; os.environ.pop('LLM_API_KEY', None); os.environ['PYTHON_DOTENV_DISABLED']='1'; raise SystemExit(pytest.main(['-v']))"
py -3.12 -m mini_agent.cli --demo
```

前两条准备环境并运行离线验收。第三条不需要 API Key，会演示两个隔离窗口、工具调用、追问与 Trace。交互模式默认数据写入 `data/sessions/`、`data/traces/` 和 `data/todos/`。每次 Demo 使用独立的 `data/demo_runs/<run-id>/` 目录，避免旧数据影响演示编号。

### 真实 API 模式

复制 `.env.example` 为 `.env`，填入服务端签发的配置：

```dotenv
LLM_API_KEY=your-key
LLM_BASE_URL=
LLM_MODEL=gpt-4o-mini
```

留空 `LLM_BASE_URL` 使用 SDK 默认端点。运行 `py -3.12 -m mini_agent.cli` 启动真实交互模式。兼容 OpenAI Chat Completions 协议的服务可通过 `LLM_BASE_URL` 和 `LLM_MODEL` 切换。

## 架构

```mermaid
flowchart LR
    U[CLI / caller] --> A[MiniAgent facade]
    A --> S[SessionManager]
    S -->|session lock| L[AgentLoop]
    L -->|messages + tool schemas| M[LLMClient]
    M -->|parsed response| P[OutputParser]
    P -->|tool calls| R[ToolRegistry]
    R -->|arguments + ToolContext| T[Built-in tools]
    T -->|todo JSON / docs| D[(Disk)]
    S -->|atomic JSON| D
    A --> C[ContextManager]
    C -->|projection only| L
    L -->|AgentEvent| X[TraceListener]
    X --> D
```

事件流保持在 Runtime 外侧，UI、Trace 和后续消费者可以订阅同一组事件。工具只拿到 `ToolContext` 和经过 Schema 校验的参数。会话 ID 从 Runtime 注入，不暴露给模型 Schema。读工具可并行，写工具作为顺序屏障。

| 借鉴的分层概念 | 本项目对应物 |
|---|---|
| CPU / 控制器 | LLM 决定下一步，Loop 管理控制流 |
| RAM | 当前投影进入 Context Window 的消息 |
| Prefix Cache | 固定放在消息 index 0 的 system 前缀 |
| Disk | Session JSON、按会话 Todo JSON、本地 Docs |
| Process | 独立 Session 与单会话异步锁 |
| Syscall | 校验后的 Tool Call |
| strace | 非侵入式 TraceListener |

这张表是帮助理解边界的类比。源码命名保持朴素，直接使用 `AgentLoop`、`SessionManager`、`ToolContext`、`ContextManager` 等名字。

## Context 筛选与 Memory

### 取舍规则

| 内容 | 投影策略 | 原因 |
|---|---|---|
| 当前用户输入 | 完整保留 | 当前轮意图不能丢 |
| 当前轮 Thought | 保留 | 当前工具链需要连续推理 |
| 历史 Thought | 剥离 | 避免重复占用预算 |
| 工具调用与结果 | 始终配对 | 维持协议上下文有效 |
| 超长单次工具输出 | 70% 头部 + 原长度提示 + 30% 尾部 | 同时留下开头结论和末尾信息 |
| 脱敏水位内的旧长结果 | 用占位文本替换，保留 `tool_call_id` | 减少旧载荷暴露和 KV 占用 |
| `PARTIAL_FAILED` 收尾 | 只在模型投影里添加防重复提醒 | 用户可见答案保持干净 |

### 双水位压缩

默认预算为 4000，达到 75% 高水位才开始压缩，目标是推进到 40% 低水位。低于高水位的滑行期间不修改摘要和游标，避免每轮小幅改变消息前缀。压缩以完整 Turn 为单位，不会拆开工具调用与结果配对。每次先滑出较旧完整回合并合并为结构化摘要。若摘要模型不可用或报错，使用确定性规则摘要。若保留窗口本身已超预算，则缩窄窗口并继续推进，避免空集合反复循环。

`masked_until_turn` 和 `compacted_until_turn` 是独立游标。已压缩回合不再进入原始历史投影。对仍被投影但已达到脱敏水位的旧回合，只替换长工具结果正文，调用 ID 仍原样保留。

### Memory 何时召回、放在哪里

摘要是隐式加载的背景记忆，每次投影都按 `user` / `assistant` 轻量消息对放在历史前。业务状态是显式按需召回，模型通过 `todo`、`search`、`read_docs` 等工具访问外存。需要实时性的状态以工具返回为准，不依赖旧摘要。

投影顺序固定为：

1. index 0 的静态 system prompt。
2. 可选历史摘要的 user / assistant 对，不增加第二条 system。
3. 未压缩的历史 Turn。
4. 当前 Turn，包括完整输入、当前步骤和完整工具结果。

事实权威层级为 **实时工具状态 > 最近原始对话 > 历史压缩摘要**。`Utf8TokenEstimator` 对每条完整序列化消息按 UTF-8 字节数估算，因此消息的 `role`、文本和工具调用结构都纳入计算。

## 数据安全与并发边界

- Session 文件名只接受 ASCII 字母、数字、下划线和短横线，写入通过同目录临时文件与 `os.replace` 完成。
- Todo 文件按注入的会话 ID 分开保存，计数器单调递增，删除不复用编号。
- 文档读取在解析真实路径后验证仍位于 `docs_dir` 内。
- 同一 `MiniAgent` 实例内，同会话调用持有独立 `asyncio.Lock`。不同会话使用不同锁，可并发运行。
- 工具 Schema 校验失败、超时、异常和未知工具均转换成结构化 `ToolResult`，保留调用 ID 便于模型自愈。

## 设计取舍与生产演进

这是用于验证 Agent Runtime 关键边界的单机最小实现。它刻意没有多进程协调、数据库迁移、远程文档检索、用户身份系统、工具权限审批或真实天气 API。Demo Mock 采用确定性规则来保证现场演示无需密钥，不能作为模型质量评估。

| 当前选择 | 适用边界 | 后续演进 |
|---|---|---|
| 进程内会话锁 + 原子 JSON | 单机、单进程、小规模体验 | 多进程时改用 SQLite 事务或 Redis 锁 |
| Session 级 Todo | 独立窗口和单用户演示 | 引入 User ID 与 Workspace 过滤，显式定义共享范围 |
| 规则回退摘要 | 保障离线和网络故障时可用 | 评估摘要质量、审计保真与可回滚策略 |
| 本地关键词搜索 | 少量 Markdown 文档 | 文档规模增大后再考虑索引或向量 RAG |
| 单 Agent 工具循环 | 可预测的轻量任务 | 研究型并行任务再引入隔离的 Subagent 上下文 |
| Trace JSONL | 本机调试和复现 | 生产接入结构化日志、脱敏、保留期和观测后端 |

## 交互命令

真实模式和 `--mock` 模式支持：

- `/switch <session_id>` 切换窗口。
- `/sessions` 列出已落盘会话。
- `/trace` 查看当前窗口最近事件。
- `/exit` 退出。

`--mock` 使用本地确定性 DemoMockLLMClient，零 Key。真实客户端的 429、网络连接错误、超时及 5xx 会按指数退避策略重试。认证错误和请求错误立即返回。
