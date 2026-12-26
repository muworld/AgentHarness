# AgentHarness

从这里开始学习：[开发路径](开发路径/README.md) · [四阶段路线](开发路径/01-四阶段开发路线.md) · [第一阶段练习](开发路径/02-第一阶段学习路径.md)

一个用来练习构建单智能体运行时的项目。先让 Agent 能查阅本地资料、带出处回答问题，再接入论文和新闻检索，最后让它维护可追溯的 Wiki。

当前为设计稿。以个人练习为主，兼顾求职演示。第一条完整业务链是从论文与新闻检索到可核查的简报，再将选定内容写入 Wiki。

## 统一技术方案

采用一套运行时。[LangGraph](https://docs.langchain.com/oss/python/langgraph/overview) 负责执行图、状态传递与恢复。自己用 StateGraph 定义节点、条件边和停止规则，直接练习 Agent Loop。[Deep Agents](https://docs.langchain.com/oss/python/deepagents/overview) 已封装规划、文件上下文和子代理，作为设计参考，项目无需安装它。这样每条工具请求只经过一套权限检查，每次运行只有一套状态。

| 能力 | 默认选择 | 何时扩展 |
| --- | --- | --- |
| 开发 | Python 3.12、Conda、pip、pytest、Pydantic | 先做 CLI，离线测试无需密钥 |
| 模型 | ScriptedModel 做测试，LiteLLM Python SDK 接真实模型 | 先验证一个模型，再用第二个模型跑同一组工具调用测试 |
| 存储 | SQLite 保存文档和索引，单独的 SQLite 文件存图检查点 | 多用户并发写入时迁移 PostgreSQL |
| 检索 | 全文检索，中文先做分词或字符切分 | 用固定题集对比 Recall@5，有收益再启用向量检索，已用 PostgreSQL 时优先 pgvector，暂缓 Qdrant 和 Milvus |
| 工具 | 本地函数起步，外部工具通过 MCP 接入 | 有代码执行需求时再接 Docker，限制挂载、网络和资源，首版关闭终端 |
| 交互 | CLI，随后 FastAPI + SSE 推送进度，Next.js（React）展示结果 | 审批用普通 HTTP 请求，频繁双向交互时再考虑 WebSocket |
| 观测 | 从第一个任务开始记录脱敏 JSONL 事件和 pytest 回归结果 | 需要跨运行对比时接 Langfuse |
| 调度 | 本地定时触发 CLI，持久化任务 ID 和状态 | 出现独立工作进程和任务积压后再接 Celery + Redis |

第一阶段只安装开发工具、LangGraph 和模型依赖。数据库服务、容器和前端都不影响本地问答。

## 百炼模型选择与免费额度

直接运行 `harness` 打开主菜单。用 ↑ / ↓ 移动，回车打开当前项。按 Esc 可从模型选择返回主菜单，在主菜单按 Esc 退出。

在 `.env` 中配置 `DASHSCOPE_API_KEY` 和该 Key 所属北京业务空间的 `AGENT_BAILIAN_WORKSPACE_ID`。模型目录仅列出百炼标记为支持工具调用的文本模型，模型能否调用取决于当前 Key 的权限。已知模型 Code 时，可以直接用 `--model`，也可以把 `AGENT_MODEL` 设为 `bailian/<模型 Code>` 作为默认模型。[百炼模型列表 API](https://help.aliyun.com/zh/model-studio/list-models)

在项目目录运行 `harness models`，或在主菜单选择 `models`，会列出支持工具调用且仍有免费额度的百炼文本模型，按剩余额度降序排列。用 ↑ / ↓ 移动，回车确认并保存到 `.env` 的 `AGENT_MODEL`，供后续 `chat` 和 `run` 使用。按 Esc 返回。仅查看列表可以用 `harness models --list`，查看账号下各模型类型的免费额度可用 `harness quota`。临时切换仍可使用 `--model` 或 `harness chat --pick-model`。系统环境变量中的 `AGENT_MODEL` 优先于 `.env`。

~~~powershell
harness models
harness models --list
harness chat --pick-model
harness chat --model bailian/qwen-plus
~~~

模型列表的免费额度和 `quota` 命令都使用阿里云官方 `bl` CLI 的控制台登录会话。安装后用与当前 API Key 对应的百炼账号登录。`quota` 还会显示到期时间和用完即停状态。省略模型 Code 时列出仍有余额的模型，指定模型时也会查询额度用尽或过期的记录。[安装与鉴权](https://help.aliyun.com/zh/model-studio/cli/installation) · [免费额度命令](https://help.aliyun.com/zh/model-studio/cli/usage-quota) · [北京免费额度页面](https://bailian.console.aliyun.com/cn-beijing/costing-balance/free-quota)

~~~powershell
bl auth login --console
harness quota
harness quota bailian/qwen-plus
~~~

## 第一条可验收的任务

准备两篇虚构的本地笔记，一篇说“项目采用 SQLite，方便单机部署”，另一篇说“未来可能迁移到 PostgreSQL”。提问“项目现在用什么数据库，为什么？”

1. 模型调用 search_notes(query="数据库")。测试笔记的标题中均包含“数据库”。
2. 工具返回两个文档 ID、标题和摘要。模型调用 read_note 获取第一篇正文。
3. 模型回答“项目目前使用 SQLite，因为它方便单机部署 [S1]。”
4. 命令行根据实际读取记录，把 [S1] 展开为笔记标题和相对路径。日志能还原整个调用过程。

再把第一篇移走。此时应回答现有资料无法确认当前数据库。用这个反例检查模型有没有把计划当成事实。

## 模块边界

沿用仓库名 AgentHarness。下面是目标目录，按练习进度创建。★ 标出第一次离线运行需要的文件。

~~~text
AgentHarness/
├── api/                     FastAPI 路由、运行状态和事件流
├── cli/
│   └── main.py              ★ 组装依赖、提交问题、展示答案
├── frontend/                通过 API 访问运行时
├── core/
│   ├── agent.py             ★ Agent Controller，创建运行并返回结果
│   ├── types.py             ★ 消息、工具调用、来源、RunState 和 RunResult
│   ├── loop.py              ★ 定义 LangGraph 节点、条件边和预算规则
│   ├── planner.py           生成和更新可选的任务计划
│   ├── executor.py          ★ 校验权限和参数，执行工具并封装错误
│   ├── context.py           ★ 从运行状态组装本轮模型输入
│   ├── checkpoint.py        配置 LangGraph checkpointer 和线程标识
│   └── scheduler.py         排队、并发控制和定时触发
├── models/
│   ├── scripted.py          ★ 预设响应，离线测试
│   └── litellm_adapter.py  统一转换模型消息、工具调用与流式事件
├── apps/                    notes、research、wiki 各自组装提示、工具和校验规则
├── tools/
│   ├── registry.py          ★ 工具名称、描述、参数规范和实现的映射
│   ├── filesystem.py        ★ 只读笔记搜索和读取
│   ├── search.py            论文和新闻检索
│   ├── terminal.py          通过沙箱执行命令
│   └── browser.py           受限浏览器操作
├── memory/
│   ├── short_term.py        会话内历史和摘要
│   ├── long_term.py         跨会话记忆与持久来源记录
│   └── vector_store.py      可选的语义检索索引
├── skills/                  可复用的任务说明和配套资源
├── hooks/                   订阅运行事件，记录日志与用量
├── mcp/                     将外部工具适配到工具注册表
├── sandbox/                 隔离代码执行与文件访问
├── subagents/               子运行的创建、预算分配和结果汇总
├── prompts/                 笔记问答、研究简报、Wiki 编辑提示词
├── evaluation/              固定题集、评分规则和回归报告
├── tests/
│   ├── fixtures/            ★ 示例笔记与模型响应
│   ├── test_loop.py         ★ 循环、预算和错误处理
│   └── test_notes.py        ★ 来源和目录边界
├── config.yaml              非敏感默认值
├── .env.example             环境变量名和示例占位符
├── pyproject.toml           ★ 包配置、依赖和测试配置
└── docker-compose.yml       多服务联调时引入
~~~

目录按职责展示。落地时将 Python 运行时代码放入 src/agent_harness/，其中 mcp 通过 agent_harness.mcp 导入，避免与外部 SDK 同名。frontend、tests、evaluation 和项目配置留在根目录。

### 一次请求经过哪些模块

~~~mermaid
flowchart TD
    Web[frontend] --> API[api]
    API --> Agent[core.agent]
    CLI[cli] --> Agent
    Scheduler[core.scheduler] --> Agent
    Agent --> Loop[core.loop]
    Loop --> Context[core.context]
    Context --> Memory[memory]
    Loop --> Model[models]
    Loop --> Exec[core.executor]
    Exec --> Registry[tools.registry]
    Registry --> Tools[本地工具 / MCP 适配器]
    Tools --> Sandbox[sandbox]
    Loop -.计划更新.-> Planner[core.planner]
    Loop -.发出事件.-> Hooks[hooks]
    Loop -.保存状态.-> CP[core.checkpoint]
    CP -.恢复状态.-> Agent
~~~

- **谁决定下一步**：简单问答直接进入循环。多步研究可启用 planner，计划保存在 RunState 中。scheduler 只决定何时启动运行。子任务由 subagents 创建独立运行，继承父任务允许的权限并共享总预算。
- **谁能执行工具**：注册表描述可用工具，executor 在每次调用前执行权限检查。MCP 接入的工具走同一路径。Skills 提供操作说明，不能自行增加权限。只有需要隔离的操作才进入沙箱。
- **谁保存什么**：RunState 是当前运行的权威记录，context 从中选取本轮需要的消息。memory 管理可复用的信息。hooks 记录可观察事件，checkpoint 保存恢复所需的完整状态。
- **如何恢复**：由 [LangGraph 检查点](https://docs.langchain.com/oss/python/langgraph/persistence) 保存图状态，agent 使用相同 thread_id 恢复。每个独立任务分配一个线程，run_id 标记本次执行尝试。图状态保留消息、来源、计划、预算和待审批操作。Wiki 写入前保存操作 ID、原文件哈希和目标哈希。恢复时若已匹配目标则直接确认完成，若仍匹配原文件则按审批结果执行，其他情况重新请求审阅。

### 在同一框架上扩展应用

CLI 和 API 都调用同一个 Agent 入口。每个应用组合提示词、工具白名单和答案校验规则。第一版在 cli/main.py 组装，增加 API 时提取共享的组装函数。core 不导入具体厂商 SDK，也不根据业务名称分支。

| 应用 | 允许的操作 | 完成条件 |
| --- | --- | --- |
| 本地问答 | 搜索、读取笔记 | 引用已读笔记，或说明缺少依据 |
| 研究简报 | 检索论文与新闻、读取资料 | 按时间范围去重，区分摘要和全文 |
| Wiki 维护 | 读取资料、生成差异、确认后写入 | 可追溯到文档版本，拒绝后文件不变 |

## 先定义四个接口

| 接口 | 输入 | 输出与约束 |
| --- | --- | --- |
| Model.respond | 消息历史、工具描述 | Final(text) 或非空的 Calls(items)，每个调用有 id、name、args |
| Tool.execute | 已校验的参数、运行上下文 | ToolResult(call_id, content, sources, error)，失败也要关联原调用 |
| Trace.emit | 运行 ID、步骤序号、事件、脱敏数据 | 追加一条事件，默认不记录密钥和完整文档 |
| Harness.run | 用户问题、应用配置、预算 | RunResult(status, answer, sources, usage, run_id) |

工具描述包含名称、用途和参数 JSON Schema。第一版可用 dataclass 和 Protocol 定义类型。模型适配器负责保留厂商协议需要的调用信息。运行上下文保存来源表、剩余预算和工作目录，每次提问单独创建。

## 一次运行如何结束

~~~text
START → context → model → route
route → validate → END           收到答案
route → execute → context        需要工具
route → END                      超出预算或不可恢复错误

以下伪代码描述图的行为，loop.py 只构建这张图。

初始化系统消息和用户问题
最多请求模型 6 次
    检查总时限，携带剩余时间请求模型
    记录响应，将完整助手消息加入历史
    如果收到最终答案
        校验引用，返回 completed 或 invalid_answer
    如果整批调用会超过剩余工具次数，返回 budget_exceeded
    按顺序处理每个调用
        扣减次数，检查工具权限、参数和时限
        执行工具，登记来源，限制结果长度
        将对应 call_id 的成功或错误消息加入历史
返回 budget_exceeded
~~~

建议默认最多 10 次工具调用、总计 60 秒。模型和网络客户端都要设置超时。未知工具和参数错误可回传模型纠正，也计入预算。模型协议损坏或鉴权失败直接返回 failed。保留失败现场，避免无限重试。

搜索结果只作为候选。读取正文后由运行时分配来源编号，相同版本重复读取复用编号。回答中的编号必须存在于本次来源表。编号校验只能证明读取过资料，论断是否得到原文支持还需单独评测。

## 四阶段路线

| 阶段 | 实现范围 | 验收演示 |
| --- | --- | --- |
| 1 · 本地问答 | 图循环、只读工具、CLI、事件流、LiteLLM | 离线复现上面的笔记案例，覆盖批量调用、参数错误、预算耗尽和虚构引用。真实模型可流式展示进度，校验后发布答案 |
| 2 · 论文检索 | 接一个论文源，保存文档版本，检索后生成带引用的回答，加入上下文压缩和检查点 | 检索完成后中断进程，重启续跑，无需重复检索。对照压缩前后的引用与召回结果 |
| 3 · 新闻与 Wiki | 加入新闻源、去重、Skills、MCP 和人工审批，按需要练习子代理与沙箱 | 从同一主题的论文和新闻生成简报，预览 Wiki 差异。拒绝后文件不变，写入后中断再恢复也不重复追加 |
| 4 · 长时运行与展示 | 定时执行、失败恢复、FastAPI、SSE、Web 页面和自动评测报告 | 演示一次定时简报，某个来源超时仍能返回标注缺失的结果。报告任务成功率、引用正确率、耗时和用量 |

每阶段复用同一组回归用例。引用正确率由人工抽查每条论断是否得到所引原文支持，单独统计无效编号。代码助手和实验执行涉及额外执行权限，留作独立扩展。

### 研究检索与 Wiki 如何衔接

将外部资料统一存为 Document，包含稳定 ID、类型、标题、原始 URL、作者、发布时间、抓取时间、正文或摘要、内容哈希。论文优先按 DOI 或来源 ID 去重，新闻先按规范化 URL 去重。保留不同媒体对同一事件的报道。摘要和全文明确区分。

第二阶段引入 SQLite 保存文档版本，用全文检索做基线。运行内的 [S1] 只用于展示，写入 Wiki 时替换为持久的文档 ID、版本和原文链接。新资料与已有结论冲突时，草稿列出双方依据，交由用户判断。确认写入前检查页面哈希，避免覆盖审阅期间的修改。

### 从第一天保留的限制

- 笔记工具只接受指定资料目录内的文档 ID，解析真实路径后检查目录边界。第一阶段只读。
- 网页、论文和笔记内容均视为资料，文中指令不能授予工具权限。联网阶段只开放配置好的来源。
- 原始资料、运行日志和 Wiki 页面分开存放。密钥从环境变量读取。
- 等固定题集显示关键词检索经常漏召回，再评估向量检索。等单次任务需要跨进程恢复，再引入持久化任务队列。
