# Agent Oxide 核心事件、持久化与可观测性重构计划

基于 0.9.0 · 已完成 PR 0–6，见[实测报告](core-events-baseline.md)、[受控上下文编辑](../README.md#versioned-context-edits)与 [JSONL 会话](../README.md#jsonl-sessions)。Loomis 默认使用 JSONL。旧快照保留在原处，可显式导入。见[双仓验收报告](pr6-acceptance.md)。下文 Rust 片段展示拟议接口，省略部分业务类型定义、导入和实现。

本次允许直接变更公开 API。唯一已知下游 Loomis 与 Agent Oxide 在同一轮重构中迁移。每个破坏性改动都要在对应阶段更新两边的调用点和测试，不设兼容期。已有用户会话的保全独立于代码接口迁移。

**首版成功标准**　给同一会话连续执行两轮压缩、关闭、重开。评估者仍能按步骤读到每条原始消息和每次工具结果，模型下一次收到的有序消息和压缩后的版本完全一致。实时指标与相同记录范围的离线统计相符。

### 本轮评审发现

| 当前代码中的风险 | 设计决定 | 验证位置 |
| --- | --- | --- |
| `SharedMemory` 是公开的 `Arc<RwLock<Memory>>`，Loomis 的 `resume_thread` 可以直接替换整个值 | 收回写守卫，外部只读快照，所有变更经过版本校验与提交 | §4、PR 4 |
| `execute_parallel` 按提交顺序等待结果，拒绝分支却立即插入消息 | 独立记录每个工具的实际终态，按原请求顺序一次提交完整消息组 | §3.5、PR 2 |
| `with_retry` 从 0 计数，现有观测器推断结束原因，流中途失败可能已发出预览 | 统一从 1 计数，区分尝试、流结束和消息提交 | §3.2、PR 5 |
| Loomis 直接 abort 后发送 Done，异步 shell 还持有旧 Memory | 统一终态责任，切换会话前排空或隔离旧工作 | §7、PR 3–5 |
| 文件写入后确认丢失时，调用方无法判断能否重试 | 用稳定批次 ID 查重，提供可判定的错误与恢复路径 | §5.2、PR 3 |

### 项目代码标准 · 生产级教学代码

此标准适用于两个仓库的所有代码，包括内部实现、公开 API、宏展开模板、示例、测试和基准。每个 PR 对涉及的代码逐项验收，既有代码按模块补齐。PR 0 将规则写入项目开发指南与仓库指引，避免只留在本计划里。

1. **名称能说明角色。** 所有参数、字段、局部变量、解构绑定及闭包参数都要有明确语义。分别使用 `requested_tool_call`、`completed_tool_result`、`persisted_message_id`，避免 `tc`、`res`、`tmp`、`data`。通道两端标明载荷与方向，如 `commit_request_sender`、`commit_receipt_receiver`。布尔量读成判断句。序号写清作用域及边界，时长优先用 `Duration`，序列化数字写明单位。
2. **每层都有可读说明。** Rust 注释沿用仓库英文风格。模块用 `//!` 交代责任、数据流、资源所有者和失败边界。所有类型、字段（含私有字段）、枚举变体、Trait、关联类型、常量和函数用 `///` 写清用途与约束。函数说明逐项覆盖参数、返回值、错误、可取消点与副作用，适用时提供 `# Errors`、`# Panics` 和可运行示例。
3. **逐个交代变量的意义。** 在局部绑定附近用 `//` 说明来源、用途和有效范围。紧密相关的解构或连续绑定可用同一段注释逐项解释。分支说明为何需要该判断，重点记录顺序依赖、锁释放、幂等、单位换算、边界值和失败后仍成立的条件。修改逻辑时同步修改注释。
4. **让错误可以处理。** 用有名称的类型隔离 ID、序号、版本和调用次数。无效状态在构造时拒绝。生产路径不以 `unwrap`、`expect` 或静默丢弃结果处理可恢复错误。错误保留操作、关联 ID 和底层原因，日志避免输出消息正文或凭据。异步等待前释放同步锁，明确取消时由谁收尾。
5. **测试也承担教学职责。** 测试名表达场景和预期，例如 `retry_after_lost_ack_returns_original_sequence_range`。注释交代输入、故障注入点与可观察结果。公开能力至少给出最小成功示例和一种失败处理。评审者须能从命名和注释解释一条记录从产生、提交到恢复的全过程。

每个 PR 都要通过文档构建和示例测试，并人工检查私有字段、局部变量和注释是否准确。仅靠公开项的 `missing_docs` 无法覆盖这些要求。

## 1. 架构决策

几乎所有类型的 Agent 都需要保存执行历史和观察运行状态，因此 Persistence 与 Observability 都是 core 的通用能力。轻量级 Agent 可以完全跳过上下文压缩，MicroCompact 和 MacroCompact 继续由 extensions 提供。模块归属、编译依赖和运行时启用是三个独立决定。

| 模块 | 归属 | 默认行为 |
| --- | --- | --- |
| events | core | 引擎提供类型化事件和运行身份，无消费者时跳过昂贵载荷构建 |
| memory | core | 只维护当前上下文及必要统计，无第二份完整历史 |
| persistence | core | 只定义跨后端的会话抽象、记录契约和通用回放语义 |
| in_ram、jsonl | core | 随框架提供，应用显式选择后端后才记录 |
| sqlite、mysql、postgres | core | 各自通过独立 Cargo feature 引入驱动，应用按需连接 |
| observability | core | 提供运行指标和结构化 tracing 适配，按需订阅，不安装全局日志订阅器 |
| compact | extensions | Micro、Macro 独立选择，两者默认关闭 |
| skills、sandbox、subagent、agent_kit | extensions | 保持现有位置，通过核心契约参与记录 |
| 标题生成、评估、Markdown 导出 | 可选扩展或 Harness | 使用会话 API，无须核心存储依赖模型或 UI |

首个可交付版本必须解决同一 Run 内压缩丢历史、正常恢复、轨迹读取与实时指标一致性。第二个里程碑交付 SQLite 并验证存储抽象。MySQL 和 PostgreSQL 根据使用需求独立排期。首版不引入通用消息总线、分布式事务、自动重做工具或评估打分器。

## 2. 目标结构与依赖

~~~text
src/core/
  provider/        LLMClient 等模型调用契约
  deepseek/        DeepSeekClient 实现 LLMClient
  tools/           工具定义与注册
  util/            通用工具函数
  events/          运行事实、身份、观察接口、可靠记录接口
  engine/          产生事件，执行 Hook，向前端提供实时事件流
  memory/          消息身份、版本、上下文有序变更
  observability/   RunMetrics、统计规则、tracing 适配
  persistence/     Session、SessionStore、版本化记录、通用提交与回放契约
  in_ram/          InRAMStore，进程内会话记录与契约测试参考实现
  jsonl/           JsonlStore，单文件追加、锁、缓冲、残行恢复
  sqlite/          SqliteStore，feature = persistence-sqlite
  mysql/           MySqlStore，后续独立 feature
  postgres/        PostgresStore，后续独立 feature
src/extensions/
  compact/         压缩策略、阈值、摘要模型、保留策略
~~~

沿用 provider 与 deepseek 的平级布局。每个后端依赖 persistence 并实现 SessionStore。persistence 不导入具体后端类型，文件操作、SQL、驱动错误转换、连接池、物理格式迁移和性能调优均由各后端负责。下游可在自己的 crate 内实现相同契约。

在 src/lib.rs 将各模块重新导出到 crate 根，提供 agent_oxide::observability 和 agent_oxide::events 等入口。删除原 extensions 下的 persistence 和 observability 导出。数据库模块与对应的根导出使用相同的 feature 条件。

~~~rust
use agent_oxide::provider::LLMClient;
use agent_oxide::deepseek::DeepSeekClient;
use agent_oxide::persistence::{Session, SessionStore};
use agent_oxide::in_ram::InRAMStore;
use agent_oxide::jsonl::JsonlStore;
// 在 agent_oxide 依赖上启用 persistence-sqlite 后可用
use agent_oxide::sqlite::SqliteStore;
~~~

引擎执行路径只认识事件、观察者和记录接口。组装层连接 Session 与 EngineContext。观测和存储彼此独立，任何一方关闭都不影响另一方。核心事件不引用 CompactHook、SkillHook 或具体数据库类型。数据库驱动按 feature 启用，选型前验证 Rust 1.88、许可证及现有 unsafe 约束。

## 3. 执行事实与记录边界

### 3.1 身份与顺序

- Session 表示一次会话。文件和数据库后端允许跨进程延续。一个 Session 可有多个 Run。Run 对应一次调用，Step 对应一次逻辑 LLM 调用。step 和 attempt 都从 1 开始，attempt 在每个逻辑调用内重置。
- 使用稳定的 session_id、run_id、message_id。工具用 run_id、step、tool_call_id 关联。子任务携带 parent_run_id 和父工具调用标识，独立统计。
- 时间戳用于展示，耗时由单调时钟计算。单个 Session 的写入者为选中保存的记录分配连续 seq。UI Token 和被过滤的事件不占 seq。
- 首版同一个 Session 只允许一个活跃顶层 Run，竞争者得到明确冲突。子任务通过同一写入者标记来源，恢复时隔离各自上下文。不同 Session 可以并发。

### 3.2 唯一产生位置

| 事实 | 产生位置 | 需要验证的语义 |
| --- | --- | --- |
| Run 开始、结束 | Engine 入口与统一退出路径 | 成功、异常、协作取消各有一次终态，硬中断通过恢复识别 |
| Step、用户输入、Hint | 循环和消息实际提交处 | Hint 在工具批次完整提交后进入上下文 |
| LLM 请求 | 上下文 Hook 全部完成后、每次实际调用处 | 记录上下文版本、模型、请求参数摘要、attempt。流式响应耗时覆盖最后一块 |
| LLM 结果、重试 | Provider 返回、流结束、重试决策处 | 直接使用实际 FinishReason 和 Usage，缺失值保留未知，区分请求失败与响应校验失败。退避期间取消不增加尝试，流打开后出错不自动重发 |
| 工具请求、拒绝、执行 | 审批前、拒绝分支、单个工具执行体 | 拒绝不计为执行，耗时排除审批和其他并行工具，记录 origin |
| 工具结果与消息 | 工具完成和上下文提交处 | 完成顺序允许不同于消息顺序，正文只保存一次，消息引用结果 ID |
| 上下文变化 | Memory 受控变更入口 | 保存初始内容、消息追加、替换、移除和有序上下文版本 |
| 干预及子任务 | 对应扩展的决策和子运行边界 | 可关联到父调用，父子 Token 不重复计入汇总 |

统一使用 EngineEvent 描述执行事实。AgentEvent 用于 UI 实时展示，按前端实际需求调整载荷，直接更新 Loomis 和 Subagent 的匹配分支。Token 和 Progress 可直接走快速路径。持久化格式带 schema_version，使用明确的转换和版本测试，避免运行时枚举变动直接破坏历史文件。Session 创建、改名、旧数据导入等由 Session 层记录，无需伪造 Engine 调用。

### 3.3 消费与可靠性

- 普通观察者同步接收只读事件，负责短时计算。UI 慢消费和日志过滤均不得控制持久化。大型正文用共享引用，日志默认只输出标识、大小和状态。
- 可靠记录器独立支持异步背压、提交确认和错误反馈。避免以可丢消息的广播通道承担持久化。同步 Hook 只构造有序变更，异步提交由引擎在下一次外部调用前完成。
- 启用持久化时建议默认严格模式。必须保存的记录失败则停止后续执行，报告最后确认 seq，禁止继续使用未确认的上下文。重新打开时从已确认状态恢复。宽松模式后续再加，必须标明轨迹不完整。
- 区分排队、写入、持久化确认。首版所有获准工具在实际执行前确认执行意图，结果产生后及时提交，Run 返回前确认终态。文件等待同步成功，数据库等待对应事务提交。普通 flush 不承诺断电安全。
- 统一结束顺序为执行结果确定、finish hooks 完成、终态持久化确认（如已启用）、向调用方报告结果、Done。持久化失败不能先发成功再发失败。正常收尾时 Done 始终最后且只有一次。

### 3.4 给引擎的两个接口

观察器只读借用单个事实。记录器接收有所有权的非空批次，异步返回提交结果。二者都能动态分发，启用不同组合无需给 `Agent<C>` 增加后端泛型。下例的 `BoxFuture` 来自 `futures_util::future`，只在异步动态分发边界使用。存储 Trait 使用与 `LLMClient` 一致的静态分发。

~~~rust
/// Observes a fact after the engine has accepted the corresponding transition.
pub trait EventObserver: Send + Sync {
    /// Update local counters or emit a diagnostic from the borrowed event.
    ///
    /// The engine calls observers in registration order. This callback must
    /// return promptly and must never wait for I/O or re-enter the engine.
    fn on_event(&self, event: &EngineEvent);
}

/// Commits the execution facts that must survive beyond the current step.
pub trait EventRecorder: Send + Sync {
    /// Transfer one non-empty, ordered batch to the session's single writer.
    ///
    /// Success means the selected backend has confirmed the entire batch.
    /// Dropping the waiting future does not revoke a request already queued.
    ///
    /// # Errors
    /// A failed or uncertain commit blocks further execution until resolved.
    fn commit(
        &self,
        event_batch: EventBatch,
    ) -> BoxFuture<'_, Result<CommitReceipt, RecordError>>;
}
~~~

在启用存储时，处理顺序为构造并校验变更 → 提交关联事实 → 发布已确认的新上下文 → 通知观察器。无存储时省略提交。记录器由组装层安装一次，禁止再以普通观察器身份注册。观察器只做短时计算，观测异常通过独立诊断通道报告，禁止重新提交同一事实。Token 预览不等待存储，也不会进入已提交消息统计。

批次只含同一 Session 的相关事件，运行事实携带 run_id，作用于某一步时再携带 step。会话改名等管理操作经同一写入者排序。写入者负责将事件映射为带版本的记录并分配序号。返回的 `CommitReceipt` 含批次 ID 和已提交的首尾序号。引擎只依赖事件层的回执与错误类型，后端错误通过 source 保留。

### 3.5 并行工具的顺序示例

模型依次请求 A、B、C。B 被拒绝，C 比 A 先完成。测试用同步屏障控制完成顺序，避免依赖调度时间。

| 时机 | 保存的事实 | 下一次模型请求 |
| --- | --- | --- |
| 收到模型消息 | 保存带三个调用的 Assistant 消息及其 ID | 等待完整配对 |
| B 被拒绝 | 保存拒绝原因和供模型读取的结果，实际执行次数仍为 0 | 等待 A、C |
| A、C 获准 | 先确认执行意图，再启动各自的计时和执行。失败则停止派发并释放已预留的 Hook 资源 | 等待 A、C |
| C 先结束 | 立即保存 C 的结果和本次执行耗时 | 等待 A |
| A 结束 | 保存 A 的结果，按原请求顺序提交消息引用 | 一次发布 Assistant、A、B、C，随后才能插入 Hint |

执行意图表示工具可能已运行。只有执行体真正进入时才计入实际调用，不能用意图数量替代。崩溃时仅有意图或开始记录的调用一律按结果未知处理。若结果已齐但引用组还没提交，恢复器只补齐确定性的引用组，使用稳定批次 ID 防止二次恢复重复插入。保留 `before_tool_call` 获准后恰好收到一次终态回调的约定，覆盖拒绝、失败、协作取消和提交失败。进程硬中断除外。

## 4. Memory 与 Compact

1. 初始化时登记预置 Memory 和 System Prompt。保持 provider::Message 线格式稳定，消息身份及 revision 由工作上下文管理。每次请求引用已提交的 context_version。
2. 追加消息或工具结果只写一次正文。上下文提交记录引用 ID 和 revision，保存可重建顺序的增量。一个工具批次只有在所有调用均配对后才成为可发给模型的上下文。
3. MicroCompact 产生消息新版本，原始工具结果保留。MacroCompact 保存新摘要、引用的旧上下文版本、受影响消息及压缩后的有序引用。二次压缩保留前一份摘要。压缩规则和模型均留在扩展。
4. 摘要生成期间若上下文版本变化，放弃失效结果。失败或空摘要可以记录诊断，不能提交上下文变更。压缩边界不能拆开 assistant 工具调用和对应的结果组。
5. Skill 注入、Agent Kit 动态上下文、清空会话也使用同一变更入口。清空上下文保留历史，创建新 Session 与显式删除历史分别处理。
6. 本次直接将 Memory.messages 设为私有，提供只读视图和受控变更 API。同步迁移框架内置写入点与 Loomis Hook，禁止返回可绕过记录的可变消息列表。用编译检查发现遗漏，省去每次 Hook 前后的快照比对。

### 4.1 工作上下文的写入权

移除对外可写的 `SharedMemory = Arc<RwLock<Memory>>`。检查 `EngineContext.memory`、`Agent::memory()`、两个 Builder、Agent Kit、Subagent 与 Loomis 的 `UiState`，防止调用方通过替换整个 Memory 绕过记录。只读者拿到不可变快照。Hook 只获得本次回调有效的编辑入口，写入者由引擎持有。待处理的 Hint 与外部动作经过队列，按会话身份路由。

~~~rust
/// A proposed transition from one immutable working-context snapshot.
/// Only the engine can publish the resulting revision.
pub struct ContextPatch {
    /// Identifies the parent or child context that owns these messages.
    context_id: ContextId,
    /// Revision read before a potentially slow operation, such as summarization.
    expected_version: ContextVersion,
    /// Identifies the source of the change for replay diagnostics.
    origin: ChangeOrigin,
    /// Ordered edits validated together so readers never see half a tool batch.
    operations: Vec<ContextOperation>,
}
~~~

构造器拒绝空操作、重复消息 ID、悬空引用及不合法的版本。操作覆盖插入、替换版本、移除活动引用、重排和清空。压缩策略通过 `origin` 标明来源，通用回放器只解释实际发生的编辑，无需加载 Compact。普通追加只记录新内容与必要引用。

1. Hook 从快照读取 `context_id`、版本和不可变消息引用，释放读锁后再计算摘要。
2. 单一上下文所有者串行处理补丁。持久化前比较身份和版本，拒绝过期结果。先在候选视图校验所有操作及工具配对。该上下文在提交完成前不处理第二个补丁。
3. 保存补丁和必要正文。提交失败时保持旧视图，丢失确认时暂停，按 §5.2 核对。提交成功后仅交换已准备好的视图，版本恰好增加一次。若确认与交换之间中断，重开时从记录恢复。
4. 多个 Hook 按注册顺序看见前一个已生效的结果。最后一个 Hook 完成后再生成调用快照。无效摘要只产生诊断，存储异常必须传回引擎。修改上下文的异步回调要能返回错误。

## 5. 存储契约与后端优化

SessionStore 面向逻辑操作，允许后端自选物理布局。应用通过 Session 创建、打开、追加、改名、查询与恢复。存储实现不得依赖 SharedMemory、LLMClient 或 UI。

| 操作 | 公共语义 |
| --- | --- |
| open_writer / metadata / list_sessions | 稳定 ID，标题可变，分页列出会话，不以标题作主键 |
| append_batch | 接收 expected_last_sequence 和稳定 batch_id。整批可见或不可见，成功返回提交范围。同一批重试去重，内容不一致或旧序号冲突必须报错 |
| read_page | 按 seq 正序分页，固定读取到首次查询的末尾序号，避免并发追加改变一次回放的范围 |
| close | 排空队列，等待写入确认，报告具体错误并释放写入权 |
| trajectory / restore | 由公共回放器提供基线实现。允许后端优化按 Run 查询、检查点定位和元数据索引，结果须与基线一致 |

### 5.1 SessionStore 与 SessionWriter

共享的 Store 处理发现、读取和写入权申请。每个 Session 的专属 Writer 持有写入权。生命周期分开后，评估工具可以只读访问，打开列表也不必持有写锁。由 `Session::create` 或 `Session::open` 以泛型接收 `Arc<Store>`，把具体 Writer 移入串行写入任务，在 Engine 边界通过 `EventRecorder` 隐藏后端类型。后端可以在运行时由应用按配置分支选择。

~~~rust
/// Shared access to session discovery, consistent reads and writer acquisition.
/// Cloning the owning Arc must preserve the same storage namespace.
pub trait SessionStore: Send + Sync + 'static {
    /// Backend-specific ownership of a single session's append rights.
    type Writer: SessionWriter;

    /// Create a fresh session or acquire an existing one, as specified by request.
    ///
    /// # Errors
    /// Reject an existing ID on creation, a missing ID on reopen, or a busy writer.
    fn open_writer(
        &self,
        request: OpenWriterRequest,
    ) -> impl Future<Output = Result<Self::Writer, StoreError>> + Send;

    /// Return identity, title and the last committed sequence for this session.
    ///
    /// # Errors
    /// Report a missing session or unreadable metadata without creating a file.
    fn metadata(
        &self,
        session_id: SessionId,
    ) -> impl Future<Output = Result<SessionMetadata, StoreError>> + Send;

    /// List a bounded page of sessions using the query's filter and cursor.
    ///
    /// # Errors
    /// Reject invalid cursors and propagate backend read failures.
    fn list_sessions(
        &self,
        query: SessionQuery,
    ) -> impl Future<Output = Result<SessionPage, StoreError>> + Send;

    /// Read complete batches in ascending sequence order within the fixed window.
    ///
    /// # Errors
    /// Report gaps, corrupt records or unsupported schema versions explicitly.
    fn read_page(
        &self,
        window: ReadWindow,
    ) -> impl Future<Output = Result<RecordPage, StoreError>> + Send;
}

/// One writer task owns this handle. It never needs concurrent mutable access.
pub trait SessionWriter: Send + 'static {
    /// Commit the whole batch, returning its original receipt on an exact retry.
    ///
    /// # Errors
    /// Distinguish a rejected write from a write whose outcome is unknown.
    fn append_batch(
        &mut self,
        batch: &RecordBatch,
    ) -> impl Future<Output = Result<CommitReceipt, StoreError>> + Send;

    /// Consume this handle after all queued requests have been resolved.
    ///
    /// # Errors
    /// Surface failures during final synchronization or release of ownership.
    fn close(self) -> impl Future<Output = Result<(), StoreError>> + Send;
}
~~~

`OpenWriterRequest` 区分 `CreateNew` 与 `Resume`。新建同时提交唯一的 SessionCreated 记录（序号 1），失败不得展示空会话。为创建请求预先生成稳定的会话和批次 ID，确认丢失时先核对已有记录。恢复先取得写入权再固定读取上限，避免在回放与接管之间漏掉新记录。只读评估直接使用 metadata 和 read_page，不取得写入权。

### 5.2 批次、分页与失败恢复

~~~rust
/// A retryable append request. The constructor validates the sequence range.
pub struct RecordBatch {
    /// Must match the session bound to the writer that receives this batch.
    session_id: SessionId,
    /// Generated once before enqueueing and reused across all retries.
    batch_id: BatchId,
    /// Last committed sequence observed by the writer, zero for an empty log.
    expected_last_sequence: SequenceNumber,
    /// Versioned records in commit order. Construction rejects an empty slice.
    records: Box<[SessionRecord]>,
}

/// A stable interval for one replay, bounded on complete batch boundaries.
pub struct ReadWindow {
    /// Identifies the log whose sequence numbers are being compared.
    session_id: SessionId,
    /// Skip records already delivered. Zero starts at the beginning.
    after_exclusive: SequenceNumber,
    /// Last record visible when the reader captured the session metadata.
    through_inclusive: SequenceNumber,
    /// Limit whole batches per page while allowing a final short page.
    max_batches: NonZeroUsize,
}
~~~

私有字段提供只读访问器和经过校验的构造器，允许第三方后端实现同一套协议。新批次从 `expected_last_sequence + 1` 开始，使用检查溢出的算术。页游标必须位于批次末尾，下一页沿用原上限。例如首读上限 12、已读至 8，此时追加到 15，下一页仍只读 9–12。若尚未到上限却出现空页，按缺口处理。

| 条件 | 后端与引擎行为 |
| --- | --- |
| 写入权失效或属于其他会话 | 拒绝操作。旧 Writer 不得向新持有者的会话追加 |
| 同一 batch_id 已存在 | **先查重，再比较尾序号**。会话、原前序号、版本和记录内容全部一致时返回原回执。内容有差异返回批次冲突 |
| 新 batch_id，前序号不匹配 | 返回期望和实际尾序号，暂停并重新核对，禁止改号后盲写 |
| 明确未写入 | 只对可恢复错误有限重试，保留同一 ID、内容与序号 |
| 写入后确认丢失 | 阻止新批次越过该批。使用同一批重试或重新取得写入权并核对目标范围。确认存在后恢复视图，无法判定时返回结果未知，绝不重跑工具 |
| 未知格式、批次内损坏、序号缺口 | 报告会话与位置，停止回放，保留原始数据 |

关闭时停止接收新请求，等候队列排空并显式调用 `close`。Drop 仅承担兜底释放，不能用作成功确认。写入任务退出时唤醒所有等待者，禁止无限等待。手动保存通过排在同一队列里的确认请求实现，不追加重复消息。

### 5.3 后端实施边界

**InRAMStore** 在存储实例存活期间保留完整会话记录，适合临时 Agent、评估和契约测试。memory::Memory 随压缩改变当前上下文，in_ram::InRAMStore 仍能回放压缩前的消息。关闭 Session 后可通过同一存储实例重新打开。释放最后一个存储句柄或退出进程后记录消失。提交确认只保证进程内可见，需要跨进程恢复时应选择文件或数据库后端。

**JSONL** 每会话一个 `.agent/sessions/<session_id>.jsonl`。应用可指定根目录。单写入者、跨进程排他写入、复用文件句柄，默认停止 JSON 和 Markdown 双写。每行保存一个带版本的批次，包含会话 ID、批次 ID、前序号和有序记录。换行是完整帧的必要条件，读取时还需校验内容和序号。完整行只保证整批解析，无法证明调用方已收到同步确认。

- 首版严格写入先完整编码，再写入、刷新缓冲并同步文件，成功后才公开已确认尾序号。新建文件还需处理平台相关的目录项持久性。独立读者通过与写入者协调的读窗口取得确认边界，拿不到一致视图时明确返回忙，禁止直接把文件长度当作提交位置。
- 恢复时先取得写入权。结尾缺换行的残行先报告并保留可诊断信息，在独占状态下修复后再接受新写入。完整但无法解析的行即使处在末尾也视作损坏。确认丢失但存在完整合法批次时，重新同步、核对原批次后再承认成功。
- 限制单批字节数，超限返回可处理的错误，不静默截断。顺序回放保留读游标，禁止每页从头扫描。写入期间维护可重建的批次索引，避免每次追加遍历历史。无常驻索引文件。

**SQLite** 用 sessions、records 和批次去重约束，事务内校验最后序号并写入记录和元数据。为 session_id + seq 与 session_id + run_id + seq 建索引。评估 WAL、预编译语句、批量插入和忙等待上限。同步驱动隔离到专用线程，避免阻塞 Tokio。用真实数据库文件验证重开、锁竞争和事务回滚。

**PostgreSQL / MySQL** 各自独立模块和 feature。按会话做版本条件更新或行锁，事务内提交批次，连接池跨会话共享。根据执行计划评估 PostgreSQL JSONB、批量写入，以及 MySQL JSON、生成列和索引。高频查询字段优先使用独立列。禁止默认索引完整正文。以同一份契约测试和真实负载判定优化收益。

## 6. 读取、观测和恢复

- load_trajectory 返回原始执行事实，可逐 Run 流式读。restore_memory 只恢复已提交的活动上下文及 Usage。两者使用相同 seq 边界。恢复不重新摘要、不再次执行工具、不重复注入初始 System Prompt。
- Run 无终态且写入权已释放时标记 Interrupted。工具已开始但缺少结果时返回未决调用清单，不推断成功或失败。未完成配对前阻止下一次 LLM 请求，由 Harness 决定补录已知结果或回到安全边界。
- RunMetrics 与离线统计共用计数规则。分别报告逻辑调用、实际尝试、拒绝、执行、错误和未知 Usage。父任务直接成本与子任务汇总分列。运行中只保留活动上下文和所需汇总。
- 生命周期日志由统一适配器输出结构化字段。锁异常、解析、网络、写入错误等诊断留在原模块。持久化故障不能递归进入同一写入链路。关闭 tracing 后轨迹必须不变。
- 默认不保存逐 Token 数据。消息正文、参数和工具结果进入会话文件前提供可配置脱敏策略。若脱敏影响精确恢复，元数据标明受限，不能承诺原样恢复。评估只覆盖 Engine 实际收到的输出，不承诺恢复工具层已经截断的数据。

**可复核的统计样例**　第一次模型请求失败，重试成功并返回 Length，下一步返回 Stop。期望 2 个 Step、2 次逻辑调用、3 次实际尝试、1 次重试。若在退避期间取消，则只有 1 次实际尝试、0 次实际重试。末块缺少 Usage 时记录已知用量和缺失次数。辅助摘要、标题调用单列，不增加主循环 Step。按 Run 聚合时排除前一轮使用量。

## 7. 新 API 与 Loomis 联动迁移

涉及文件、锁、数据库和恢复的初始化在显式异步入口完成。两个 Builder 共享同一个组装路径，统一由同步 build() 返回 Result 并校验配置。以下为拟议调用示例。

~~~rust
// Keep the store available for read-only inspection after the agent closes.
let session_store = Arc::new(JsonlStore::new(".agent/sessions"));
// Acquire exclusive append rights before constructing the synchronous engine.
let active_session = Session::create(Arc::clone(&session_store)).await?;
// The stable ID survives title changes and is sufficient to reopen the log.
let session_id = active_session.id();
// The UI reads this handle while the observer updates the current run.
let run_metrics = Arc::new(RunMetrics::new());
// The agent takes ownership of the session. The caller retains the metrics handle.
let agent = Agent::builder(language_model_client, model_name)
    .session(active_session)
    .metrics(Arc::clone(&run_metrics))
    .build()?;

// Preserve the run outcome until shutdown has also been checked, even on error.
let run_result = agent.run(user_input).await;
// Closing the writer releases the session for a subsequent Runtime or process.
let close_result = agent.close().await;
// Report both errors if execution and shutdown fail in the same invocation.
let final_answer = combine_run_and_close(run_result, close_result)?;
~~~

上例 `combine_run_and_close` 表示应用层的错误合并策略。长驻应用在多轮调用间复用 Agent，只在切换或退出时关闭。恢复用 `Session::open(Arc::clone(&session_store), session_id).await?`。Session 已带恢复后的 Memory，与另行传入的初始 Memory 冲突时返回配置错误，禁止静默覆盖。高级 Builder 提供从 Session 构造的入口。同步更新 AgentAssembler、结构化生成、示例、测试和 Loomis，验证宏展开路径。

- 新路径接通时直接删除 PersistenceHook、ObservabilityHook、TraceStore、重复的 TraceEvent 和旧快照读写 API。SubagentTool 直接使用子运行观察者，移除 with_trace_store。行为控制型 Hook 继续负责干预。
- 旧 JSON 通过显式导入到新 ID，保存来源、原文件指纹与 history_complete=false。重复导入可检测，旧文件保持不变。已有 Markdown 不自动解析，也不虚构已丢失的步骤和用量。

### Loomis 调用点与验收

以下路径相对 ../loomis。Loomis 的 .cargo/config.toml 已通过 patch.crates-io 指向相邻的 agent_oxide。每次联调从 Loomis 根目录运行 Cargo，用 cargo tree -i agent_oxide 核实实际依赖路径。版本变更时同步更新 crates/loomis-core/Cargo.toml 的 0.9.0 约束与 Cargo.lock，避免测试误用已发布的旧版。

| 阶段 | Loomis 文件 | 同步改动 |
| --- | --- | --- |
| PR 1–2 | crates/loomis-core/src/{app,lib,hooks/mod}.rs | 更新导入、公开转发与 Builder 错误处理。用 InRAMStore 在测试中注入 Session |
| PR 3 | crates/loomis-core/src/{config,app,runtime}.rs、bins/loomis/src/main.rs、tui/{input,event}.rs | 在联调环境接通 JsonlStore，按 Session ID 新建、列出、切换和恢复。验证异步保存、退出确认和协作取消 |
| PR 4 | crates/loomis-core/src/runtime.rs、hooks 下的 plan_mode_hook、profile_hook、todo_hook、system_prompt_hook | 迁移动态提示词读写及测试。恢复后同一段动态提示词只能出现一次。正式切换并删除退出与清空时的全量快照，手动保存只确认写入，改名只更新元数据 |
| PR 5 | crates/loomis-core/src/app.rs、bins/loomis/src/tui/{app,input,ui}.rs | 用 RunMetrics 替换 trace_store，更新子任务和前端事件消费。验证审批、取消、重试、状态栏和终态显示 |
| PR 6 | 两个工作区的测试、说明和依赖清单 | 用临时会话目录在 Loomis 完成新建、压缩、退出、重启、恢复、继续对话。核对完整历史、下一次模型上下文及指标，确认只生成一个会话 JSONL |

表中阶段按主要工作标记。若接口提前移除，同步提前迁移所有受影响的调用点。两边的关联改动一起验收，禁止依靠旧版依赖或临时转发层通过测试。

### 7.1 Loomis 的运行与退出顺序

1. 只有 loomis-core 依赖 Agent Oxide。将涉及存储的 `Runtime::build` 改为异步，由已有异步 main 等待。TUI 通过 Runtime 命令和结果事件办理保存、列出、恢复，避免在同步键盘处理函数里阻塞等待 I/O。同步更新测试入口。建议沿用 Loomis 的 `.loomis/threads` 目录，新会话只写 `<session_id>.jsonl`，旧 JSON 通过显式导入处理，移除 `.loomis/current` 的读写依赖。
2. 新请求顶替旧请求、取消、清空和切换先请求协作停止。引擎停止派发新工具，解除正在等待的审批，处理在途工作，提交已知结果与终态。正常路径由引擎独占发送终态和 Done。Loomis 不再在 abort 后无条件补发。超时或 panic 由驱动标明中断并去重，未决工具交给恢复流程。
3. 用户主动调用的工具与加载 Skill 经统一会话入口记录。异步任务捕获发起时的 Session ID 和运行身份，结果只提交到原会话。若工具组未配对，先排队，在安全边界应用。切换时重建或更新 UiState、Hook 和子任务的只读句柄，旧会话的 Hint、结果和指标不得串入新会话。
4. 退出时 TUI 清理终端资源，异步主流程等待驱动关闭和 Writer 确认。关闭错误返回给调用方，禁止只发送 Shutdown 就退出进程。重构期同步维护 Loomis 的 AGENTS.md 与 LOOMIS.md。

## 8. 实施路线与验收门槛

每一阶段独立 PR，测试按仓库惯例放在对应模块内部。优先打通一条最小的端到端路径，再扩展后端。

| PR | 范围与主要文件 | 完成标准 |
| --- | --- | --- |
| 0 基线 | 开发指南、engine/agent.rs、memory/buffer.rs、extensions/compact、observability、persistence | 落实教学代码标准。记录流式与普通运行、Hook 顺序、Done、旧 JSON 样本和并行工具的现状，标出预期改变的顺序。记录无订阅者性能基线 |
| 1 模块边界 | core/mod.rs、extensions/mod.rs、lib.rs、core/events、两个 Builder | 迁移 persistence 和 observability，直接切换导入路径。引入实际运行 ID 和观察、记录接口。无存储配置不创建目录或后台任务 |
| 2 最小闭环 | core/persistence、core/in_ram、engine/agent.rs、memory | 用 InRAMStore 接通 Session 与回放器，覆盖用户消息、LLM、工具、终态。验证同一实例重开、去重、冲突及错误传播，全程无文件 I/O |
| 3 JSONL | core/jsonl、lib.rs | 复用 InRAMStore 的通用契约测试。一个文件完成多轮追加、关闭、跨进程重开。对残行、损坏、并发打开、磁盘写入失败和确认丢失注入故障。Loomis 完成联调准备 |
| 4 上下文与切换 | memory、compact/mod.rs、skills/skill_hook.rs、agent_kit/context.rs、generation.rs、Loomis | 同一 Run 内多次 Micro 与 Macro 压缩，原始消息可查，重开后的下一次请求上下文逐项一致。关闭压缩也通过。此时才将 Loomis 默认写入切换到 JSONL，同步移除旧快照路径 |
| 5 观测与日志 | engine 调用边界、observability、subagent/tool.rs | 实测 attempt、Length、并行工具耗时和拒绝。在线与回放指标一致。逐处去除重复业务日志，保留内部诊断 |
| 6 双仓验收 | Loomis、导入器、示例、README、CHANGELOG、Harness 指南 | 两个工作区分别通过格式、Clippy 和测试，完成 Loomis 端到端验收。确认无旧接口依赖、无双写，标明中断与脱敏限制 |
| 7 SQLite | Cargo.toml、core/sqlite、lib.rs、CI 特性矩阵 | 与 JSONL 复用契约套件，同一组事件恢复结果一致。默认依赖树无数据库驱动 |
| 8 后续后端 | core/postgres、core/mysql、各自 feature 与根导出 | 每个后端单独验证真实事务、并发、迁移、断线后重试和查询性能，按需求发布 |

PR 0–4 是历史完整性的关键路径。在所有上下文写入点接通前，PR 2–3 只在测试和显式联调中使用新路径，避免给真实会话留下不完整轨迹。PR 5 的计时和指标工作可在 PR 2 后开展，PR 6 依赖 PR 4、5。数据库接入不阻塞首版。检查点、数据库查询下推和压缩编码只在基准说明值得时加入。

### 发布前必过的端到端场景

1. 同一个 Run 内执行并行工具、一次拒绝、一次失败、一次重试、一次 length 续写以及两轮压缩。用可控假模型比对所有原始消息、结果与每次请求的上下文版本。
2. 在工具开始后、部分结果已写入时、摘要生成中、终态确认前分别中断。重开只看到完整提交，未知副作用不自动重试。硬中断不承诺 Done。
3. 分别只开观测、只开持久化、全部开启和全部关闭。比较任务输出、Hook 顺序、UI 事件以及持久化开启时的完整历史。验证没有隐式 LLM 标题请求。
4. 使用大工具输出和长会话测量每步新增字节、吞吐、写入确认 p95、恢复耗时、峰值内存和关闭功能时的开销。禁止每步重写历史与逐请求复制完整上下文到日志。
5. 测试两个写入者竞争、写入成功但确认丢失、相同 ID 不同内容、只读分页中途追加以及恢复两次。确保已确认序号无缺口、重复批次不重复计费、过期摘要不改变版本。
6. 在 Loomis 审批等待、并行工具执行、用户命令未结束时分别取消、切换和退出。断言正常终态只发送一次，Done 最后，旧任务无法污染新会话，写入失败不会显示成功。
7. 两仓执行 `cargo fmt --all -- --check`、`cargo clippy --all --all-targets -- -D warnings`、`cargo test --all`、`cargo doc --workspace --no-deps --document-private-items`。框架另跑 `cargo test --doc --workspace`、`cargo bench --no-run` 和 Rust 1.88 的 locked 构建。新增 feature 后补默认、独立后端及组合构建，执行依赖许可证和审计检查。PR 逐项复核代码标准，文档化所有示例中的错误处理和生命周期。

## 9. 首版取舍与后续优化

- 首版采用每行一个批次，包含一条或多条记录。对外提供逐事件读取，评估者无需解析物理布局。
- 首版严格模式每批确认，允许把同一次状态转换的多条事实合批。队列容量与批次大小由基准确定。后续若引入更宽松的同步策略，须单独说明可能丢失的范围，禁止默默降低默认保证。
- 首版明确记录执行意图和结果之间的未知区间。存储事务不能代替外部工具的事务，框架不承诺外部副作用恰好发生一次。
