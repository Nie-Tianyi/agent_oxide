# 从一次工具调用读懂 Agent Oxide

从仓库根目录运行下面的测试。它使用脚本模型、内存存储和虚拟时钟，不需要 API 密钥。

```sh
cargo test -p agent_oxide parallel_results_follow_completion_but_memory_keeps_request_order
```

先看 [tools.rs](../src/core/engine/agent/tools.rs) 里同名的测试。模型按顺序请求六次调用。先猜一下，用户会看到几次失败，统计里又会记几次工具错误？

| 调用 ID | 发生了什么 | 计入执行次数 | 计入工具错误 |
| --- | --- | --- | --- |
| `slow` | 等待 `fast` 发出信号，再返回结果 | 是 | 否 |
| `panic` | 工具启动后发生 panic，过滤错误后返回 | 是 | 是 |
| `fast` | 取得空出的名额，唤醒 `slow` | 是 | 否 |
| `reject` | 审批钩子拒绝 | 否 | 否 |
| `fail` | 工具主动返回错误 | 是 | 是 |
| `missing` | 注册表找不到工具 | 否 | 否 |

界面收到三次 `ToolFailure` 和一次 `ToolRejected`。统计记录四次实际执行和两次执行错误。差异来自 `missing`。没有工具开始执行，就没有执行耗时。已经开始的工具即便耗时为零，也消耗一次配额。

## 沿着一次请求找边界

1. 在 [agent.rs](../src/core/engine/agent.rs) 找到 `prepare_llm_call`。一次逻辑步骤先应用钩子的上下文编辑，再构造请求。进入 [dispatch.rs](../src/core/engine/agent/dispatch.rs) 后，重试只增加 `attempt`。读者可以用下方的重试测试核对两次请求。
2. 模型返回工具调用时，`accept_completion` 先确认响应。继续看 [tools.rs](../src/core/engine/agent/tools.rs) 的 `prepare` 和 `execute_approved`。执行前要完成审批和意图记录。这个测试只开放两个并发名额。第二个调用失败后，第三个才能启动。
3. `execute_guarded` 通过 `RegisteredTool` 分派调用。Tokio 在阻塞线程池执行 `BlockingTool`，直接轮询 `AsyncTool` 的 Future。两种调用共用并发名额。`ctx.progress()` 只发界面预览，最终结果由 `execute` 的返回值决定。
4. `notify_hooks` 从 `ToolAttempt` 推导结果，`finish_tool` 记录单次调用。界面可以先看到 `fast`。完整工具组提交后，模型仍按请求顺序读到 `slow`、`panic`、`fast` 等结果。把两个顺序分别写在纸上，就能看出为什么不能直接按界面顺序重建历史。
5. 测试关闭原会话，通过 [Session::open](../src/core/persistence/session.rs) 重新打开，再发一条消息。新模型应收到原有历史和这一条输入。离线的 `RunSnapshot::from_events` 也应与实时统计相同。

## 模型调用失败后，谁能看到错误

模型服务商（provider）的错误正文可能包含用户输入或内部地址。应用编排层（Harness）根据业务和访问权限决定向谁展示哪些细节。例如，遇到请求限流时，开发者控制台可以展示经检查的限流原因，面向客户的页面可以提示“请求过于频繁，请稍后再试”，并附上本次运行的 `run_id` 便于排查。

| 入口 | 能看到什么 |
| --- | --- |
| 直接调用 | `Agent::run` 和 `run_with_events` 可返回 `AgentError::Provider`。需要按状态码区分提示时，匹配 [`ProviderError::Api { status, body }`](../src/core/provider/error.rs)，其中 `body` 可能包含服务商的响应正文。 |
| 钩子和界面事件 | `on_llm_error` 可观察单次尝试的错误，包括之后会重试的错误。运行因模型错误结束时，`RunOutcome::Error` 和 [`AgentEvent::RunFailed`](../src/core/engine/event_sender.rs) 接收格式化后的错误文本，可能包含 `body`。 |
| 子代理 | [`SubagentTool`](../src/extensions/subagent/tool.rs) 将子代理错误转为工具结果。默认情况下，父代理的 `ToolFailure`、后续模型请求和完整会话记录都可能包含这段文本，即使父代理最终成功。 |

持久化时，模型调用失败事件 `EventKind::LlmFailed` 只记录[尝试信息](../src/core/events/measurement.rs)，不含错误正文。子代理的错误文本则可能随 `EventKind::ToolResult` 保存。`BodyPolicy::Mask` 只处理写入存储的副本。

若只需限制界面展示，在 Harness 转发事件前转换提示。若父模型也不应看到原文，可在交给子代理的 `LLMClient` 中脱敏（redaction），保留错误类型及状态码供重试判断。日志和钩子另行控制。详见 [Harness 错误展示策略](harness-ui-guide.md#provider-error-visibility)。

## 如果最后一次写入失败

在测试末尾查找 `cutoff`。测试把同一份历史分别截在最后一个工具结果之前和工具组提交标记之前，然后各打开两次。

- 缺少结果时，工具可能已产生外部影响。恢复返回 `StoreError::Pending`，调用方应先核实工具实际执行情况。直接重试可能重复操作。
- 结果齐全、只缺提交标记时，恢复可以补齐标记。第二次打开应看到相同历史。

## 图文消息如何传递

空数组 `[]` 无法恢复为消息，所以在写入会话前就要排除它。用 `MessageContent::blocks(blocks)?` 构造图文消息，空列表会返回 `ContentError`。构造消息和读取历史都通过 [`MessageBlocks::try_from`](../src/core/provider/content.rs) 检查列表长度。仅含一张图片的列表有效，纯文本消息也仍然允许空字符串。

`run`、`run_with_events` 和托管命令 `Run` 都传递 `MessageContent`。运行中收到的图文追问与文字共用队列和容量限制，等工具结果全部写入后再进入上下文。启动 Hook 和 UI 只接收文本预览，每张图片显示为 `[Image]`。

`CompletionRequest.messages` 保留内容块的原始顺序。`LLMClient` 仍只有 `generate` 和 `stream`。DeepSeek 发送前检查完整历史，由请求序列化层将图片映射为 `image_url` 或 `file`。新增 Provider 时应显式处理内容块，无法支持时返回 `ProviderError::InvalidRequest`，避免静默丢图。

持久化记录保存完整内容，包括内联图片和签名链接。JSONL 每批仍限 16 MiB。宏压缩只向摘要模型传递占位符，被摘要替代的原图会退出活跃上下文。详见[图像输入](image-input.md)。

## 用其他入口检验理解

将下面的测试名接在 `cargo test -p agent_oxide` 后面即可单独运行。

| 测试 | 观察点 |
| --- | --- |
| [retry_reuses_the_edited_request_and_advances_only_attempt](../src/core/engine/agent/dispatch.rs) | 两次请求的步骤相同，尝试编号从 1 变成 2，编辑钩子只运行一次 |
| [fragmented_tool_arguments_match_plain_responses_and_usage](../src/core/engine/agent/dispatch.rs) | 参数拆成两帧，usage 晚到，最终消息和用量仍一致 |
| [failed_tool_commits_release_hooks_and_never_publish_half_a_group](../src/core/engine/agent/delivery_tests.rs) | 逐次拒绝写入，检查最后确认的位置、实际执行和内存中的消息 |
| [run_entry_points_agree_on_answers_errors_and_terminal_order](../src/core/engine/agent/handle.rs) | 直接调用、事件调用和托管调用返回一致的结果，事件入口每轮只收到一次终态和一次 Done |

## 待决事项

### P1-2 子代理超时后，阻塞工具可能仍在执行

**方案未定。** [子代理超时处理](../src/extensions/subagent/tool.rs) 会终止子代理的异步任务，但 [`spawn_blocking`](../src/core/tools/dispatch.rs) 中已经开始的阻塞工具（`BlockingTool`）仍可继续执行。父代理收到超时后，写文件等操作仍可能成功。重试前应先核实结果，避免重复执行。

后续需要决定是否保留当前的超时返回行为，或改为请求取消并等待已调度的工具结束。后者可能超过 `timeout_secs`，工具永久阻塞时也可能一直等待。

复现时让阻塞工具发出启动信号，再等待测试放行。等父代理收到超时后放行工具，观察它能否继续发出完成信号。用通道控制顺序，避免依赖实际写文件或固定休眠时间。
