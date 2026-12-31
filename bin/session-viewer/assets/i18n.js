"use strict";

// This script runs before the stylesheet so a saved dark theme applies on
// the first paint. The browser may deny storage even on a loopback origin.
function preference(key, allowed, fallback) {
  try {
    const saved = localStorage.getItem("session-viewer." + key);
    if (allowed.includes(saved)) return saved;
  } catch { /* Keep the controls usable with in-memory preferences. */ }
  return fallback;
}
function savePreference(key, value) {
  try {
    localStorage.setItem("session-viewer." + key, value);
  } catch { /* The choice still applies to this page. */ }
}
const root = document.documentElement;
root.lang = preference("language", ["zh-CN", "en"], /^zh\b/i.test(navigator.language) ? "zh-CN" : "en");
let theme = preference("theme", ["system", "light", "dark"], "system");
const darkMode = matchMedia("(prefers-color-scheme: dark)");
function applyTheme() {
  root.dataset.theme = theme === "system" ? (darkMode.matches ? "dark" : "light") : theme;
}
darkMode.addEventListener("change", applyTheme);
applyTheme();

// Only viewer labels enter this catalog. Recorded text, IDs, model names
// and tool output are always inserted verbatim by the rendering code.
const format = number => number.toLocaleString(root.lang);
const plural = (n, word, many = word + "s") => `${format(n)} ${n === 1 ? word : many}`;
const messages = {
  pageTitle: ["会话查看器 · Agent Oxide", "Session Viewer · Agent Oxide"],
  viewer: ["会话查看器", "Session Viewer"],
  sessions: ["会话列表", "Sessions"],
  closeNav: ["关闭会话列表", "Close session list"],
  toggleNav: ["切换会话列表", "Toggle session list"],
  chooseSession: ["选择会话", "Choose a session"],
  search: ["搜索会话标题或 ID", "Search by title or ID"],
  local: ["本地会话", "Local sessions"],
  readOnly: ["只读", "Read-only"],
  copyId: ["复制会话 ID", "Copy session ID"],
  masked: ["已脱敏", "Masked"],
  language: ["语言", "Language"],
  theme: ["主题", "Theme"],
  system: ["跟随系统", "System"],
  light: ["浅色", "Light"],
  dark: ["深色", "Dark"],
  refreshSessions: ["刷新会话", "Refresh sessions"],
  refresh: ["刷新", "Refresh"],
  chat: ["对话", "Conversation"],
  trace: ["执行轨迹", "Trace"],
  inspector: ["节点详情", "Node details"],
  closeDetails: ["关闭详情", "Close details"],
  copy: ["复制", "Copy"],
  copied: ["已复制", "Copied"],
  copyDenied: ["浏览器未允许复制，请手动选择文本", "Copying is blocked. Select the text and copy it manually."],
  expand: ["展开全文", "Show full text"],
  collapse: ["收起全文", "Show less"],
  inlineImage: ["内联图片", "Inline image"],
  viewImage: ["查看内联图片", "View inline image"],
  fileImage: ["文件引用", "File reference"],
  remoteImage: ["外部图片 · 未加载", "External image · Not loaded"],
  image: ["[图片]", "[Image]"],
  reasoning: ["思考过程", "Reasoning"],
  initial: ["初始上下文", "Initial context"],
  hint: ["补充提示", "Hint"],
  role_user: ["你", "You"],
  role_assistant: ["智能体", "Agent"],
  role_tool: ["工具", "Tool"],
  role_system: ["系统提示词", "System prompt"],
  succeeded: ["成功", "Succeeded"],
  failed: ["失败", "Failed"],
  rejected: ["已拒绝", "Rejected"],
  unfinished: ["未完成", "Unfinished"],
  cancelled: ["已取消", "Cancelled"],
  request: ["请求失败", "Request failed"],
  stream: ["流式响应失败", "Stream failed"],
  validation: ["响应校验失败", "Response validation failed"],
  insert: ["插入", "Insert"],
  replace: ["替换", "Replace"],
  remove: ["移除", "Remove"],
  remove_many: ["批量移除", "Remove multiple"],
  clear: ["清空", "Clear"],
  move: ["移动", "Move"],
  callId: ["调用 ID", "Call ID"],
  status: ["状态", "Status"],
  intent: ["批准执行", "Approval"],
  unrecorded: ["未记录", "Not recorded"],
  executionTime: ["执行耗时", "Execution time"],
  resultSeq: ["结果序号", "Result sequence"],
  commit: ["工具组提交", "Tool group commit"],
  uncommitted: ["未提交", "Not committed"],
  interventions: ["审批与交互", "Approvals and interactions"],
  child: ["子任务", "Child run"],
  runId: ["运行 ID", "Run ID"],
  steps: ["步骤", "Steps"],
  attempts: ["模型尝试", "Model attempts"],
  tokens: ["Token", "Tokens"],
  args: ["输入参数", "Arguments"],
  output: ["输出结果", "Output"],
  noResult: ["尚无结果", "No result yet"],
  origin: ["来源", "Source"],
  version: ["编辑前版本", "Previous version"],
  sequence: ["记录序号", "Record sequence"],
  contextEdit: ["上下文编辑", "Context edit"],
  changes: [n => `${format(n)} 项`, n => plural(n, "change")],
  stepCount: [n => `${format(n)} 步`, n => plural(n, "step")],
  toolCount: [n => `${format(n)} 次工具执行`, n => plural(n, "tool execution")],
  tokenCount: [n => `${n} Token`, n => `${n} ${n === "1" ? "token" : "tokens"}`],
  attemptCount: [n => `${format(n)} 次尝试`, n => plural(n, "attempt")],
  retryCount: [n => `${format(n)} 次重试`, n => plural(n, "retry", "retries")],
  run: [n => `第 ${n} 轮`, n => `Run #${n}`],
  step: [n => `步骤 ${n}`, n => `Step ${n}`],
  attempt: [n => `第 ${n} 次尝试`, n => `Attempt ${n}`],
  locateFailure: ["定位失败的调用", "Show failed call in trace"],
  viewTrace: ["查看轨迹", "View trace"],
  viewChat: ["查看对话", "View conversation"],
  runStats: [n => `查看第 ${n} 轮统计`, n => `View statistics for run #${n}`],
  noResponse: ["无响应记录", "No response recorded"],
  missingResult: ["缺少结果", "Missing result"],
  modelCall: ["模型", "LLM"],
  input: ["输入", "Input"],
  edit: ["编辑", "Edit"],
  hook: ["钩子", "Hook"],
  model: ["模型", "Model"],
  callSeq: ["调用序号", "Call sequence"],
  responseSeq: ["响应序号", "Response sequence"],
  stepNumber: ["步骤", "Step"],
  attemptNumber: ["尝试", "Attempt"],
  contextVersion: ["上下文版本", "Context version"],
  messageCount: ["消息数量", "Messages"],
  toolDefinitions: ["工具定义", "Tool definitions"],
  effort: ["推理强度", "Reasoning effort"],
  effort_low: ["低", "Low"],
  effort_medium: ["中", "Medium"],
  effort_high: ["高", "High"],
  effort_extrahigh: ["很高", "Extra high"],
  effort_max: ["最高", "Maximum"],
  limit: ["生成上限", "Token limit"],
  streaming: ["流式响应", "Streaming"],
  yes: ["是", "Yes"],
  no: ["否", "No"],
  elapsed: ["耗时", "Duration"],
  reason: ["结束原因", "Finish reason"],
  reason_stop: ["正常结束", "Stop"],
  reason_length: ["达到长度上限", "Length limit"],
  reason_tool_calls: ["调用工具", "Tool calls"],
  reason_content_filter: ["内容过滤", "Content filtered"],
  reason_insufficient_system_resource: ["系统资源不足", "Insufficient resources"],
  failureStage: ["失败阶段", "Failure stage"],
  backoff: ["计划退避", "Planned backoff"],
  response: ["模型回复", "Model response"],
  retries: ["实际重试", "Retries"],
  requests: ["请求工具", "Tool requests"],
  executed: ["已执行", "Executed"],
  modelTime: ["模型累计耗时", "Total model time"],
  toolTime: ["工具累计耗时", "Total tool time"],
  direct: ["主模型", "Main model"],
  auxiliary: ["辅助模型", "Auxiliary model"],
  children: ["子任务", "Child runs"],
  purpose: ["用途", "Purpose"],
  prompt: ["输入 Token", "Input tokens"],
  completion: ["输出 Token", "Output tokens"],
  total: ["合计 Token", "Total tokens"],
  knownInput: ["已知输入", "Known input"],
  knownOutput: ["已知输出", "Known output"],
  missingUsage: ["缺失用量", "Missing usage"],
  missingCount: [n => `${format(n)} 次`, n => plural(n, "response")],
  unknown: ["未知", "Unknown"],
  summary: [(runs, records) => `${format(runs)} 轮 · ${format(records)} 条记录`,
    (runs, records) => `${plural(runs, "run")} · ${plural(records, "record")}`],
  noRuns: ["暂无运行记录", "No runs yet"],
  noCalls: ["此会话还没有保存模型调用。", "This session has no saved model calls."],
  maskedSession: ["已脱敏会话", "Masked session"],
  untitled: ["未命名会话", "Untitled session"],
  loadingSessions: ["正在读取会话…", "Loading sessions…"],
  loadingRecords: ["正在读取记录…", "Loading records…"],
  noMatches: ["没有匹配的会话", "No matching sessions"],
  noSessions: ["暂无会话", "No sessions"],
  disconnected: ["连接已断开，请确认本地查看器仍在运行。", "Connection lost. Check that the local viewer is running."],
  readFailed: ["读取会话失败", "Could not read the session."],
  sessionError: ["无法查看此会话", "Cannot open this session"],
  catalogError: ["无法读取会话列表", "Cannot load sessions"],
  empty: ["暂未发现会话", "No sessions found"],
  emptyHelp: ["保存 Agent Oxide 会话后点击刷新，或启动时指定会话目录、JSONL 文件或 SQLite 数据库。",
    "Save an Agent Oxide session and click Refresh, or start the viewer with a session directory, JSONL file or SQLite database."],
};

function t(key, ...args) {
  const value = messages[key][root.lang === "zh-CN" ? 0 : 1];
  return typeof value === "function" ? value(...args) : value;
}

// A label is evaluated when attached and again on a language change. Plain
// strings are never interpreted as keys, even if they match a label exactly.
const label = (key, ...args) => () => t(key, ...args);
const bindings = new WeakMap();
function bind(node, property, value) {
  const properties = bindings.get(node);
  if (typeof value === "function") {
    if (properties) properties[property] = value;
    else bindings.set(node, {[property]: value});
    node[property] = value();
  } else {
    if (properties) delete properties[property];
    node[property] = value;
  }
}

// Visit only live DOM nodes. Discarded sessions are free to be collected,
// and open disclosures, scroll containers and the inspector stay in place.
function translatePage() {
  const walker = document.createTreeWalker(document, NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT);
  while (walker.nextNode()) {
    const node = walker.currentNode;
    const properties = bindings.get(node);
    if (!properties) continue;
    for (const [property, read] of Object.entries(properties)) node[property] = read();
  }
}
