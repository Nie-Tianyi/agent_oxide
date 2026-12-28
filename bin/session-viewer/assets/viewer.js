"use strict";

// All icons are bundled. Session text is added through text nodes, except
// for the server's filtered Markdown blocks.
const paths = {
  panel: "M4 4h16a1 1 0 0 1 1 1v14a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V5a1 1 0 0 1 1-1M9 4v16",
  search: "M18 10.5a7.5 7.5 0 1 1-15 0 7.5 7.5 0 0 1 15 0ZM16 16l5 5",
  chat: "M21 15a3 3 0 0 1-3 3H9l-6 3V6a3 3 0 0 1 3-3h12a3 3 0 0 1 3 3Z M8 9h8M8 13h5",
  tree: "M4 3h6v6H4zM7 9v8h7M14 14h6v6h-6zM14 4h6v6h-6zM10 7h4",
  refresh: "M21 4v6h-6M3 20v-6h6M20 9a8.5 8.5 0 0 0-15-2M4 15a8.5 8.5 0 0 0 15 2",
  database: "M4 6a8 3 0 1 0 16 0 8 3 0 1 0-16 0ZM4 6v12a8 3 0 0 0 16 0V6M4 12a8 3 0 0 0 16 0",
  lock: "M5 11h14v10H5zM8 11V7a4 4 0 0 1 8 0v4M12 15v2",
  copy: "M9 9h11v12H9zM15 6V3H4v12h2",
  user: "M16 7a4 4 0 1 1-8 0 4 4 0 1 1 8 0ZM4 21a8 7 0 0 1 16 0",
  agent: "m12 2 2.5 7.5L22 12l-7.5 2.5L12 22l-2.5-7.5L2 12l7.5-2.5z",
  settings: "M4 7h5m5 0h6M4 17h9m5 0h2M14 7a2.5 2.5 0 1 0-5 0 2.5 2.5 0 0 0 5 0ZM18 17a2.5 2.5 0 1 0-5 0 2.5 2.5 0 0 0 5 0Z",
  thought: "M9 18h6m-5 3h4M9 15c0-2-4-3-4-7a7 6 0 0 1 14 0c0 4-4 5-4 7",
  chevron: "m9 6 6 6-6 6",
  arrow: "M4 12h16m-6-6 6 6-6 6",
  succeeded: "m5 12 5 5L20 7",
  failed: "M6 6l12 12M6 18 18 6",
  x: "M6 6l12 12M6 18 18 6",
  unfinished: "M12 6v6l4 2M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0Z",
  cancelled: "M5 5l14 14M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0Z",
  rejected: "M7 12h10M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0Z",
  tool: "M15 4a6 6 0 0 0-7 7l-6 6 5 5 6-6a6 6 0 0 0 7-8l-4 4-4-4z",
  tokens: "M3 7l9-5 9 5-9 5zM3 12l9 5 9-5M3 17l9 5 9-5",
  file: "M5 3h9l5 5v13H5zM14 3v6h5M9 13h6M9 17h4",
  image: "M3 4h18v16H3zM3 17l6-6 5 5 3-3 4 4M16 8h.1",
};
const $ = id => document.getElementById(id);
function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const path = document.createElementNS(svg.namespaceURI, "path");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("aria-hidden", "true");
  path.setAttribute("d", paths[name]);
  svg.append(path);
  return svg;
}
document.querySelectorAll("[data-icon]").forEach(node => node.prepend(icon(node.dataset.icon)));

function el(tag, className, ...children) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  element.append(...children.filter(child => child != null));
  return element;
}
const span = (cls, ...children) => el("span", cls, ...children);
const div = (cls, ...children) => el("div", cls, ...children);
function button(cls, title, action, ...children) {
  const node = el("button", cls, ...children);
  node.title = title;
  node.setAttribute("aria-label", title);
  node.onclick = action;
  return node;
}
function disclosure(cls, label, createBody) {
  const details = el("details", cls, el("summary", "", icon("chevron"), label));
  // Delay large outputs, image decoding and reasoning until explicitly opened.
  details.addEventListener("toggle", () => {
    if (details.open && details.childElementCount === 1) details.append(createBody());
  });
  return details;
}

let noticeTimer;
function notify(text) {
  clearTimeout(noticeTimer);
  $("notice").textContent = text;
  $("notice").hidden = false;
  noticeTimer = setTimeout(() => $("notice").hidden = true, 2200);
}
async function copy(text) {
  try {
    await navigator.clipboard.writeText(text);
    notify("已复制");
  } catch {
    notify("浏览器未允许复制，请手动选择文本");
  }
}
const copyButton = text => button("icon-button copy", "复制", () => copy(text), icon("copy"));
const format = number => number?.toLocaleString("zh-CN") ?? "未知";
const displayId = id => id.slice(0, 8) + "…" + id.slice(-4);
const statusNames = {succeeded:"成功", failed:"失败", rejected:"已拒绝", unfinished:"未完成", cancelled:"已取消"};
const roleNames = {user:"你", assistant:"Agent", tool:"工具", system:"系统提示词"};
const failureNames = {request:"请求失败", stream:"流式响应失败", validation:"响应校验失败", cancelled:"已取消"};
const opNames = {insert:"插入", replace:"替换", remove:"移除", remove_many:"批量移除", clear:"清空", move:"移动"};
function status(state = "unfinished") {
  return span("status " + state, icon(state), statusNames[state]);
}
function time(duration) {
  if (!duration) return "—";
  const ms = duration.secs * 1000 + duration.nanos / 1e6;
  if (ms >= 1000) return (ms / 1000).toFixed(2) + " s";
  return ms > 0 && ms < 1 ? "<1 ms" : Math.round(ms) + " ms";
}
function tokens(totals) {
  if (!totals.missing) return format(totals.total);
  return totals.total ? format(totals.total) + " + 未知" : "未知";
}
function pretty(text) {
  if (!text || !/^\s*[\[{]/.test(text)) return text;
  // Large integer identifiers must stay exact, including in a formatted preview.
  try {
    const value = JSON.parse(text, (_, field) => {
      if (typeof field === "number" && (!Number.isFinite(field) ||
          (Number.isInteger(field) && !Number.isSafeInteger(field)))) throw new RangeError();
      return field;
    });
    return JSON.stringify(value, null, 2);
  }
  catch { return text; }
}
function literal(raw) {
  const large = raw.length > 1600;
  const pre = el("pre", "literal", large ? raw.slice(0,1600) + "…" : pretty(raw));
  const area = div("code", pre, copyButton(raw));
  if (large) {
    const expand = button("text-button expand", "展开或收起全文", () => {
      const show = !area.classList.toggle("short");
      pre.textContent = show ? pretty(raw) : raw.slice(0,1600) + "…";
      expand.textContent = show ? "收起全文" : "展开全文";
    }, "展开全文");
    area.classList.add("short");
    area.append(expand);
  }
  return area;
}
function blockView(block) {
  if (block.image === "inline") {
    return disclosure("fold", span("", icon("image"), "查看内联图片"), () => {
      const image = el("img");
      image.alt = "内联图片";
      if (/^data:image\/(png|jpeg|gif|webp);base64,/.test(block.data)) image.src = block.data;
      return image;
    });
  }
  if (block.image) return div("muted attachment", icon("image"), block.image === "file" ? "文件引用" : "外部图片 · 未加载");
  if (!block.html) return block.text ? literal(block.text) : null;
  const body = div("markdown");
  body.innerHTML = block.html;
  body.querySelectorAll("pre").forEach(pre => {
    const wrapper = div("code");
    pre.replaceWith(wrapper);
    wrapper.append(pre, copyButton(pre.textContent));
  });
  body.querySelectorAll("table").forEach(table => {
    const wrapper = div("table");
    table.replaceWith(wrapper);
    wrapper.append(table);
  });
  return body;
}
function messageBody(message) {
  const body = div("body");
  if (message.reasoning) body.append(disclosure("fold", span("", icon("thought"), "思考过程"), () => literal(message.reasoning)));
  for (const block of message.blocks) {
    const node = blockView(block);
    if (node) body.append(node);
  }
  if (message.calls) body.append(literal(JSON.stringify(message.calls, null, 2)));
  return body;
}
function transcript(message, label, model) {
  const user = message.role === "user";
  const text = message.blocks.map(block => block.text ?? "[图片]").join("");
  const head = div("author", span("avatar", icon(user ? "user" : "agent")),
    el("strong", "", label || message.name || roleNames[message.role]),
    model ? span("model", model) : null, text ? copyButton(text) : null);
  return div("message " + message.role, head, messageBody(message));
}
function fieldList(pairs) {
  const list = el("dl");
  for (const [name, value] of pairs) {
    if (value != null) list.append(el("dt","",name), el("dd","",value));
  }
  return list;
}
const heading = text => el("h3", "section-title", text);
function toolDetails(call, committed, masked) {
  const execution = call.execution;
  const details = div("tool-details", fieldList([
    ["调用 ID", call.id], ["状态", status(call.status)], ["批准执行", call.intent ? "#" + call.intent : "未记录"],
    ["执行耗时", time(execution?.elapsed)], ["结果序号", call.seq], ["工具组提交", committed ? "#" + committed : "未提交"],
  ]));
  if (execution?.interventions?.length) {
    details.append(heading("审批与交互"), literal(JSON.stringify(execution.interventions, null, 2)));
  }
  const child = execution?.child;
  if (child) details.append(heading("子任务"), fieldList([
    ["Run ID", child.run_id], ["状态", status(child.succeeded ? "succeeded" : "failed")],
    ["步骤", child.steps], ["模型尝试", child.attempts], ["Token", tokens(child.tokens)],
  ]));
  details.append(heading("输入参数"), masked ? "已脱敏" : literal(call.args), heading("输出结果"),
    call.result ? messageBody(call.result) : "尚无结果");
  return details;
}
function toolGroup(model) {
  const group = div("tools");
  for (const call of model.tools) {
    const masked = snapshot.origin === "masked";
    const row = span("tool-summary", status(call.status), el("code","",call.name),
      span("arg", masked ? "已脱敏" : call.args.slice(0, 120)), span("time", time(call.execution?.elapsed)));
    group.append(disclosure("tool", row, () => toolDetails(call, model.committed, masked)));
  }
  return group;
}
function editDetails(edit) {
  const area = div("changes", fieldList([["来源",edit.origin],["编辑前版本",edit.version],["记录序号",edit.seq]]));
  for (const {op,message,...metadata} of edit.changes) {
    area.append(heading(opNames[op]));
    if (Object.keys(metadata).length) area.append(literal(JSON.stringify(metadata,null,2)));
    if (message) area.append(messageBody(message));
  }
  return area;
}
function editRow(edit) {
  return disclosure("fold edit", span("", icon("settings"), "上下文编辑 · " + edit.origin + " · " + edit.changes.length + " 项"), () => editDetails(edit));
}
function metrics(run) {
  return div("metrics", span("", icon("tree"), run.steps + " 步"),
    span("", icon("tool"), run.tool_calls + " 次工具执行"),
    span("", icon("tokens"), tokens(run.tokens) + " Token"));
}
function conversation(run, number) {
  const section = el("article","turn");
  section.append(div("run-label", "第 " + number + " 轮", status(run.status)));
  let agentBlock;
  for (const node of run.nodes) {
    if (node.kind === "input") {
      section.append(transcript(node.message, node.hint ? "补充提示" : null));
      agentBlock = null;
    }
    if (node.kind === "edit") {
      section.append(editRow(node));
      agentBlock = null;
    }
    if (node.kind !== "model") continue;
    if (node.failure) {
      section.append(button("failure", "定位失败的调用", () => switchTab("trace", run.id, node.seq),
        status(node.failure.stage === "cancelled" ? "cancelled" : "failed"),
        failureNames[node.failure.stage] + " · 第 " + node.attempt + " 次尝试", icon("arrow")));
      agentBlock = null;
    } else if (node.response) {
      if (!agentBlock || agentBlock.dataset.model !== node.model) {
        agentBlock = transcript(node.response, "Agent", node.model);
        agentBlock.dataset.model = node.model;
        section.append(agentBlock);
      } else {
        agentBlock.append(messageBody(node.response));
        const text = node.response.blocks.map(block => block.text).join("");
        if (text) {
          const head = agentBlock.querySelector(".author");
          head.querySelector(".copy")?.remove();
          head.append(copyButton(text));
        }
      }
      if (node.tools.length) agentBlock.append(toolGroup(node));
    }
  }
  section.append(div("turn-end",metrics(run),button("text-button","查看本轮执行轨迹",
    () => switchTab("trace",run.id), "查看轨迹",icon("arrow"))));
  return section;
}

function usageFields(usage) {
  return [["输入 Token",format(usage?.prompt_tokens)],["输出 Token",format(usage?.completion_tokens)],["合计 Token",format(usage?.total_tokens)]];
}
function modelDetails(node) {
  const failure = node.failure;
  const area = div("model-details",fieldList([
    ["模型",node.model],["调用序号",node.seq],["响应序号",node.end],["步骤",node.step],["尝试",node.attempt],
    ["上下文版本",node.context_version],["消息数量",node.context_len],["工具定义",node.tool_count],
    ["推理强度",node.effort],["生成上限",node.limit],["流式响应",node.streaming ? "是" : "否"],
    ["耗时",time(failure?.elapsed ?? node.elapsed)],["结束原因",failure?.reason ?? node.reason],
    ["失败阶段",failure?.stage],["计划退避",failure?.backoff ? time(failure.backoff) : null],
    ...usageFields(failure?.usage ?? node.usage),
  ]));
  if (node.response) area.append(heading("模型回复"), messageBody(node.response));
  if (node.tools.length) area.append(toolGroup(node));
  return area;
}
function runDetails(run) {
  const area = div("",fieldList([
    ["Run ID",run.id],["状态",status(run.status)],["步骤",run.steps],["模型尝试",run.attempts],
    ["实际重试",run.retries],["请求工具",run.requests],["已执行",run.tool_calls],["已拒绝",run.rejected],
    ["模型累计耗时",time(run.model_time)],["工具累计耗时",time(run.tool_time)],
  ]));
  for (const [title,usage] of [["主模型",run.direct],["辅助模型",run.auxiliary],["子任务",run.children]]) {
    area.append(heading(title),fieldList([
      ["已知输入",format(usage.prompt)],["已知输出",format(usage.completion)],
      ["缺失用量",usage.missing + " 次"],["合计 Token",tokens(usage)],
    ]));
  }
  return area;
}
function closeDetails() {
  $("inspector").hidden = true;
  $("details").replaceChildren();
  document.querySelector(".selected-node")?.classList.remove("selected-node");
}
function showDetails(row, title, body) {
  closeDetails();
  row.classList.add("selected-node");
  $("detail-title").textContent = title;
  $("details").append(body);
  $("details").scrollTop = 0;
  $("inspector").hidden = false;
  row.scrollIntoView({block:"nearest"});
}
function traceRow(type, title, state, elapsed, detail, createBody) {
  const row = button("trace-row", type + " · " + title,
    () => showDetails(row, type + " · " + title, createBody()),
    span("kind",type), span("node-title",title), span("extra",detail), state ? status(state) : null,
    span("time",elapsed ? time(elapsed) : ""),icon("chevron"));
  return row;
}
function trace(run, number) {
  const section = el("article","run");
  const header = button("run-head", "查看第 " + number + " 轮统计",
    () => showDetails(header,"Run #" + number, runDetails(run)),
    el("strong","","Run #" + number),status(run.status), span("model",displayId(run.id)), icon("chevron"));
  const info = metrics(run);
  info.append(span("",icon("refresh"),run.attempts + " 次尝试 · " + run.retries + " 次重试"));
  section.append(header, info);
  let rows = div("rows");
  section.append(rows);
  for (const node of run.nodes) {
    if (node.kind === "step") {
      rows = div("rows");
      const step = el("details","step",el("summary","",icon("chevron"),"Step " + node.step),rows);
      step.open = true;
      section.append(step);
    } else if (node.kind === "model") {
      const fail = node.failure;
      const state = fail ? (fail.stage === "cancelled" ? "cancelled" : "failed") : node.response ? "succeeded" : "unfinished";
      const info = fail ? failureNames[fail.stage] : node.response ? format(node.usage?.total_tokens) + " Token" : "无响应记录";
      const row = traceRow("LLM",node.model,state,fail?.elapsed ?? node.elapsed,
        "尝试 " + node.attempt + " · " + info, () => modelDetails(node));
      row.dataset.seq = node.seq;
      rows.append(row);
      // Trace follows completion sequence. Conversation retains request order.
      const ordered = [...node.tools].sort((a,b) => (a.seq ?? Infinity) - (b.seq ?? Infinity));
      for (const call of ordered) {
        rows.append(traceRow("Tool",call.name,call.status || "unfinished",call.execution?.elapsed,
          call.seq ? "#" + call.seq : "缺少结果",() => toolDetails(call,node.committed,snapshot.origin === "masked")));
      }
    } else if (node.kind === "input") {
      const title = node.message.blocks.map(block => block.text ?? "[图片]").join("").slice(0,90);
      rows.append(traceRow(node.hint ? "Hint" : "Input",title,null,null,"#" + node.seq,() => messageBody(node.message)));
    } else if (node.kind === "edit") {
      rows.append(traceRow("Edit",node.origin,null,null,node.changes.length + " 项", () => editDetails(node)));
    } else if (node.kind === "aux") {
      const call = node.call;
      rows.append(traceRow("Hook",call.purpose,call.failed ? "failed" : "succeeded",call.elapsed,call.model,
        () => fieldList([["模型",call.model],["用途",call.purpose],["耗时",time(call.elapsed)],
          ["结束原因",call.reason],...usageFields(call.usage)])));
    }
  }
  section.append(button("text-button back", "返回本轮对话",() => switchTab("chat",run.id),icon("chat"),"查看对话"));
  return section;
}

// Both views consume one immutable response. No fresh history is requested
// when changing tabs, even if SQLite is being appended to in the meantime.
let snapshot;
let current;
let mode = "chat";
let sessions = [];
let loadingCatalog = false;
let sessionRequest;
const narrow = matchMedia("(max-width: 800px)");
function sidebar(open) {
  document.body.classList.toggle("show-nav", open);
  document.body.classList.toggle("hide-nav", !open);
}
function empty(title, description, symbol = "file") {
  return div("empty",span("",icon(symbol)),el("h2","",title),el("p","",description));
}
function visibleRun() {
  if (!$("scroll").scrollTop) return undefined;
  const top = $("scroll").getBoundingClientRect().top;
  return [...document.querySelectorAll("article[data-run]")].find(node => node.getBoundingClientRect().bottom > top + 30)?.dataset.run;
}
function switchTab(next, id = visibleRun(), seq) {
  if (mode === next && seq == null) return;
  mode = next;
  render(id,seq);
}
function render(id, seq) {
  closeDetails();
  for (const tab of ["chat","trace"]) $(tab).setAttribute("aria-pressed",String(mode === tab));
  if (!snapshot) return;
  const page = document.createDocumentFragment();
  if (snapshot.initial.length) {
    page.append(disclosure("fold seed",span("",icon("settings"),"初始上下文",span("count",snapshot.initial.length)),
      () => div("initial",...snapshot.initial.map(message => div("",heading(roleNames[message.role]),messageBody(message))))));
  }
  let number = 0;
  let target;
  for (const entry of snapshot.entries) {
    if (entry.kind === "edit") {
      page.append(editRow(entry));
      continue;
    }
    const article = (mode === "chat" ? conversation : trace)(entry,++number);
    article.dataset.run = entry.id;
    page.append(article);
    if (entry.id === id) target = article;
  }
  if (!number && !snapshot.entries.length) page.append(empty("暂无运行记录","此会话还没有保存模型调用。"));
  $("summary").textContent = number + " 轮 · " + format(snapshot.through) + " 条记录";
  $("content").replaceChildren(page);
  $("scroll").scrollTop = 0;
  target?.scrollIntoView({block:"start"});
  if (seq != null) target?.querySelector('[data-seq="' + seq + '"]')?.click();
}
function titleFor(entry) {
  if (entry.origin === "masked") return "已脱敏会话";
  return entry.title?.trim() || "未命名会话";
}
function list() {
  const query = $("search").value.trim().toLowerCase();
  const matches = sessions.filter(item => (titleFor(item) + " " + item.id).toLowerCase().includes(query));
  $("count").textContent = matches.length;
  const entries = matches.map(item => {
    const label = titleFor(item);
    const row = button("session",label + " · " + item.id,() => {
      if (narrow.matches) sidebar(false);
      select(item);
    }, icon(item.error ? "unfinished" : "chat"),
      span("caption",span("label",label),span(item.error ? "warning" : "uuid", item.error || displayId(item.id))));
    if (item.id === current?.id) row.setAttribute("aria-current","true");
    return row;
  });
  if (loadingCatalog) entries.push(div("hint","正在读取会话…"));
  else if (!entries.length) entries.push(div("hint",query ? "没有匹配的会话" : "暂无会话"));
  $("sessions").replaceChildren(...entries);
}
async function get(path, signal) {
  let response;
  try {
    response = await fetch("/api/sessions" + path,{headers:{"X-Oxide-Viewer":"1"},signal,cache:"no-store"});
  } catch (error) {
    if (signal?.aborted) throw error;
    throw new Error("连接已断开，请确认本地查看器仍在运行。");
  }
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "读取会话失败");
  return result;
}
async function select(item, anchor) {
  sessionRequest?.abort();
  const request = sessionRequest = new AbortController();
  current = item;
  snapshot = null;
  closeDetails();
  list();
  $("title").textContent = titleFor(item);
  $("identity").hidden = false;
  $("identity").replaceChildren(displayId(item.id),icon("copy"));
  $("identity").onclick = () => copy(item.id);
  $("masked").hidden = item.origin !== "masked";
  $("summary").textContent = "";
  $("content").replaceChildren(div("hint","正在读取记录…"));
  try {
    const data = await get("/" + encodeURIComponent(item.id),request.signal);
    if (request.signal.aborted) return;
    snapshot = data;
    Object.assign(item, {title:data.title,origin:data.origin,error:null});
    $("title").textContent = titleFor(item);
    $("masked").hidden = data.origin !== "masked";
    list();
    render(anchor);
  } catch (error) {
    if (!request.signal.aborted) $("content").replaceChildren(empty("无法查看此会话",error.message,"unfinished"));
  }
}
async function refresh() {
  if (loadingCatalog) return;
  const previous = current;
  const anchor = visibleRun();
  loadingCatalog = true;
  $("refresh").disabled = true;
  sessions = [];
  list();
  let next;
  try {
    do {
      const page = await get(next ? "?after=" + encodeURIComponent(next) : "");
      $("format").textContent = page.format;
      sessions.push(...page.sessions);
      next = page.next;
      list();
    } while (next);
    // A deliberate selection during paging takes precedence over auto-selection.
    if (current !== previous) return;
    const item = sessions.find(row => row.id === previous?.id) || sessions.find(row => !row.error) || sessions[0];
    if (item) {
      await select(item,anchor);
      $("sessions").querySelector("[aria-current]")?.scrollIntoView({block:"nearest"});
    } else {
      sessionRequest?.abort();
      closeDetails();
      current = snapshot = null;
      $("title").textContent = "会话查看器";
      $("identity").hidden = $("masked").hidden = true;
      $("summary").textContent = "";
      $("content").replaceChildren(empty("暂未发现会话","保存 Agent Oxide 会话后点击刷新，或启动时指定会话目录、JSONL 文件或 SQLite 数据库。","database"));
    }
  } catch (error) {
    if (snapshot) notify(error.message);
    else $("content").replaceChildren(empty("无法读取会话列表",error.message,"unfinished"));
  } finally {
    loadingCatalog = false;
    $("refresh").disabled = false;
    list();
  }
}
$("refresh").onclick = refresh;
$("search").oninput = list;
$("close-detail").onclick = closeDetails;
$("nav").onclick = () => sidebar(!$("sidebar").getClientRects().length);
$("close-nav").onclick = $("shade").onclick = () => sidebar(false);
$("chat").onclick = () => switchTab("chat");
$("trace").onclick = () => switchTab("trace");
narrow.onchange = () => document.body.classList.remove("hide-nav","show-nav");
document.addEventListener("keydown", event => {
  if (event.key === "Escape") {
    closeDetails();
    if (narrow.matches) sidebar(false);
  }
  if (event.key === "/" && document.activeElement !== $("search") && !event.ctrlKey && !event.metaKey) {
    event.preventDefault();
    sidebar(true);
    $("search").focus();
  }
});
refresh();
