"use strict";

// All icons are bundled. Session text is added through text nodes, except
// for the server's filtered Markdown blocks.
const paths = {
  language: "M2 5h12M8 2v3M12 5C11 11 8 15 3 18M5 9c1 3 3 5 6 7M13 21l4.5-12L22 21M14.5 17h6",
  system: "M4 4h16a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2ZM12 17v4M8 21h8",
  light: "M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0ZM12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5",
  dark: "M21 13A9 9 0 1 1 11 3a7 7 0 0 0 10 10Z",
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
for (const [attribute, property] of Object.entries({
  label: "textContent", title: "title", aria: "ariaLabel", placeholder: "placeholder",
})) {
  for (const node of document.querySelectorAll("[data-" + attribute + "]")) {
    bind(node, property, label(node.dataset[attribute]));
  }
}

function updatePreferences() {
  for (const [id, value] of [["language", root.lang], ["theme", theme]]) {
    const trigger = $(id);
    trigger.value = value;
    for (const option of $(id + "-menu").children) {
      const selected = option.value === value;
      option.setAttribute("aria-checked", String(selected));
      if (selected) {
        $(id + "-name").textContent = option.textContent;
        // The visible name collapses to an icon in narrow windows.
        trigger.ariaLabel = t(id) + " · " + option.textContent;
      }
    }
  }
  $("theme-icon").replaceChildren(icon(theme));
}

// Only one preference menu is open at a time. Moving focus through its
// choices previews nothing until the user activates a button.
let openPreference;
function closePreference(restoreFocus) {
  if (!openPreference) return;
  const trigger = openPreference;
  openPreference = null;
  $(trigger.id + "-menu").hidden = true;
  trigger.setAttribute("aria-expanded", "false");
  if (restoreFocus) trigger.focus();
}
function dismissOutside(event) {
  if (openPreference && !openPreference.parentElement.contains(event.target)) closePreference(false);
}
document.addEventListener("pointerdown", dismissOutside);
document.addEventListener("focusin", dismissOutside);

function setupPreference(id, choose) {
  const trigger = $(id);
  const menu = $(id + "-menu");
  const options = [...menu.children];
  function open(option) {
    closePreference(false);
    openPreference = trigger;
    trigger.setAttribute("aria-expanded", "true");
    menu.hidden = false;
    option.focus();
  }
  trigger.onclick = () => {
    if (menu.hidden) open(menu.querySelector('[aria-checked="true"]'));
    else closePreference(true);
  };
  trigger.onkeydown = event => {
    if (event.key !== "ArrowDown" && event.key !== "ArrowUp") return;
    event.preventDefault();
    open(event.key === "ArrowDown" ? options[0] : options.at(-1));
  };
  menu.onkeydown = event => {
    const index = options.indexOf(event.target);
    let next;
    switch (event.key) {
      case "ArrowDown": next = (index + 1) % options.length; break;
      case "ArrowUp": next = (index + options.length - 1) % options.length; break;
      case "Home": next = 0; break;
      case "End": next = options.length - 1; break;
      // Let the browser continue tabbing from the trigger in either direction.
      case "Tab": closePreference(true); return;
      default: return;
    }
    event.preventDefault();
    options[next].focus();
  };
  for (const option of options) {
    const check = icon("succeeded");
    check.classList.add("check");
    option.append(check);
    option.onclick = () => {
      closePreference(true);
      if (trigger.value === option.value) return;
      choose(option.value);
      savePreference(id, option.value);
      updatePreferences();
    };
  }
}
setupPreference("language", value => {
  root.lang = value;
  translatePage();
  // Localized fallback titles participate in search as well as display.
  list();
});
setupPreference("theme", value => {
  theme = value;
  applyTheme();
});
updatePreferences();

function el(tag, className, ...children) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  for (const child of children) {
    if (typeof child === "function") {
      const text = document.createTextNode("");
      bind(text, "nodeValue", child);
      element.append(text);
    } else if (child != null) element.append(child);
  }
  return element;
}
const span = (cls, ...children) => el("span", cls, ...children);
const div = (cls, ...children) => el("div", cls, ...children);
function button(cls, title, action, ...children) {
  const node = el("button", cls, ...children);
  bind(node, "title", title);
  bind(node, "ariaLabel", title);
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
  bind($("notice"), "textContent", text);
  $("notice").hidden = false;
  noticeTimer = setTimeout(() => $("notice").hidden = true, 2200);
}
async function copy(text) {
  try {
    await navigator.clipboard.writeText(text);
    notify(label("copied"));
  } catch {
    notify(label("copyDenied"));
  }
}
const copyButton = text => button("icon-button copy", label("copy"),
  () => copy(typeof text === "function" ? text() : text), icon("copy"));
const displayId = id => id.slice(0, 8) + "…" + id.slice(-4);
const joined = (...parts) => () => parts.map(part => typeof part === "function" ? part() : part).join(" · ");
// Provider-defined finish reasons must remain visible verbatim.
function enumLabel(prefix, value) {
  const key = prefix + "_" + value;
  return Object.hasOwn(messages, key) ? label(key) : value;
}
function status(state = "unfinished") {
  return span("status " + state, icon(state), label(state));
}
function time(duration) {
  if (!duration) return "—";
  const ms = duration.secs * 1000 + duration.nanos / 1e6;
  if (ms >= 1000) return (ms / 1000).toFixed(2) + " s";
  return ms > 0 && ms < 1 ? "<1 ms" : Math.round(ms) + " ms";
}
function tokens(totals) {
  if (!totals.missing) return format(totals.total);
  return totals.total ? format(totals.total) + " + " + t("unknown") : t("unknown");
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
    const expand = el("button", "text-button expand");
    bind(expand, "textContent", label("expand"));
    expand.onclick = () => {
      const show = !area.classList.toggle("short");
      pre.textContent = show ? pretty(raw) : raw.slice(0,1600) + "…";
      bind(expand, "textContent", label(show ? "collapse" : "expand"));
    };
    area.classList.add("short");
    area.append(expand);
  }
  return area;
}
function blockView(block) {
  if (block.image === "inline") {
    return disclosure("fold", span("", icon("image"), label("viewImage")), () => {
      const image = el("img");
      bind(image, "alt", label("inlineImage"));
      if (/^data:image\/(png|jpeg|gif|webp);base64,/.test(block.data)) image.src = block.data;
      return image;
    });
  }
  if (block.image) return div("muted attachment", icon("image"), label(block.image === "file" ? "fileImage" : "remoteImage"));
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
  if (message.reasoning) body.append(disclosure("fold", span("", icon("thought"), label("reasoning")), () => literal(message.reasoning)));
  for (const block of message.blocks) {
    const node = blockView(block);
    if (node) body.append(node);
  }
  if (message.calls) body.append(literal(JSON.stringify(message.calls, null, 2)));
  return body;
}
function messageText(message) {
  return message.blocks.map(block => block.text ?? t("image")).join("");
}
function transcript(message, author, model) {
  const user = message.role === "user";
  const head = div("author", span("avatar", icon(user ? "user" : "agent")),
    el("strong", "", author || message.name || label("role_" + message.role)),
    model ? span("model", model) : null, messageText(message) ? copyButton(() => messageText(message)) : null);
  return div("message " + message.role, head, messageBody(message));
}
function fieldList(pairs) {
  const list = el("dl");
  for (const [name, value] of pairs) {
    if (value != null) list.append(el("dt","",label(name)), el("dd","",value));
  }
  return list;
}
const heading = key => el("h3", "section-title", label(key));
function toolDetails(call, committed, masked) {
  const execution = call.execution;
  const details = div("tool-details", fieldList([
    ["callId", call.id], ["status", status(call.status)], ["intent", call.intent ? "#" + call.intent : label("unrecorded")],
    ["executionTime", time(execution?.elapsed)], ["resultSeq", call.seq], ["commit", committed ? "#" + committed : label("uncommitted")],
  ]));
  if (execution?.interventions?.length) {
    details.append(heading("interventions"), literal(JSON.stringify(execution.interventions, null, 2)));
  }
  const child = execution?.child;
  if (child) details.append(heading("child"), fieldList([
    ["runId", child.run_id], ["status", status(child.succeeded ? "succeeded" : "failed")],
    ["steps", child.steps], ["attempts", child.attempts], ["tokens", () => tokens(child.tokens)],
  ]));
  details.append(heading("args"), masked ? span("", label("masked")) : literal(call.args), heading("output"),
    call.result ? messageBody(call.result) : span("", label("noResult")));
  return details;
}
function toolGroup(model) {
  const group = div("tools");
  for (const call of model.tools) {
    const masked = snapshot.origin === "masked";
    const row = span("tool-summary", status(call.status), el("code","",call.name),
      span("arg", masked ? label("masked") : call.args.slice(0, 120)), span("time", time(call.execution?.elapsed)));
    group.append(disclosure("tool", row, () => toolDetails(call, model.committed, masked)));
  }
  return group;
}
function editDetails(edit) {
  const area = div("changes", fieldList([["origin",edit.origin],["version",edit.version],["sequence",edit.seq]]));
  for (const {op,message,...metadata} of edit.changes) {
    area.append(heading(op));
    if (Object.keys(metadata).length) area.append(literal(JSON.stringify(metadata,null,2)));
    if (message) area.append(messageBody(message));
  }
  return area;
}
function editRow(edit) {
  return disclosure("fold edit", span("", icon("settings"),
    joined(label("contextEdit"), edit.origin, label("changes", edit.changes.length))), () => editDetails(edit));
}
function metrics(run) {
  return div("metrics", span("", icon("tree"), label("stepCount", run.steps)),
    span("", icon("tool"), label("toolCount", run.tool_calls)),
    span("", icon("tokens"), () => t("tokenCount", tokens(run.tokens))));
}
function conversation(run, number) {
  const section = el("article","turn");
  section.append(div("run-label", label("run", number), status(run.status)));
  let agentBlock;
  for (const node of run.nodes) {
    if (node.kind === "input") {
      section.append(transcript(node.message, node.hint ? label("hint") : null));
      agentBlock = null;
    }
    if (node.kind === "edit") {
      section.append(editRow(node));
      agentBlock = null;
    }
    if (node.kind !== "model") continue;
    if (node.failure) {
      section.append(button("failure", label("locateFailure"), () => switchTab("trace", run.id, node.seq),
        status(node.failure.stage === "cancelled" ? "cancelled" : "failed"),
        joined(label(node.failure.stage), label("attempt", node.attempt)), icon("arrow")));
      agentBlock = null;
    } else if (node.response) {
      if (!agentBlock || agentBlock.dataset.model !== node.model) {
        agentBlock = transcript(node.response, label("role_assistant"), node.model);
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
  section.append(div("turn-end",metrics(run),button("text-button",label("viewTrace"),
    () => switchTab("trace",run.id), label("viewTrace"),icon("arrow"))));
  return section;
}

function usageFields(usage) {
  const count = n => n == null ? label("unknown") : () => format(n);
  return [["prompt", count(usage?.prompt_tokens)], ["completion", count(usage?.completion_tokens)], ["total", count(usage?.total_tokens)]];
}
function modelDetails(node) {
  const failure = node.failure;
  const area = div("model-details",fieldList([
    ["model",node.model],["callSeq",node.seq],["responseSeq",node.end],["stepNumber",node.step],["attemptNumber",node.attempt],
    ["contextVersion",node.context_version],["messageCount",node.context_len],["toolDefinitions",node.tool_count],
    ["effort",enumLabel("effort",node.effort)],["limit",node.limit],["streaming",label(node.streaming ? "yes" : "no")],
    ["elapsed",time(failure?.elapsed ?? node.elapsed)],["reason",enumLabel("reason",failure?.reason ?? node.reason)],
    ["failureStage",failure ? label(failure.stage) : null],["backoff",failure?.backoff ? time(failure.backoff) : null],
    ...usageFields(failure?.usage ?? node.usage),
  ]));
  if (node.response) area.append(heading("response"), messageBody(node.response));
  if (node.tools.length) area.append(toolGroup(node));
  return area;
}
function runDetails(run) {
  const area = div("",fieldList([
    ["runId",run.id],["status",status(run.status)],["steps",run.steps],["attempts",run.attempts],
    ["retries",run.retries],["requests",run.requests],["executed",run.tool_calls],["rejected",run.rejected],
    ["modelTime",time(run.model_time)],["toolTime",time(run.tool_time)],
  ]));
  for (const key of ["direct", "auxiliary", "children"]) {
    const usage = run[key];
    area.append(heading(key),fieldList([
      ["knownInput",() => format(usage.prompt)],["knownOutput",() => format(usage.completion)],
      ["missingUsage",label("missingCount",usage.missing)],["total",() => tokens(usage)],
    ]));
  }
  return area;
}
function closeDetails() {
  $("inspector").hidden = true;
  bind($("detail-title"), "textContent", "");
  $("details").replaceChildren();
  document.querySelector(".selected-node")?.classList.remove("selected-node");
}
function showDetails(row, title, body) {
  closeDetails();
  row.classList.add("selected-node");
  bind($("detail-title"), "textContent", title);
  $("details").append(body);
  $("details").scrollTop = 0;
  $("inspector").hidden = false;
  row.scrollIntoView({block:"nearest"});
}
function traceRow(type, title, state, elapsed, detail, createBody) {
  const description = joined(label(type), title);
  const row = button("trace-row", description,
    () => showDetails(row, description, createBody()),
    span("kind",label(type)), span("node-title",title), span("extra",detail), state ? status(state) : null,
    span("time",elapsed ? time(elapsed) : ""),icon("chevron"));
  return row;
}
function trace(run, number) {
  const section = el("article","run");
  const header = button("run-head", label("runStats", number),
    () => showDetails(header,label("run", number), runDetails(run)),
    el("strong","",label("run", number)),status(run.status), span("model",displayId(run.id)), icon("chevron"));
  const info = metrics(run);
  info.append(span("",icon("refresh"),joined(label("attemptCount", run.attempts), label("retryCount", run.retries))));
  section.append(header, info);
  let rows = div("rows");
  section.append(rows);
  for (const node of run.nodes) {
    if (node.kind === "step") {
      rows = div("rows");
      const step = el("details","step",el("summary","",icon("chevron"),label("step", node.step)),rows);
      step.open = true;
      section.append(step);
    } else if (node.kind === "model") {
      const fail = node.failure;
      const state = fail ? (fail.stage === "cancelled" ? "cancelled" : "failed") : node.response ? "succeeded" : "unfinished";
      const info = fail ? label(fail.stage) : node.response
        ? () => t("tokenCount", node.usage ? format(node.usage.total_tokens) : t("unknown"))
        : label("noResponse");
      const row = traceRow("modelCall",node.model,state,fail?.elapsed ?? node.elapsed,
        joined(label("attempt", node.attempt), info), () => modelDetails(node));
      row.dataset.seq = node.seq;
      rows.append(row);
      // Trace follows completion sequence. Conversation retains request order.
      const ordered = [...node.tools].sort((a,b) => (a.seq ?? Infinity) - (b.seq ?? Infinity));
      for (const call of ordered) {
        rows.append(traceRow("role_tool",call.name,call.status || "unfinished",call.execution?.elapsed,
          call.seq ? "#" + call.seq : label("missingResult"),() => toolDetails(call,node.committed,snapshot.origin === "masked")));
      }
    } else if (node.kind === "input") {
      const title = () => messageText(node.message).slice(0,90);
      rows.append(traceRow(node.hint ? "hint" : "input",title,null,null,"#" + node.seq,() => messageBody(node.message)));
    } else if (node.kind === "edit") {
      rows.append(traceRow("edit",node.origin,null,null,label("changes",node.changes.length), () => editDetails(node)));
    } else if (node.kind === "aux") {
      const call = node.call;
      rows.append(traceRow("hook",call.purpose,call.failed ? "failed" : "succeeded",call.elapsed,call.model,
        () => fieldList([["model",call.model],["purpose",call.purpose],["elapsed",time(call.elapsed)],
          ["reason",enumLabel("reason",call.reason)],...usageFields(call.usage)])));
    }
  }
  section.append(button("text-button back", label("viewChat"),() => switchTab("chat",run.id),icon("chat"),label("viewChat")));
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
    page.append(disclosure("fold seed",span("",icon("settings"),label("initial"),span("count",snapshot.initial.length)),
      () => div("initial",...snapshot.initial.map(message => div("",heading("role_" + message.role),messageBody(message))))));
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
  if (!number && !snapshot.entries.length) page.append(empty(label("noRuns"),label("noCalls")));
  bind($("summary"), "textContent", label("summary", number, snapshot.through));
  $("content").replaceChildren(page);
  $("scroll").scrollTop = 0;
  target?.scrollIntoView({block:"start"});
  if (seq != null) target?.querySelector('[data-seq="' + seq + '"]')?.click();
}
function titleFor(entry) {
  if (entry.origin === "masked") return t("maskedSession");
  return entry.title?.trim() || t("untitled");
}
function diagnostic(result) {
  return () => (root.lang === "en" ? result.error_en : result.error) || t("readFailed");
}
function list() {
  const query = $("search").value.trim().toLowerCase();
  const matches = sessions.filter(item => (titleFor(item) + " " + item.id).toLowerCase().includes(query));
  $("count").textContent = matches.length;
  const entries = matches.map(item => {
    const title = titleFor(item);
    const row = button("session",title + " · " + item.id,() => {
      if (narrow.matches) sidebar(false);
      select(item);
    }, icon(item.error ? "unfinished" : "chat"),
      span("caption",span("label",title),item.error ? span("warning", diagnostic(item)) : span("uuid", displayId(item.id))));
    if (item.id === current?.id) row.setAttribute("aria-current","true");
    return row;
  });
  if (loadingCatalog) entries.push(div("hint",label("loadingSessions")));
  else if (!entries.length) entries.push(div("hint",label(query ? "noMatches" : "noSessions")));
  $("sessions").replaceChildren(...entries);
}
async function get(path, signal) {
  let response;
  try {
    response = await fetch("/api/sessions" + path,{headers:{"X-Oxide-Viewer":"1"},signal,cache:"no-store"});
  } catch (error) {
    if (signal?.aborted) throw error;
    throw new Error("disconnected", {cause: error});
  }
  const result = await response.json();
  if (!response.ok) throw new Error("readFailed", {cause: result});
  return result;
}
function errorDescription(error) {
  if (error.cause?.error) return diagnostic(error.cause);
  return label(error.message === "disconnected" ? "disconnected" : "readFailed");
}
async function select(item, anchor) {
  sessionRequest?.abort();
  const request = sessionRequest = new AbortController();
  current = item;
  snapshot = null;
  closeDetails();
  list();
  bind($("title"), "textContent", () => titleFor(item));
  $("identity").hidden = false;
  $("identity").replaceChildren(displayId(item.id),icon("copy"));
  $("identity").onclick = () => copy(item.id);
  $("masked").hidden = item.origin !== "masked";
  bind($("summary"), "textContent", "");
  $("content").replaceChildren(div("hint",label("loadingRecords")));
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
    if (!request.signal.aborted) $("content").replaceChildren(empty(label("sessionError"),errorDescription(error),"unfinished"));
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
      bind($("format"), "textContent", page.format);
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
      bind($("title"), "textContent", label("viewer"));
      $("identity").hidden = $("masked").hidden = true;
      bind($("summary"), "textContent", "");
      $("content").replaceChildren(empty(label("empty"),label("emptyHelp"),"database"));
    }
  } catch (error) {
    if (snapshot) notify(errorDescription(error));
    else $("content").replaceChildren(empty(label("catalogError"),errorDescription(error),"unfinished"));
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
    if (openPreference) {
      closePreference(true);
      return;
    }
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
