// The LLM inspector of SPADE-LLM: the model, tools and guardrails of the LLM
// behaviours of the agent, its conversations step by step (messages, LLM calls,
// tool calls, interrupts), the tokens and cost, and the questions waiting for an answer.
import { html, useState, useMemo, useEffect, useRef, useResource, useStore, api, clock, dateTime, getQuery, setQuery, truncate, BOOT } from "spade/lib.js";
import { Icon, Badge, Card, Empty, Loading, ErrorBox, Stat, KeyValues, Drawer, EventRow, EventDetail, Sparkline, run } from "spade/ui.js";

const API = "/spade/api/llm";
const PAGE = "/spade/ext/llm/";

// Formatting

function b(text) {
  return html`<b>${text}</b>`;
}

function num(n) {
  return (n || 0).toLocaleString();
}

function tokens(n) {
  n = n || 0;
  if (n >= 1e6) return `${(n / 1e6).toFixed(n >= 1e7 ? 0 : 1)}M`;
  if (n >= 1e4) return `${(n / 1e3).toFixed(0)}k`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}k`;
  return String(n);
}

function cost(value) {
  if (!value) return "$0";
  if (value < 0.01) return `$${value.toFixed(4)}`;
  return `$${value.toFixed(2)}`;
}

function ms(value) {
  if (value === null || value === undefined) return "";
  return value >= 1000 ? `${(value / 1000).toFixed(1)} s` : `${value} ms`;
}

function since(seconds) {
  return seconds ? new Date(seconds * 1000).toISOString() : null;
}

function shortId(id) {
  return id && id.length > 18 ? `${id.slice(0, 8)}…${id.slice(-6)}` : id;
}

const STATES = {
  active: ["ok", "active"],
  completed: ["teal", "completed"],
  interrupted: ["warn", "waiting for an answer"],
  error: ["danger", "error"],
  timeout: ["danger", "timed out"],
  max_interactions_reached: ["warn", "limit reached"],
  handed_off: ["violet", "handed off"],
};

function StateBadge({ state }) {
  const [tone, label] = STATES[state] || ["gray", state];
  return html`<${Badge} tone=${tone}>${state === "active" ? html`<span class="dot ok"></span> ` : ""}${label}<//>`;
}

// Events

function describe(event) {
  const d = event.data || {};
  switch (event.kind) {
    case "llm.message":
      return { icon: "in", tone: "ok", text: html`Message from ${b(d.sender || "?")}: ${truncate(d.body || "", 90)}` };
    case "llm.model.request":
      return { icon: "sparkles", tone: "violet", text: html`LLM ${b(d.model || "")} called${d.iteration ? ` (step ${d.iteration + 1})` : ""}${d.tools && d.tools.length ? ` with ${d.tools.length} tools` : ""}` };
    case "llm.model.response": {
      const calls = d.tool_calls || [];
      const what = calls.length
        ? html`asks for ${calls.map((c, i) => html`${i ? ", " : ""}${b(c.name)}`)}`
        : html`answers: ${truncate(d.text || d.structured || "", 80)}`;
      const usage = d.input_tokens || d.output_tokens ? ` · ${tokens(d.input_tokens)}→${tokens(d.output_tokens)} tokens` : "";
      return { icon: "sparkles", tone: "violet", text: html`LLM ${what}<span class="muted small"> · ${ms(d.duration_ms)}${usage}</span>` };
    }
    case "llm.model.error":
      return { icon: "alert", tone: "danger", text: html`LLM call failed: ${d.error}` };
    case "llm.tool.call":
      return { icon: "wrench", tone: "pink", text: html`Tool ${b(d.tool)}(${truncate(d.arguments || "", 70)})` };
    case "llm.tool.result": {
      const tone = d.status === "ok" || d.status === "hook" ? "teal" : d.status === "error" ? "danger" : "warn";
      const icon = d.status === "error" ? "alert" : d.status === "interrupted" ? "hand" : d.status === "handoff" ? "out" : "check";
      return { icon, tone, text: html`Tool ${b(d.tool)} ${d.status === "ok" ? "returned" : d.status}: ${truncate(d.result || "", 80)}<span class="muted small"> · ${ms(d.duration_ms)}</span>` };
    }
    case "llm.guardrail":
      return { icon: "shield", tone: d.action === "block" ? "danger" : "warn", text: html`Guardrail ${b(d.guardrail || "?")} ${d.action === "block" ? "blocked" : d.action === "modify" ? "changed" : "warned about"} the ${d.stage}${d.reason ? `: ${d.reason}` : ""}` };
    case "llm.interrupt":
      return { icon: "hand", tone: "warn", text: html`${d.type === "approval" ? "Approval" : "Question"} for ${b(d.to)}: ${truncate(d.question || "", 80)}` };
    case "llm.interrupt.answered":
      return { icon: "reply", tone: "ok", text: html`${d.via === "web" ? "Answered from the web" : html`${b(d.by || "?")} answered`}: ${truncate(d.answer || "", 80)}` };
    case "llm.handoff":
      return { icon: "out", tone: "violet", text: html`Conversation handed off to ${b(d.to)}${d.note ? `: ${truncate(d.note, 60)}` : ""}` };
    case "llm.response":
      return { icon: "send", tone: "accent", text: html`Answer to ${(d.recipients || []).map((r, i) => html`${i ? ", " : ""}${b(r)}`)}: ${truncate(d.text || "", 90)}` };
    case "llm.conversation":
      return { icon: "list", tone: "gray", text: html`Conversation ${b(shortId(d.conversation))} ${d.new ? "started" : d.reset ? "reset" : html`is ${b((STATES[d.state] || [0, d.state])[1])}`}${d.detail ? `: ${d.detail}` : ""}` };
    default:
      return null;
  }
}

function useLlmEvents() {
  const store = useStore();
  return useMemo(() => store.events.filter((e) => e.kind.startsWith("llm.")), [store.events.length, store.lastId]);
}

// Text blocks

function Text({ text, mono = false, max = 600 }) {
  const [open, setOpen] = useState(false);
  if (text === null || text === undefined || text === "") return html`<span class="muted">empty</span>`;
  const long = text.length > max;
  return html`<div class=${`llm-text ${mono ? "mono" : ""}`}>${long && !open ? `${text.slice(0, max)}…` : text}${long && html` <button class="llm-more" onClick=${(e) => { e.stopPropagation(); setOpen(!open); }}>${open ? "less" : `${num(text.length - max)} more characters`}</button>`}</div>`;
}

function Json({ text }) {
  let pretty = text;
  try {
    pretty = JSON.stringify(JSON.parse(text), null, 2);
  } catch {
    // not JSON
  }
  return html`<pre class="code llm-json">${pretty}</pre>`;
}

// The questions waiting for an answer

function Interrupts({ interrupts }) {
  if (!interrupts.length) return null;
  return html`<${Card} title="Waiting for an answer" icon="hand" class="llm-waiting" actions=${html`<${Badge} tone="warn">${interrupts.length}<//>`} flush>
    ${interrupts.map((p) => html`<${Interrupt} key=${p.id} pending=${p} />`)}
  <//>`;
}

function Interrupt({ pending }) {
  const [answer, setAnswer] = useState("");
  const send = (text) => run(api.post(`${API}/interrupts/${encodeURIComponent(pending.id)}`, { answer: text }), "Answer sent");
  const submit = async (e) => {
    e.preventDefault();
    if (answer.trim() && (await send(answer))) setAnswer("");
  };
  return html`<div class="llm-interrupt">
    <div class="row wrap small muted">
      <${Badge} tone=${pending.type === "approval" ? "warn" : "info"}>${pending.type === "approval" ? "approval" : "question"}<//>
      <span>tool <b class="mono">${pending.tool}</b> asks <b>${pending.to}</b></span>
      <a class="grow" href=${`${PAGE}?tab=conversations&c=${encodeURIComponent(pending.conversation)}`}>conversation ${shortId(pending.conversation)}</a>
    </div>
    <div class="llm-question">${pending.question}</div>
    ${pending.context && html`<div class="small muted">${pending.context}</div>`}
    ${pending.type === "approval"
      ? html`<div class="row"><button class="btn primary" onClick=${() => send("yes")}><${Icon} name="check" size="sm" /> Approve</button>
          <button class="btn" onClick=${() => send("no")}><${Icon} name="ban" size="sm" /> Reject</button>
          <span class="small muted">on behalf of ${pending.to}</span></div>`
      : html`<form class="row" onSubmit=${submit}>
          <input class="input grow" placeholder="Your answer…" value=${answer} onInput=${(e) => setAnswer(e.target.value)} aria-label="Answer" />
          <button class="btn primary" type="submit" disabled=${!answer.trim()}><${Icon} name="reply" size="sm" /> Answer</button>
        </form>`}
  </div>`;
}

// The model, tools, guardrails and settings

function Model({ behaviour }) {
  const p = behaviour.provider;
  return html`<${Card} title="Model" icon="sparkles">
    <${KeyValues} items=${[
      ["Model", html`<span class="mono">${p.model || "?"}</span>`],
      ["Provider", html`<span class="mono">${p.class}</span>`],
      p.temperature !== null && p.temperature !== undefined && ["Temperature", p.temperature],
      p.max_tokens && ["Max tokens", num(p.max_tokens)],
      p.base_url && ["Base URL", html`<span class="mono">${p.base_url}</span>`],
      behaviour.settings.structured_output && ["Output", html`structured: <span class="mono">${behaviour.settings.structured_output}</span>`],
    ]} />
    ${behaviour.system_prompt && html`<div class="llm-section"><div class="section-title">System prompt</div><div class="llm-prompt"><${Text} text=${behaviour.system_prompt} max=${400} /></div></div>`}
  <//>`;
}

function Tools({ tools, uses }) {
  const [selected, setSelected] = useState(null);
  return html`<${Card} title="Tools" icon="wrench" flush actions=${html`<${Badge}>${tools.length}<//>`}>
    ${tools.length === 0
      ? html`<${Empty} icon="wrench" title="No tools">The LLM only answers with text.<//>`
      : html`<ul class="list">${tools.map((t) => html`<li key=${t.name}><div class="item clickable" onClick=${() => setSelected(t)}>
          <span class="chip tone-pink"><${Icon} name="wrench" /></span>
          <div class="grow" style="min-width:0">
            <div class="title mono">${t.name}${t.approval && html` <${Badge} tone="warn" title="The agent asks for approval before calling it">${t.approval === "sometimes" ? "approval sometimes" : "approval"}<//>`}</div>
            <div class="sub ellipsis">${t.description}</div>
          </div>
          <div class="side">${uses[t.name] ? html`<${Badge} tone="pink" title="Calls">${uses[t.name]}<//>` : html`<span class="muted small">0</span>`}</div>
        </div></li>`)}</ul>`}
    ${selected && html`<${Drawer} title=${html`Tool <span class="mono">${selected.name}</span>`} onClose=${() => setSelected(null)}>
      <div>${selected.description}</div>
      <${KeyValues} items=${[["Class", html`<span class="mono">${selected.class}</span>`], ["Approval", selected.approval ? String(selected.approval === true ? "always" : selected.approval) : "no"], ["Calls", uses[selected.name] || 0]]} />
      <div><div class="section-title">Parameters (JSON schema)</div><pre class="code">${JSON.stringify(selected.parameters, null, 2)}</pre></div>
    <//>`}
  <//>`;
}

function Safety({ behaviour, counts }) {
  const g = behaviour.guardrails;
  const list = (items, tone) => items.length ? items.map((name) => html`<${Badge} tone=${tone} mono>${name}<//> `) : html`<span class="muted">none</span>`;
  return html`<${Card} title="Guardrails & hooks" icon="shield">
    <${KeyValues} items=${[
      ["Input", list(g.input, "teal")],
      ["Output", list(g.output, "teal")],
      ["Hooks", list(behaviour.hooks, "violet")],
      ["Triggered", `${counts["llm.guardrail"] || 0} time(s)`],
    ]} />
  <//>`;
}

function Settings({ behaviour }) {
  const s = behaviour.settings;
  const yes = (v) => (v ? "yes" : "no");
  return html`<${Card} title="Settings" icon="list">
    <${KeyValues} items=${[
      ["Replies to", s.reply_to || (s.routing ? "routing function" : "the sender")],
      ["Max tool steps", s.max_tool_iterations],
      s.max_interactions && ["Max interactions", s.max_interactions],
      (s.soft_timeout || s.hard_timeout) && ["Timeouts", `${s.soft_timeout ? `soft ${s.soft_timeout}s` : ""}${s.soft_timeout && s.hard_timeout ? ", " : ""}${s.hard_timeout ? `hard ${s.hard_timeout}s` : ""}`],
      ["Streaming", yes(s.stream)],
      ["Concurrent", `${yes(s.concurrent_conversations)} (tools in parallel: ${yes(s.parallel_tool_calls)})`],
      ["Memory", yes(s.memory)],
      ["Store", s.store ? html`<span class="mono">${s.store}</span>` : "in memory"],
    ]} />
  <//>`;
}

// Usage

function TokenChart({ events }) {
  const calls = events.filter((e) => e.kind === "llm.model.response" && e.data.source === "provider").slice(-40);
  if (calls.length < 2) return null;
  return html`<div class="llm-chart" title=${`Tokens of the last ${calls.length} LLM calls`}>
    <${Sparkline} values=${calls.map((e) => (e.data.input_tokens || 0) + (e.data.output_tokens || 0))} tone="violet" />
  </div>`;
}

// The conversations

function ConversationList({ conversations, selected, onSelect }) {
  const [q, setQ] = useState("");
  const shown = conversations.filter((c) => !q || c.id.includes(q) || (c.last_message || "").toLowerCase().includes(q.toLowerCase()));
  return html`<${Card} title="Conversations" icon="messages" flush actions=${html`<${Badge}>${conversations.length}<//>`}>
    ${conversations.length > 6 && html`<div class="toolbar"><label class="search grow"><${Icon} name="search" size="sm" />
      <input class="input" style="width:100%" placeholder="Search…" value=${q} onInput=${(e) => setQ(e.target.value)} /></label></div>`}
    ${conversations.length === 0
      ? html`<${Empty} icon="messages" title="No conversations">Send a message to the agent to start one.<//>`
      : html`<ul class="list scroll" style="max-height:640px">${shown.map((c) => html`<li key=${c.id}>
          <div class=${`item clickable ${selected === c.id ? "selected" : ""}`} onClick=${() => onSelect(c.id)}>
            <div class="grow" style="min-width:0">
              <div class="row"><span class="title mono ellipsis" title=${c.id}>${shortId(c.id)}</span>${c.interrupt && html`<${Icon} name="hand" size="sm" class="llm-warn" />`}</div>
              <div class="sub ellipsis">${c.last_message || "—"}</div>
              <div class="sub">${c.interactions} message(s) · ${tokens(c.usage.total_tokens)} tokens${c.usage.cost ? ` · ${cost(c.usage.cost)}` : ""}</div>
            </div>
            <div class="side" style="flex-direction:column;align-items:flex-end"><${StateBadge} state=${c.state} /><span class="small muted">${c.last_activity ? clock(since(c.last_activity), false) : ""}</span></div>
          </div></li>`)}</ul>`}
  <//>`;
}

/** The events of a conversation as steps: a tool call with its result, an LLM call with its answer. */
function steps(events) {
  const result = [];
  const tools = new Map();
  let call = null;
  for (const e of events) {
    switch (e.kind) {
      case "llm.model.request":
        call = { type: "llm", request: e, response: null, error: null };
        result.push(call);
        break;
      case "llm.model.response":
        if (call && !call.response && !call.error) call.response = e;
        else result.push({ type: "llm", request: null, response: e, error: null });
        call = null;
        break;
      case "llm.model.error":
        if (call && !call.response) call.error = e;
        else result.push({ type: "llm", request: null, response: null, error: e });
        call = null;
        break;
      case "llm.tool.call": {
        const step = { type: "tool", call: e, result: null };
        tools.set(e.data.call, step);
        result.push(step);
        break;
      }
      case "llm.tool.result": {
        const step = tools.get(e.data.call);
        if (step && !step.result) step.result = e;
        else result.push({ type: "tool", call: null, result: e });
        break;
      }
      default:
        result.push({ type: "event", event: e });
    }
  }
  return result;
}

function Step({ icon, tone, title, when, side, children, onClick, busy }) {
  return html`<div class=${`llm-step is-${tone}`}>
    <span class=${`llm-node chip tone-${tone} ${busy ? "busy" : ""}`}><${Icon} name=${icon} /></span>
    <div class=${`llm-step-body ${onClick ? "clickable" : ""}`} onClick=${onClick}>
      <div class="llm-step-head"><span class="grow">${title}</span>${side}<span class="when small muted" title=${when && dateTime(when)}>${when ? clock(when) : ""}</span></div>
      ${children}
    </div>
  </div>`;
}

function LlmStep({ step, onEvent }) {
  const { request, response, error } = step;
  const r = response && response.data;
  const q = request && request.data;
  const first = request || response || error;
  if (error) {
    return html`<${Step} icon="alert" tone="danger" title=${html`LLM call failed`} when=${first.time} onClick=${() => onEvent(error)}>
      <div class="small llm-error">${error.data.error}</div><//>`;
  }
  if (!r) {
    return html`<${Step} icon="sparkles" tone="violet" busy title=${html`Calling ${b(q.model || "the LLM")}…`} when=${first.time} onClick=${() => onEvent(request)}>
      <div class="small muted">${q.messages} messages${q.tools && q.tools.length ? `, ${q.tools.length} tools` : ""}</div><//>`;
  }
  const calls = r.tool_calls || [];
  const side = html`<span class="small muted nowrap">${r.input_tokens || r.output_tokens ? `${tokens(r.input_tokens)} → ${tokens(r.output_tokens)} tok · ` : ""}${r.cost ? `${cost(r.cost)} · ` : ""}${ms(r.duration_ms)}</span>`;
  return html`<${Step} icon="sparkles" tone="violet" when=${first.time} side=${side} onClick=${() => onEvent(response)}
      title=${html`${b(r.source === "hook" ? "Hook" : r.model || "LLM")}${q && q.iteration ? html` <span class="muted small">step ${q.iteration + 1}</span>` : ""}${r.source === "hook" ? html` <${Badge} tone="gray">answered by a hook<//>` : ""}${r.finish_reason && r.finish_reason !== "stop" && r.finish_reason !== "tool_calls" ? html` <${Badge} tone="warn">${r.finish_reason}<//>` : ""}`}>
    ${r.reasoning && html`<details class="llm-reasoning" onClick=${(e) => e.stopPropagation()}><summary class="small muted">Reasoning</summary><${Text} text=${r.reasoning} /></details>`}
    ${calls.length > 0 && html`<div class="row wrap small">${calls.map((c) => html`<${Badge} tone="pink" mono>${c.name}()<//>`)}</div>`}
    ${(r.text || r.structured) && html`<${Text} text=${r.structured || r.text} mono=${!!r.structured} max=${400} />`}
  <//>`;
}

function ToolStep({ step, onEvent }) {
  const c = step.call && step.call.data;
  const r = step.result && step.result.data;
  const name = (c || r).tool;
  const status = r ? r.status : "running";
  const tone = !r ? "pink" : r.status === "error" ? "danger" : r.status === "interrupted" ? "warn" : r.status === "handoff" ? "violet" : "pink";
  const side = html`${r && html`<${Badge} tone=${r.status === "ok" ? "teal" : r.status === "error" ? "danger" : "warn"}>${status}<//> `}<span class="small muted">${r ? ms(r.duration_ms) : ""}</span>`;
  return html`<${Step} icon="wrench" tone=${tone} busy=${!r} when=${(step.call || step.result).time} side=${side}
      title=${html`Tool ${b(html`<span class="mono">${name}</span>`)}`} onClick=${() => onEvent(step.result || step.call)}>
    ${c && c.arguments && c.arguments !== "{}" && html`<div class="llm-io"><span class="small muted">arguments</span><${Json} text=${c.arguments} /></div>`}
    ${r && r.result !== null && r.result !== undefined && html`<div class="llm-io"><span class="small muted">result</span><${Text} text=${r.result} mono max=${400} /></div>`}
  <//>`;
}

function EventStep({ event, onEvent }) {
  const d = event.data || {};
  const open = () => onEvent(event);
  switch (event.kind) {
    case "llm.message":
      return html`<${Step} icon="in" tone="ok" title=${html`Message from ${b(d.sender || "?")}`} when=${event.time} onClick=${open}>
        <div class="llm-bubble in"><${Text} text=${d.body} /></div><//>`;
    case "llm.response":
      return html`<${Step} icon="send" tone="accent" title=${html`Answer to ${(d.recipients || []).join(", ")}`} when=${event.time} onClick=${open}>
        <div class="llm-bubble out"><${Text} text=${d.text} mono=${d.structured} /></div><//>`;
    case "llm.interrupt":
      return html`<${Step} icon="hand" tone="warn" title=${html`${d.type === "approval" ? "Approval" : "Question"} for ${b(d.to)} <span class="muted small">by tool <span class="mono">${d.tool}</span></span>`} when=${event.time} onClick=${open}>
        <div class="llm-question">${d.question}</div>${d.context && html`<div class="small muted">${d.context}</div>`}<//>`;
    case "llm.interrupt.answered":
      return html`<${Step} icon="reply" tone="ok" title=${d.via === "web" ? "Answered from the web interface" : html`${b(d.by || "?")} answered`} when=${event.time} onClick=${open}>
        <div class="llm-bubble in"><${Text} text=${d.answer} /></div><//>`;
    default: {
      const { icon, tone, text } = describe(event) || { icon: "dot", tone: "gray", text: event.kind };
      return html`<${Step} icon=${icon} tone=${tone} title=${text} when=${event.time} onClick=${open} />`;
    }
  }
}

function Timeline({ events, onEvent }) {
  const end = useRef(null);
  const list = useMemo(() => steps(events), [events.length]);
  useEffect(() => {
    if (end.current) end.current.scrollTop = end.current.scrollHeight;
  }, [events.length]);
  if (!events.length) return html`<${Empty} icon="sequence" title="No trace">The events of this conversation are no longer kept (or it was not traced).<//>`;
  return html`<div class="llm-timeline scroll" ref=${end}>
    ${list.map((step, i) => step.type === "llm"
      ? html`<${LlmStep} key=${i} step=${step} onEvent=${onEvent} />`
      : step.type === "tool"
        ? html`<${ToolStep} key=${i} step=${step} onEvent=${onEvent} />`
        : html`<${EventStep} key=${i} event=${step.event} onEvent=${onEvent} />`)}
  </div>`;
}

const ROLES = { system: ["gray", "system"], user: ["ok", "user"], assistant: ["violet", "assistant"], tool: ["pink", "tool"] };

function History({ history }) {
  if (!history.length) return html`<${Empty} icon="messages" title="Empty context">The LLM has no messages of this conversation.<//>`;
  return html`<div class="llm-history scroll">
    ${history.map((m, i) => {
      const [tone, label] = ROLES[m.role] || ["gray", m.role];
      return html`<div key=${i} class=${`llm-msg role-${m.role}`}>
        <div class="row small"><${Badge} tone=${tone}>${label}<//>${m.name && html`<span class="mono muted">${m.name}</span>`}${m.tool_call_id && html`<span class="mono muted" title="tool call">${shortId(m.tool_call_id)}</span>`}</div>
        ${m.content !== null && m.content !== undefined && m.content !== "" && html`<${Text} text=${m.content} mono=${m.role === "tool"} max=${m.role === "system" ? 300 : 1200} />`}
        ${m.tool_calls && html`<div class="stack" style="gap:6px">${m.tool_calls.map((c) => html`<div class="llm-io"><span class="small"><${Badge} tone="pink" mono>${c.name}<//> <span class="mono muted">${shortId(c.id)}</span></span><${Json} text=${c.arguments || "{}"} /></div>`)}</div>`}
      </div>`;
    })}
  </div>`;
}

/** A distributed trace: a link to it with SPADE_TRACE_URL (or trace_url) set, otherwise its id. */
function TraceLink({ traceId }) {
  const template = BOOT.trace_url;
  const short = html`<span class="mono" title=${traceId}>${traceId.slice(0, 12)}…</span>`;
  return template
    ? html`<a href=${template.replace("{trace_id}", traceId)} target="_blank" rel="noopener" title="Open the trace"><${Icon} name="link" size="sm" /> trace ${short}</a>`
    : html`<span title=${`Trace ${traceId}. Set SPADE_TRACE_URL (or trace_url) to link it to Jaeger, Tempo, Langfuse, Phoenix…`}><${Icon} name="link" size="sm" /> trace ${short}</span>`;
}

function Conversation({ id, events, onEvent }) {
  const detail = useResource(`${API}/conversations/${encodeURIComponent(id)}`, ["llm.response", "llm.conversation", "llm.interrupt", "llm.tool.result"]);
  const [view, setView] = useState("timeline");
  const mine = useMemo(() => events.filter((e) => e.data && e.data.conversation === id), [events.length, id]);
  if (detail.error && !detail.data) return html`<${Card}><${ErrorBox} error=${detail.error} /><//>`;
  if (!detail.data) return html`<div class="card"><${Loading} rows=${6} /></div>`;
  const c = detail.data;
  const reset = () => run(api.post(`${API}/conversations/${encodeURIComponent(id)}/reset`), "Conversation reset").then(detail.reload);
  const tools = mine.filter((e) => e.kind === "llm.tool.call").length;
  const calls = mine.filter((e) => e.kind === "llm.model.request").length;
  // one trace per message that the agent answers
  const traces = [...new Set(mine.map((e) => e.data.trace_id).filter(Boolean))];
  return html`<div class="stack">
    <section class="card">
      <div class="card-body stack" style="gap:10px">
        <div class="row wrap">
          <h2 class="mono grow ellipsis" style="font-size:15px" title=${c.id}>${c.id}</h2>
          <${StateBadge} state=${c.state} />
          ${c.state !== "active" && !c.pending && html`<button class="btn sm" onClick=${reset} title="Let the conversation go on"><${Icon} name="play" size="sm" /> Reopen</button>`}
        </div>
        <div class="row wrap small muted llm-facts">
          <span><${Icon} name="messages" size="sm" /> ${c.interactions} message(s)</span>
          <span><${Icon} name="sparkles" size="sm" /> ${c.usage.llm_calls} LLM call(s)</span>
          <span><${Icon} name="wrench" size="sm" /> ${tools} tool call(s)</span>
          <span><${Icon} name="coins" size="sm" /> ${num(c.usage.input_tokens)} in · ${num(c.usage.output_tokens)} out${c.usage.cost ? ` · ${cost(c.usage.cost)}` : ""}</span>
          ${c.start && html`<span><${Icon} name="clock" size="sm" /> started ${dateTime(since(c.start))}</span>`}
          ${c.handed_off_to && html`<span><${Icon} name="out" size="sm" /> handed off to <b>${c.handed_off_to}</b></span>`}
          ${traces.slice(-3).map((traceId) => html`<${TraceLink} key=${traceId} traceId=${traceId} />`)}
          ${traces.length > 3 && html`<span>and ${traces.length - 3} more traces</span>`}
        </div>
        ${calls > c.usage.llm_calls && html`<div class="small muted">Some LLM calls were answered by hooks.</div>`}
      </div>
    </section>
    ${c.pending && html`<${Interrupts} interrupts=${[c.pending]} />`}
    <${Card} flush title=${view === "timeline" ? "What happened" : "What the LLM sees"} icon=${view === "timeline" ? "sequence" : "layers"}
        actions=${html`<div class="segmented">
          <button class=${view === "timeline" ? "active" : ""} onClick=${() => setView("timeline")}><${Icon} name="sequence" size="sm" /> Trace</button>
          <button class=${view === "context" ? "active" : ""} onClick=${() => setView("context")}><${Icon} name="layers" size="sm" /> Context (${c.history.length})</button>
        </div>`}>
      ${view === "timeline" ? html`<${Timeline} events=${mine} onEvent=${onEvent} />` : html`<${History} history=${c.history} />`}
      ${view === "context" && Object.keys(c.data).length > 0 && html`<div class="card-footer"><div class="section-title">Conversation state (hooks and tools)</div><${KeyValues} items=${Object.entries(c.data).map(([k, v]) => [html`<span class="mono">${k}</span>`, html`<span class="mono small">${v}</span>`])} /></div>`}
    <//>
  </div>`;
}

// The live activity

const FEEDS = [
  ["", "All", null],
  ["llm", "LLM calls", (e) => e.kind.startsWith("llm.model")],
  ["tools", "Tools", (e) => e.kind.startsWith("llm.tool")],
  ["messages", "Messages", (e) => e.kind === "llm.message" || e.kind === "llm.response"],
  ["safety", "Guardrails & questions", (e) => e.kind === "llm.guardrail" || e.kind.startsWith("llm.interrupt") || e.kind === "llm.model.error"],
];

function Activity({ events, onEvent, limit = 300, title = "Activity" }) {
  const [feed, setFeed] = useState("");
  const test = (FEEDS.find(([key]) => key === feed) || FEEDS[0])[2];
  const shown = events.filter((e) => !test || test(e)).slice(-limit).reverse();
  return html`<${Card} title=${title} icon="activity" flush
      actions=${html`<div class="segmented">${FEEDS.map(([key, label]) => html`<button class=${feed === key ? "active" : ""} onClick=${() => setFeed(key)}>${label}</button>`)}</div>`}>
    ${shown.length === 0
      ? html`<${Empty} icon="activity" title="Nothing yet">The LLM activity of the agent appears here as it happens.<//>`
      : html`<div class="scroll" style="max-height:560px">${shown.map((e) => html`<${EventRow} key=${e.id} event=${e} onClick=${onEvent} />`)}</div>`}
  <//>`;
}

// The page

const TABS = [
  ["overview", "Overview", "dashboard"],
  ["conversations", "Conversations", "messages"],
  ["activity", "Activity", "activity"],
];

export function Page() {
  const state = useResource(API, ["llm.response", "llm.conversation", "llm.interrupt", "llm.model.response", "llm.tool.result"], 5000);
  const events = useLlmEvents();
  const query = getQuery();
  const [tab, setTabState] = useState(query.tab || "overview");
  const [index, setIndex] = useState(Number(query.b || 0));
  const [selected, setSelectedState] = useState(query.c || null);
  const [event, setEvent] = useState(null);
  const setTab = (value) => {
    setTabState(value);
    setQuery({ tab: value === "overview" ? "" : value });
  };
  const select = (id) => {
    setSelectedState(id);
    setQuery({ tab: "conversations", c: id || "" });
    setTabState("conversations");
  };

  if (state.error && !state.data) return html`<${ErrorBox} error=${state.error} />`;
  if (!state.data) return html`<div class="card"><${Loading} rows=${5} /></div>`;
  const all = state.data.behaviours;
  if (!all.length) return html`<${Empty} icon="sparkles" title="No LLM behaviour">This agent has no LLMBehaviour.<//>`;
  const behaviour = all[Math.min(index, all.length - 1)];
  const counts = state.data.counts || {};
  const usage = behaviour.usage;
  const toolUses = {};
  for (const e of events) if (e.kind === "llm.tool.call") toolUses[e.data.tool] = (toolUses[e.data.tool] || 0) + 1;
  const active = behaviour.conversations.filter((c) => c.state === "active").length;
  const errors = (counts["llm.model.error"] || 0) + events.filter((e) => e.kind === "llm.tool.result" && e.data.status === "error").length;
  const current = selected && behaviour.conversations.some((c) => c.id === selected) ? selected : behaviour.conversations[0] && behaviour.conversations[0].id;

  return html`<div class="stack fade-in">
    <section class="card hero">
      <span class="llm-avatar"><${Icon} name="sparkles" /></span>
      <div class="grow" style="min-width:0">
        <div class="row wrap"><h2 class="mono">${behaviour.provider.model || behaviour.provider.class}</h2>
          ${behaviour.interrupts.length > 0 && html`<${Badge} tone="warn"><${Icon} name="hand" size="sm" /> ${behaviour.interrupts.length} waiting<//>`}
          ${!behaviour.settings.trace && html`<${Badge} tone="warn" title="This behaviour does not publish its events">no trace<//>`}
        </div>
        <div class="meta">
          <span><${Icon} name="behaviour" size="sm" /> <span class="mono">${behaviour.class}</span></span>
          <span><${Icon} name="wrench" size="sm" /> ${behaviour.tools.length} tools</span>
          <span><${Icon} name="shield" size="sm" /> ${behaviour.guardrails.input.length + behaviour.guardrails.output.length} guardrails</span>
          ${behaviour.settings.stream && html`<span><${Icon} name="zap" size="sm" /> streaming</span>`}
        </div>
      </div>
      ${all.length > 1 && html`<select class="input" value=${behaviour.index} onChange=${(e) => { setIndex(Number(e.target.value)); setQuery({ b: e.target.value }); }} aria-label="LLM behaviour">
        ${all.map((b) => html`<option value=${b.index}>${b.class} #${b.index + 1} (${b.provider.model})</option>`)}
      </select>`}
    </section>
    <div class="grid stats llm-stats">
      <${Stat} label="Conversations" value=${behaviour.conversations.length} icon="messages" tone="accent" hint=${`${active} active`} />
      <${Stat} label="LLM calls" value=${num(usage.llm_calls)} icon="sparkles" tone="violet" hint=${`${counts["llm.model.request"] || 0} traced`} />
      <${Stat} label="Tokens" value=${tokens(usage.total_tokens)} icon="coins" tone="teal" hint=${`${tokens(usage.input_tokens)} in · ${tokens(usage.output_tokens)} out`}><${TokenChart} events=${events} /><//>
      <${Stat} label="Cost" value=${cost(usage.cost)} icon="coins" tone="ok" hint=${usage.cost ? "estimated" : "unknown or free"} />
      <${Stat} label="Tool calls" value=${num(counts["llm.tool.call"] || 0)} icon="wrench" tone="pink" hint=${`${behaviour.tools.length} tools`} />
      <${Stat} label="Problems" value=${errors + (counts["llm.guardrail"] || 0)} icon="alert" tone=${errors ? "danger" : "gray"} hint=${`${errors} errors, ${counts["llm.guardrail"] || 0} guardrails`} />
    </div>
    ${tab !== "conversations" && html`<${Interrupts} interrupts=${behaviour.interrupts} />`}
    <section class="card">
      <div class="tabs">${TABS.map(([value, label, icon]) => html`<button class=${tab === value ? "active" : ""} onClick=${() => setTab(value)}><${Icon} name=${icon} /> ${label}${value === "conversations" ? html` <${Badge}>${behaviour.conversations.length}<//>` : ""}</button>`)}</div>
    </section>
    ${tab === "overview" && html`<div class="grid main-side">
      <div class="stack">
        <${Model} behaviour=${behaviour} />
        <${Activity} events=${events} onEvent=${setEvent} limit=${60} title="Recent activity" />
      </div>
      <div class="stack">
        <${Tools} tools=${behaviour.tools} uses=${toolUses} />
        <${Safety} behaviour=${behaviour} counts=${counts} />
        <${Settings} behaviour=${behaviour} />
      </div>
    </div>`}
    ${tab === "conversations" && html`<div class="grid llm-split">
      <${ConversationList} conversations=${behaviour.conversations} selected=${current} onSelect=${select} />
      ${current ? html`<${Conversation} key=${current} id=${current} events=${events} onEvent=${setEvent} />` : html`<${Card}><${Empty} icon="messages" title="No conversation selected" /><//>`}
    </div>`}
    ${tab === "activity" && html`<${Activity} events=${events} onEvent=${setEvent} />`}
    ${event && html`<${EventDetail} event=${event} onClose=${() => setEvent(null)} />`}
  </div>`;
}

// The panels in the pages of SPADE

function Summary({ behaviourId, compact }) {
  const state = useResource(API, ["llm.response", "llm.conversation", "llm.interrupt"], 10000);
  const events = useLlmEvents();
  if (!state.data) return null;
  const all = state.data.behaviours;
  const list = behaviourId === undefined ? all : all.filter((x) => x.id === behaviourId);
  if (!list.length) return null;
  const usage = list.reduce((u, x) => ({ calls: u.calls + x.usage.llm_calls, tokens: u.tokens + x.usage.total_tokens, cost: u.cost + x.usage.cost }), { calls: 0, tokens: 0, cost: 0 });
  const conversations = list.reduce((n, x) => n + x.conversations.length, 0);
  const waiting = list.reduce((n, x) => n + x.interrupts.length, 0);
  const last = events.filter((e) => e.kind === "llm.response" || e.kind === "llm.tool.call" || e.kind === "llm.message").slice(-3).reverse();
  return html`<${Card} title="LLM" icon="sparkles"
      actions=${html`${waiting > 0 && html`<${Badge} tone="warn"><${Icon} name="hand" size="sm" /> ${waiting} waiting<//>`}<a class="btn sm" href=${PAGE}>Open inspector</a>`}>
    <div class="llm-summary">
      <div><b class="mono">${list[0].provider.model || "?"}</b><span class="muted small">model</span></div>
      <div><b>${conversations}</b><span class="muted small">conversations</span></div>
      <div><b>${num(usage.calls)}</b><span class="muted small">LLM calls</span></div>
      <div><b>${tokens(usage.tokens)}</b><span class="muted small">tokens${usage.cost ? ` · ${cost(usage.cost)}` : ""}</span></div>
    </div>
    ${!compact && last.length > 0 && html`<div class="llm-last">${last.map((e) => html`<${EventRow} key=${e.id} event=${e} />`)}</div>`}
  <//>`;
}

export function setup(spade) {
  const module = spade.extension.module;
  const base = module.replace(/\/[^/?]*(\?.*)?$/, "");
  const version = module.includes("?") ? module.slice(module.indexOf("?")) : "";
  if (!document.querySelector("link[data-llm]")) {
    const link = document.createElement("link");
    link.rel = "stylesheet";
    link.href = `${base}/llm.css${version}`;
    link.dataset.llm = "";
    document.head.appendChild(link);
  }
  spade.registerEventKind("llm.", describe);
  // Shown only if the behaviour is one of the LLM behaviours of the agent
  spade.registerBehaviourPanel(() => true, ({ behaviour }) => html`<${Summary} behaviourId=${behaviour.id} />`);
  spade.registerDashboardCard(() => html`<${Summary} compact />`);
}
