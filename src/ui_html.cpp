#include "ui_html.hpp"

namespace q4m {

namespace {

// NOTE: keep this page free of "://" (no absolute URLs at all) and of any
// HTML-injection sink; tests/test_slice4.mm audits both.
constexpr std::string_view kHtml = R"QWEN4UI(<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="referrer" content="no-referrer">
<link rel="icon" href="data:,">
<title>qwen4-metal &middot; Private Chat</title>
<style>
:root {
  --bg: #0b0e13; --panel: #11161d; --panel2: #161c25; --border: #263040; --text: #e4e9f0;
  --muted: #8b97a8; --accent: #5aa9ff; --ok: #3fb950; --warn: #d29922; --bad: #f85149;
  --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
}
* { box-sizing: border-box; }
html, body { height: 100%; margin: 0; }
body {
  background: var(--bg); color: var(--text); display: flex; flex-direction: column;
  font: 14px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
}
header {
  display: flex; align-items: center; gap: 12px; flex-wrap: wrap; padding: 10px 16px;
  background: var(--panel); border-bottom: 1px solid var(--border);
}
.brand { font-weight: 600; letter-spacing: .2px; }
.brand .sub { color: var(--muted); font-weight: 400; margin-left: 6px; }
.pill {
  margin-left: auto; display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
  padding: 4px 12px; border: 1px solid var(--border); border-radius: 999px; background: var(--panel2);
  font: 12px var(--mono); color: var(--muted);
}
.pill b { color: var(--text); font-weight: 500; }
.dot { width: 8px; height: 8px; border-radius: 50%; background: var(--muted); display: inline-block; }
.dot.loaded { background: var(--ok); } .dot.busy { background: var(--accent); } .dot.idle { background: var(--warn); }
.sep { opacity: .5; }
main { flex: 1; overflow-y: auto; padding: 16px; display: flex; flex-direction: column; gap: 14px; }
.empty { color: var(--muted); text-align: center; margin-top: 12vh; }
.turn { display: flex; flex-direction: column; gap: 8px; max-width: 980px; width: 100%; margin: 0 auto; }
.user {
  align-self: flex-end; max-width: 85%; background: #1b2a40; border: 1px solid #23395a; border-radius: 10px;
  padding: 8px 12px; white-space: pre-wrap; word-wrap: break-word;
}
.assistant {
  background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px;
}
details.reasoning { border-left: 2px solid var(--border); padding-left: 10px; margin-bottom: 8px; }
details.reasoning summary { cursor: pointer; color: var(--muted); font-size: 12px; user-select: none; }
.rbody { color: var(--muted); white-space: pre-wrap; word-wrap: break-word; font-size: 13px; margin-top: 4px; }
.answer { white-space: pre-wrap; word-wrap: break-word; }
.answer.pending::after { content: "\258D"; color: var(--accent); animation: blink 1s steps(1) infinite; }
@keyframes blink { 50% { opacity: 0; } }
.meta { margin-top: 6px; color: var(--muted); font: 11px var(--mono); }
.error { color: var(--bad); }
.cutoff {
  margin-top: 6px; padding: 4px 8px; border-left: 2px solid var(--warn); color: var(--warn); font-size: 12px;
}
select {
  background: var(--bg); color: var(--text); border: 1px solid var(--border); border-radius: 6px;
  padding: 3px 6px; font: 12px var(--mono);
}
select:focus { outline: none; border-color: var(--accent); }
.composer { border-top: 1px solid var(--border); background: var(--panel); padding: 10px 16px; }
.composer-inner { max-width: 980px; margin: 0 auto; display: flex; flex-direction: column; gap: 8px; }
textarea {
  width: 100%; resize: vertical; background: var(--bg); color: var(--text); border: 1px solid var(--border);
  border-radius: 8px; padding: 8px 10px; font: inherit;
}
textarea:focus { outline: none; border-color: var(--accent); }
details.sys summary { cursor: pointer; color: var(--muted); font-size: 12px; user-select: none; }
details.sys textarea { margin-top: 6px; }
.row { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.spacer { flex: 1; }
.hint { color: var(--muted); font-size: 12px; }
label.toggle { display: flex; align-items: center; gap: 6px; color: var(--muted); cursor: pointer; user-select: none; }
button {
  background: var(--panel2); color: var(--text); border: 1px solid var(--border); border-radius: 7px;
  padding: 6px 14px; font: inherit; cursor: pointer;
}
button:hover:not(:disabled) { border-color: var(--accent); }
button:disabled { opacity: .45; cursor: default; }
button.primary { background: #1f6feb; border-color: #1f6feb; }
button.danger:hover:not(:disabled) { border-color: var(--bad); }
footer {
  display: flex; gap: 18px; flex-wrap: wrap; padding: 6px 16px; border-top: 1px solid var(--border);
  background: var(--panel2); font: 11px var(--mono); color: var(--muted);
}
footer b { color: var(--text); font-weight: 500; }
footer b#t-ctx.warn { color: var(--warn); }
button.apply { margin-top: 8px; font-size: 12px; padding: 4px 10px; }
</style>
</head>
<body>
<header>
  <div class="brand">qwen4-metal<span class="sub">Private Chat</span></div>
  <div class="pill" id="pill">
    <span class="dot" id="dot"></span>
    <b id="pill-model">&hellip;</b><span class="sep">&bull;</span>
    <span id="pill-profile">&hellip;</span><span class="sep">&bull;</span>
    <span id="pill-state">connecting&hellip;</span><span class="sep">&bull;</span>
    <span>127.0.0.1 only &bull; Zero logging</span>
  </div>
</header>
<main id="log"><div class="empty" id="empty">Everything stays on this machine: the conversation lives in RAM only and is never written to disk or logs.</div></main>
<section class="composer">
  <div class="composer-inner">
    <details class="sys" id="sys-wrap">
      <summary>System prompt</summary>
      <textarea id="system" rows="2" placeholder="Optional system prompt (changing it starts a fresh conversation)"></textarea>
    </details>
    <textarea id="input" rows="3" placeholder="Message&hellip;  Enter or Cmd/Ctrl+Enter to send, Shift+Enter for a newline, Esc to stop"></textarea>
    <div class="row">
      <label class="toggle">Thinking
        <select id="think" title="Reasoning effort">
          <option value="off">Off</option><option value="low">Low</option>
          <option value="high" selected>High</option><option value="xhigh">XHigh</option>
        </select></label>
      <label class="toggle" for="max-tokens">Max tokens
        <select id="max-tokens" title="Tokens generated per reply (reasoning included)">
          <option value="512">512</option>
          <option value="1024">1024</option>
          <option value="2048">2048</option>
          <option value="4096" selected>4096</option>
          <option value="8192">8192</option>
        </select>
      </label>
      <span class="hint" id="hint"></span>
      <span class="spacer"></span>
      <button id="send" class="primary">Send</button>
      <button id="cont" disabled title="Continue a reply that hit the token limit (thinking off)">Continue</button>
      <button id="handoff" disabled title="Ask for a short Handoff Spec you can load as the system prompt">Handoff</button>
      <button id="stop" disabled>Stop</button>
      <button id="reset">Reset</button>
      <button id="unload" class="danger">Unload GPU</button>
    </div>
  </div>
</section>
<footer>
  <span>prefill <b id="t-prefill">&ndash;</b> tok/s</span>
  <span>decode <b id="t-decode">&ndash;</b> tok/s</span>
  <span>GPU resident <b id="t-gpu">&ndash;</b> MB</span>
  <span>NVMe Engram <b id="t-rows">&ndash;</b> rows / <b id="t-emb">&ndash;</b> MB</span>
  <span>ctx <b id="t-ctx">&ndash;</b></span>
  <span>idle unload <b id="t-idle">&ndash;</b></span>
</footer>
<script>
(function () {
  'use strict';
  var $ = function (id) { return document.getElementById(id); };
  var log = $('log'), input = $('input'), sendBtn = $('send'), stopBtn = $('stop');
  var resetBtn = $('reset'), unloadBtn = $('unload'), thinkBox = $('think'), sysBox = $('system');
  var maxTokSel = $('max-tokens'), maxTokSynced = false;
  var healthEffortSynced = false;
  var contBtn = $('cont'), handoffBtn = $('handoff'), sysWrap = $('sys-wrap');
  var busy = false, current = null, health = null, pollTimer = 0;
  var lastPrefill = null, lastDecode = null;
  // Most recent completed turn (Continue) and hint ownership (80% warning).
  var lastFinish = null, lastNPast = 0, lastMaxCtx = 0, hintErr = false, ctxHint = false;
  var CONTINUE_PROMPT = 'Continue directly from where you stopped without repeating.';
  var HANDOFF_PROMPT = 'Write a concise <=20-line Handoff Spec listing: 1) completed work and files, ' +
    '2) exact symbol/function names, 3) next steps remaining. No extra prose.';
  var RESET_BANNER = 'Context limit reached: previous conversation history was cleared before this reply.';
  var CTX_HINT = 'Context >= 80% full — use Handoff or Reset soon';

  function el(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined && text !== null) e.textContent = String(text);
    return e;
  }
  function mb(bytes) { return (Number(bytes || 0) / 1048576).toFixed(1); }
  function rate(x) { return (x === null || x === undefined) ? '–' : Number(x).toFixed(1); }
  function setText(id, v) { $(id).textContent = String(v); }

  function setBusy(b) {
    busy = b;
    sendBtn.disabled = b; stopBtn.disabled = !b; resetBtn.disabled = b; unloadBtn.disabled = b;
    maxTokSel.disabled = b;
    thinkBox.disabled = b;
    updateActions();
  }

  // Continue: the last completed turn hit the token limit and context room
  // remains (gated on the authoritative done-event counts). Handoff: there
  // is a conversation to summarize.
  function updateActions() {
    contBtn.disabled = !(!busy && lastFinish === 'length' && lastNPast < lastMaxCtx);
    handoffBtn.disabled = !(!busy && health && health.n_past > 0);
  }

  // Selects the server's --max-tokens default once (adding it as an option
  // when it is not one of the presets).
  function syncMaxTokens(v) {
    var n = Math.floor(Number(v));
    if (!(n > 0)) return;
    var want = String(n), found = false;
    for (var i = 0; i < maxTokSel.options.length; ++i) {
      if (maxTokSel.options[i].value === want) found = true;
    }
    if (!found) {
      var opt = el('option', null, want + ' (server default)');
      opt.value = want;
      maxTokSel.appendChild(opt);
    }
    maxTokSel.value = want;
  }
  // isErr: an error hint, which the 80% context warning never overwrites.
  function hint(msg, isErr) {
    hintErr = Boolean(isErr && msg);
    ctxHint = false;
    setText('hint', msg || '');
  }
  function scrollDown() { log.scrollTop = log.scrollHeight; }

  async function postJSON(path, body) {
    var r = await fetch(path, {
      method: 'POST', cache: 'no-store', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body || {})
    });
    var j = null;
    try { j = await r.json(); } catch (e) { j = null; }
    return { status: r.status, ok: r.ok, json: j };
  }

  function newTurn(userText, think) {
    var empty = $('empty');
    if (empty) empty.remove();
    var turn = el('div', 'turn');
    turn.appendChild(el('div', 'user', userText));
    var asst = el('div', 'assistant');
    var det = el('details', 'reasoning');
    det.open = true;
    det.appendChild(el('summary', null, 'Reasoning'));
    var rbody = el('div', 'rbody');
    det.appendChild(rbody);
    det.hidden = true;
    var ans = el('div', 'answer pending');
    var meta = el('div', 'meta');
    asst.appendChild(det); asst.appendChild(ans); asst.appendChild(meta);
    turn.appendChild(asst);
    log.appendChild(turn);
    scrollDown();
    return { asst: asst, det: det, rbody: rbody, ans: ans, meta: meta, text: '', think: think, collapsed: false,
             autoReset: false, resetNote: null, handoff: false, applyBtn: null };
  }

  // Persistent banner: the server cleared the history to fit this reply.
  function showAutoReset(t) {
    if (t.resetNote) return;
    t.resetNote = el('div', 'cutoff', RESET_BANNER);
    t.asst.insertBefore(t.resetNote, t.meta);
  }

  // Handoff turn finished: one click loads the spec as the system prompt and
  // starts a clean context (0 / max_ctx).
  function attachApply(t) {
    var handoffAnswer = split(t.text, t.think).answer.replace(/^\s+/, '').replace(/\s+$/, '');
    if (t.applyBtn || handoffAnswer.length === 0) return;
    var b = el('button', 'apply', 'Apply to System & Reset');
    b.addEventListener('click', async function () {
      if (!(await resetConv())) return;
      sysBox.value = handoffAnswer;
      sysWrap.open = true;
    });
    t.applyBtn = b;
    t.asst.appendChild(b);
  }

  // Splits raw model text into the <think> reasoning and the final answer.
  // With thinking on, the prompt already opened "<think>", so the stream
  // starts inside the reasoning block.
  function split(raw, startInside) {
    var s = raw, inside = startInside;
    var lead = s.replace(/^\s+/, '');
    if (lead.indexOf('<think>') === 0) { s = lead.slice(7); inside = true; }
    if (!inside) return { reasoning: '', answer: s };
    var k = s.indexOf('</think>');
    if (k < 0) return { reasoning: s, answer: '', open: true };
    return { reasoning: s.slice(0, k), answer: s.slice(k + 8).replace(/^\n+/, '') };
  }

  function render(t) {
    var parts = split(t.text, t.think);
    var reasoning = parts.reasoning.replace(/^\n+/, '').replace(/\s+$/, '');
    t.rbody.textContent = reasoning;
    t.det.hidden = reasoning.length === 0;
    t.ans.textContent = parts.answer;
    if (!t.collapsed && parts.answer.length > 0 && !parts.open) { t.det.open = false; t.collapsed = true; }
  }

  function showError(t, msg) {
    t.ans.classList.remove('pending');
    var e = el('div', 'error', msg);
    t.ans.parentNode.insertBefore(e, t.meta);
  }

  function handleEvent(t, raw) {
    var ev = 'message', data = '';
    raw.split('\n').forEach(function (line) {
      if (line.indexOf('event:') === 0) ev = line.slice(6).trim();
      else if (line.indexOf('data:') === 0) data += line.slice(5).replace(/^ /, '');
    });
    var j;
    try { j = JSON.parse(data); } catch (e) { return; }
    if (ev === 'token') {
      t.text += String(j.text || '');
      render(t);
      scrollDown();
    } else if (ev === 'status') {
      t.autoReset = Boolean(j.auto_reset);
      if (t.autoReset) showAutoReset(t);
      t.meta.textContent = (j.auto_reset ? 'context full: conversation reset; ' : '') +
        'prefill ' + j.prompt_tokens + ' tok' + (j.reloaded ? ' (model reloaded)' : '') + '…';
    } else if (ev === 'done') {
      t.ans.classList.remove('pending');
      // Never lose a reset reported by the status event.
      t.autoReset = Boolean(j.auto_reset) || t.autoReset;
      lastPrefill = j.prefill_tps; lastDecode = j.decode_tps;
      lastFinish = String(j.finish); lastNPast = Number(j.n_past || 0); lastMaxCtx = Number(j.max_ctx || 0);
      var why = j.finish === 'stop' ? '' : ' • ' + j.finish;
      var cut = null;
      if (j.finish === 'length') {
        var ctxFull = Number(j.n_past) >= Number(j.max_ctx);
        var limit = ctxFull ? 'context limit' : 'max_tokens limit';
        if (split(t.text, t.think).open) {
          cut = 'Stopped at ' + limit + ' during Reasoning (before final answer) — ' +
            (ctxFull ? 'reset the conversation or set Thinking to Off' : 'raise Max tokens or set Thinking to Off');
          why = ' • hit ' + limit + ' inside reasoning';
        } else {
          why = ' • hit ' + limit + (ctxFull ? ' (reset the conversation)' : ' (raise Max tokens or continue)');
        }
      }
      t.meta.textContent = j.prompt_tokens + ' prompt + ' + j.completion_tokens + ' generated tok • prefill ' +
        rate(j.prefill_tps) + ' tok/s • decode ' + rate(j.decode_tps) + ' tok/s • ctx ' + j.n_past + '/' +
        j.max_ctx + why + (t.autoReset ? ' • context reset' : '');
      render(t);
      if (t.autoReset) showAutoReset(t);
      if (cut !== null) {
        var note = el('div', 'cutoff', cut);
        t.ans.parentNode.insertBefore(note, t.meta);
      }
      if (t.handoff && j.finish === 'stop' && !t.autoReset && !split(t.text, t.think).open) attachApply(t);
    } else if (ev === 'error') {
      lastFinish = null;
      showError(t, String(j.error || 'generation failed'));
    }
    return ev === 'done' || ev === 'error';
  }

  // opts (all optional): message (instead of the input box), think,
  // maxTokens, handoff (attach "Apply to System & Reset" when done).
  async function send(opts) {
    opts = opts || {};
    var fromInput = opts.message === undefined;
    var msg = fromInput ? input.value : String(opts.message);
    if (busy || msg.trim().length === 0) return;
    var effort = opts.think === false ? 'off' : (thinkBox.value || 'high');
    var think = effort !== 'off';
    var body = { message: msg, think: think, reasoning_effort: effort, max_tokens: Number(maxTokSel.value) };
    if (opts.maxTokens) body.max_tokens = Number(opts.maxTokens);
    if (sysBox.value.trim().length > 0) body.system = sysBox.value;
    setBusy(true);
    hint('');
    if (fromInput) input.value = '';
    var t = newTurn(msg, think);
    t.handoff = Boolean(opts.handoff);
    current = t;
    try {
      var r = await fetch('/api/chat', {
        method: 'POST', cache: 'no-store', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body)
      });
      if (!r.ok) {
        var j = null;
        try { j = await r.json(); } catch (e) { j = null; }
        showError(t, (j && j.error) ? String(j.error) : ('request failed (' + r.status + ')'));
        return;
      }
      var sawTerminal = false;
      var reader = r.body.getReader(), dec = new TextDecoder(), buf = '';
      for (;;) {
        var chunk = await reader.read();
        if (chunk.done) break;
        buf += dec.decode(chunk.value, { stream: true });
        var i;
        while ((i = buf.indexOf('\n\n')) >= 0) {
          if (handleEvent(t, buf.slice(0, i))) sawTerminal = true;
          buf = buf.slice(i + 2);
        }
      }
      if (!sawTerminal) showError(t, 'stream ended unexpectedly before completion');
    } catch (e) {
      showError(t, String((e && e.message) || e));
    } finally {
      t.ans.classList.remove('pending');
      current = null;
      setBusy(false);
      poll();
      input.focus();
    }
  }

  async function stop() {
    if (!busy) return;
    try { await postJSON('/api/stop', {}); } catch (e) { hint('stop failed', true); }
  }

  async function resetConv() {
    if (busy) return false;
    setBusy(true);
    var r;
    try { r = await postJSON('/api/reset', {}); }
    catch (e) { hint('reset failed', true); return false; }
    finally { setBusy(false); }
    if (r.ok) {
      while (log.firstChild) log.removeChild(log.firstChild);
      log.appendChild(el('div', 'empty', 'Conversation reset. Nothing was kept.'));
      hint('');
      lastFinish = null;
      updateActions();
    } else {
      hint((r.json && r.json.error) ? String(r.json.error) : 'reset failed', true);
    }
    poll();
    return r.ok;
  }

  async function unload() {
    if (busy) return;
    var r = await postJSON('/api/unload', {});
    if (r.ok) { lastFinish = null; updateActions(); }
    hint(r.ok ? 'GPU memory released; the next message reloads the model.' :
      ((r.json && r.json.error) ? String(r.json.error) : 'unload failed'), !r.ok);
    poll();
  }

  function continueReply() {
    if (contBtn.disabled) return;
    send({ message: CONTINUE_PROMPT, think: false });
  }

  function handoff() {
    if (handoffBtn.disabled) return;
    send({ message: HANDOFF_PROMPT, think: false, maxTokens: 1024, handoff: true });
  }

  function renderHealth(h) {
    health = h;
    if (!healthEffortSynced && h.reasoning_effort) {
      thinkBox.value = h.reasoning_effort;
      healthEffortSynced = true;
    }
    if (!maxTokSynced && h.max_tokens) { syncMaxTokens(h.max_tokens); maxTokSynced = true; }
    setText('pill-model', h.model || 'model');
    setText('pill-profile', h.profile || 'custom');
    var dot = $('dot');
    dot.className = 'dot';
    var state;
    if (h.busy) { state = h.loaded ? 'Generating' : 'Loading…'; dot.classList.add('busy'); }
    else if (h.loaded) { state = 'Loaded ' + mb(h.gpu_resident_bytes) + ' MB'; dot.classList.add('loaded'); }
    else { state = 'Unloaded (idle)'; dot.classList.add('idle'); }
    setText('pill-state', state);
    setText('t-prefill', rate(lastPrefill !== null ? lastPrefill : h.last_prefill_tps));
    setText('t-decode', rate(lastDecode !== null ? lastDecode : h.last_decode_tps));
    setText('t-gpu', mb(h.gpu_resident_bytes));
    setText('t-rows', String(h.engram_rows_read || 0));
    setText('t-emb', mb(h.engram_bytes_read));
    setText('t-ctx', (h.n_past || 0) + ' / ' + (h.max_ctx || 0));
    // 80% context warning (amber ctx + hint; never over an error hint).
    var nearFull = h.max_ctx > 0 && h.n_past * 5 >= h.max_ctx * 4;
    if (nearFull) $('t-ctx').classList.add('warn'); else $('t-ctx').classList.remove('warn');
    if (nearFull && !busy && !hintErr) {
      setText('hint', CTX_HINT);
      ctxHint = true;
    } else if (ctxHint) {
      setText('hint', '');
      ctxHint = false;
    }
    // An idle unload dropped the conversation: nothing left to continue.
    if (!h.loaded && !h.busy) lastFinish = null;
    updateActions();
    var idle;
    if (!h.idle_unload_sec) idle = 'off';
    else if (!h.loaded) idle = 'unloaded';
    else if (h.busy) idle = 'paused (busy)';
    else idle = 'in ' + Math.max(0, Math.ceil(h.idle_unload_sec - h.idle_seconds)) + ' s';
    setText('t-idle', idle);
  }

  async function poll() {
    clearTimeout(pollTimer);
    try {
      var r = await fetch('/health', { cache: 'no-store' });
      if (r.ok) renderHealth(await r.json());
      else setText('pill-state', 'server error');
    } catch (e) {
      setText('pill-state', 'offline');
      $('dot').className = 'dot';
    }
    pollTimer = setTimeout(poll, 1000);
  }

  sendBtn.addEventListener('click', function () { send(); });
  contBtn.addEventListener('click', continueReply);
  handoffBtn.addEventListener('click', handoff);
  stopBtn.addEventListener('click', stop);
  resetBtn.addEventListener('click', resetConv);
  unloadBtn.addEventListener('click', unload);
  thinkBox.addEventListener('change', function () { healthEffortSynced = true; });
  input.addEventListener('keydown', function (e) {
    if (e.key === 'Enter' && (e.metaKey || e.ctrlKey || !e.shiftKey)) { e.preventDefault(); send(); }
  });
  document.addEventListener('keydown', function (e) {
    if (e.key === 'Escape') { e.preventDefault(); stop(); }
  });
  setBusy(false);
  poll();
  input.focus();
})();
</script>
</body>
</html>
)QWEN4UI";

}  // namespace

std::string_view private_chat_html() { return kHtml; }

}  // namespace q4m
