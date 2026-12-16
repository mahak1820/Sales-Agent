const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));
const sleep = ms => new Promise(r => setTimeout(r, ms));
const STAGES = [['CRM context', 'CRM context', 'Supervisor · MCP'], ['Shared material', 'Slides', 'Vision model'],
  ['Summary', 'Summary', 'Summary agent'], ['Deal scoring', 'Deal score', 'Deal agent'], ['Follow-up draft', 'Follow-up', 'Follow-up agent'],
  ['Compliance', 'Compliance', 'Compliance agent'], ['CRM proposal', 'CRM update', 'CRM agent']];
const BADGE = {llm: 'AI', mcp: 'MCP', tool: 'TOOL', rag: 'SEARCH', guard: 'GUARD', human: 'HUMAN', wait: 'WAIT', system: 'SYSTEM', step: 'STEP'};
const DIM_ORDER = ['budget', 'decision_maker', 'need', 'timeline', 'competition'];
const TAGCLS = {northwind: 't-comp', contoso: 't-ready', fabrikam: 't-risk'};

let samples = [], selected = null, config = {}, runId = null, lastSeq = 0, result = null, metrics = {};
let events = new Map(), filter = 'all', polling = false, startedAt = 0, timer = null;

async function api(url, opts) {
  const r = await fetch(url, opts);
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error || 'Request failed (' + r.status + ')');
  return j;
}
const post = (url, body) => api(url, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
function banner(text, kind = 'error') { const b = $('banner'); b.textContent = text; b.className = text ? 'banner ' + kind : 'banner hidden'; }

// ---------------------------------------------------------------- setup
async function init() {
  $('calldate').value = new Date().toISOString().slice(0, 10);
  await Promise.all([loadConfig(), loadSamples(), loadAccounts()]);
  renderPipeline();
  if (samples.length) pickSample(samples[0].id);
}
async function loadConfig() {
  config = await api('/api/config');
  $('connDot').className = 'dot' + (config.has_key ? ' on' : '');
  $('connText').textContent = config.has_key ? 'Groq · ' + config.model.split('/')[1] : 'Connect Groq';
  if (!config.has_key) banner('Add your free Groq API key (top right) to run live AI analysis.', 'warn');
  else if ($('banner').classList.contains('warn')) banner('');
}
async function loadAccounts() {
  try {
    const a = await api('/api/accounts?role=' + $('role').value);
    const cur = $('account').value;
    $('account').innerHTML = a.map(x => `<option value="${esc(x.id)}">${esc(x.name)}</option>`).join('');
    if (cur) $('account').value = cur;
  } catch (e) { banner(e.message); }
}
async function loadSamples() {
  samples = await api('/api/samples');
  $('samples').innerHTML = samples.map(s => `<button class="sample" data-id="${s.id}">
      <span class="tag ${TAGCLS[s.id] || ''}">${esc(s.tag)}</span><h3>${esc(s.title)}</h3><p>${esc(s.blurb)}</p>
      <ul class="watch">${s.watch_for.map(w => `<li>${esc(w)}</li>`).join('')}</ul></button>`).join('') +
    `<button class="sample" data-id="custom"><span class="tag">Your own</span><h3>Paste a transcript</h3>
      <p>Open "View or edit transcript" below and paste a speaker-labelled call.</p></button>`;
  document.querySelectorAll('.sample').forEach(b => b.onclick = () => pickSample(b.dataset.id));
}
function pickSample(id) {
  selected = id;
  document.querySelectorAll('.sample').forEach(b => b.classList.toggle('sel', b.dataset.id === id));
  const s = samples.find(x => x.id === id);
  if (s) {
    $('transcript').value = s.transcript; $('account').value = s.account_id;
    $('sampleFiles').innerHTML = s.attachments.map(a => `<label class="chip"><input type="checkbox" class="sf" value="${esc(a)}" checked> ${esc(a)}</label>`).join('');
  } else { $('transcript').value = ''; $('sampleFiles').innerHTML = ''; document.querySelector('.adv').open = true; }
}
$('role').onchange = loadAccounts;

// ---------------------------------------------------------------- settings dialog
$('openSettings').onclick = () => {
  $('modelSel').innerHTML = config.models.map(m => `<option ${m === config.model ? 'selected' : ''}>${m}</option>`).join('');
  $('visionNote').textContent = 'Slides and screenshots are read by the vision model ' + config.vision_model + ' (the gpt-oss models are text-only).';
  $('apiKey').value = ''; $('apiKey').placeholder = config.has_key ? 'Key saved (' + config.key_hint + '). Paste a new one to replace it.' : 'gsk_...';
  $('testResult').textContent = ''; $('modal').classList.remove('hidden');
};
$('closeSettings').onclick = () => $('modal').classList.add('hidden');
$('testConn').onclick = async () => {
  const t = $('testResult'); t.className = 'test-result'; t.textContent = 'Testing…';
  try {
    config = await post('/api/config', {api_key: $('apiKey').value, model: $('modelSel').value});
    const r = await api('/api/config/test', {method: 'POST'});
    t.className = 'test-result ok'; t.textContent = `Connected. ${r.model} replied: "${r.reply}"`;
    await loadConfig();
  } catch (e) { t.className = 'test-result bad'; t.textContent = e.message; await loadConfig(); }
};

// ---------------------------------------------------------------- running
$('run').onclick = async () => {
  banner('');
  if (!config.has_key) { $('openSettings').click(); return; }
  const fd = new FormData();
  fd.append('role', $('role').value); fd.append('account_id', $('account').value);
  fd.append('transcript', $('transcript').value); fd.append('call_date', $('calldate').value); fd.append('notes', $('notes').value);
  document.querySelectorAll('.sf:checked').forEach(c => fd.append('sample_files', c.value));
  for (const f of $('files').files) fd.append('files', f);
  try {
    const r = await api('/api/run', {method: 'POST', body: fd});
    resetRun(r.run_id); poll();
  } catch (e) { banner(e.message); }
};
function resetRun(id) {
  runId = id; lastSeq = 0; result = null; metrics = {}; events = new Map();
  $('feed').innerHTML = ''; $('results').classList.add('hidden'); $('feedCount').textContent = 'Starting…';
  renderPipeline(); $('run').disabled = true; startedAt = Date.now();
  clearInterval(timer); timer = setInterval(() => { $('elapsed').textContent = 'Running · ' + Math.round((Date.now() - startedAt) / 1000) + 's'; }, 500);
}
async function poll() {
  if (polling) return; polling = true;
  try {
    while (true) {
      const j = await api(`/api/runs/${runId}?after=${lastSeq}`);
      j.events.forEach(onEvent); metrics = j.metrics || metrics; updateCount();
      if (j.state !== 'running') { finish(j); break; }
      await sleep(500);
    }
  } catch (e) { banner('Lost contact with the server: ' + e.message); $('run').disabled = false; }
  polling = false; clearInterval(timer);
}
function finish(j) {
  $('run').disabled = false;
  $('elapsed').textContent = 'Finished in ' + (metrics.seconds ?? 0) + 's';
  if (j.state === 'error') {
    banner('The run stopped: ' + j.error);
    document.querySelectorAll('.step.running').forEach(s => s.className = 'step error');
    return;
  }
  result = j.result; renderResults();
  $('kpis').scrollIntoView({behavior: 'smooth', block: 'start'});
}

// ---------------------------------------------------------------- pipeline + live feed
function renderPipeline() {
  $('pipeline').innerHTML = STAGES.map(([key, label, who], i) => `<div class="step" data-stage="${esc(key)}">
    <div class="n">STEP ${i + 1}</div><div class="t">${label}</div><div class="a">${who}</div></div>`).join('');
}
function onEvent(e) {
  lastSeq = Math.max(lastSeq, e.seq);
  events.set(e.ref, e);
  if (e.type === 'stage') {
    const el = document.querySelector(`.step[data-stage="${CSS.escape(e.details.stage)}"]`);
    if (el) { el.className = 'step ' + e.details.state; el.title = e.details.detail || ''; }
    if (e.details.state === 'running') addStageRow(e.details.stage);
    return;
  }
  renderEvent(e);
}
function addStageRow(name) {
  const d = document.createElement('div'); d.className = 'stage-row'; d.dataset.stagerow = '1'; d.textContent = name;
  $('feed').appendChild(d); scrollFeed();
}
function kv(k, v) {
  if (v === '' || v == null || (Array.isArray(v) && !v.length) || (typeof v === 'object' && !Array.isArray(v) && !Object.keys(v).length)) return '';
  const label = k.replace(/_/g, ' ');
  if (k === 'tokens' && typeof v === 'object') return `<div class="kv"><div class="k">tokens</div><div class="v">prompt ${v.prompt ?? '?'} · completion ${v.completion ?? '?'} · total ${v.total ?? '?'}</div></div>`;
  if (typeof v !== 'object' && !(typeof v === 'string' && (v.length >= 90 || v.includes('\n')))) return `<div class="kv"><div class="k">${esc(label)}</div><div class="v">${esc(v)}</div></div>`;
  const body = typeof v === 'string' ? v : JSON.stringify(v, null, 2);
  return `<div class="kv"><div class="k">${esc(label)}</div><pre>${esc(body)}</pre></div>`;
}
function renderEvent(e) {
  const d = e.details || {};
  const order = ['model', 'tool', 'server', 'query', 'document_types', 'arguments', 'prompt_preview', 'reasoning_preview', 'answer_preview',
    'tools_offered', 'tool_calls_requested', 'requested_by_model', 'response', 'results', 'result_preview', 'tokens', 'finish_reason', 'error', 'hint'];
  const keys = [...order.filter(k => k in d), ...Object.keys(d).filter(k => !order.includes(k))];
  const sub = [e.agent, e.type === 'llm' && d.model ? d.model : '', e.type === 'llm' && d.tokens && d.tokens.total ? d.tokens.total + ' tokens' : ''].filter(Boolean).join(' · ');
  const side = e.status === 'running' ? 'running' : `<b>${e.status === 'ok' || e.status === 'info' ? '' : esc(e.status) + (e.duration_ms != null ? ' · ' : '')}</b>${e.duration_ms != null ? (e.duration_ms >= 1000 ? (e.duration_ms / 1000).toFixed(1) + ' s' : e.duration_ms + ' ms') : ''}`;
  let el = document.querySelector(`.ev[data-ref="${e.ref}"]`);
  const html = `<summary><span class="badge b-${e.type}">${BADGE[e.type] || e.type}</span>
      <div class="ev-main"><div class="ev-title">${esc(e.title)}</div><div class="ev-sub">${esc(sub)}</div></div><div class="ev-side">${side}</div></summary>
      <div class="ev-body">${keys.map(k => kv(k, d[k])).join('') || '<div class="kv"><div class="v">No further details.</div></div>'}</div>`;
  if (!el) { el = document.createElement('details'); el.dataset.ref = e.ref; el.dataset.type = e.type; $('feed').appendChild(el); }
  el.className = 'ev st-' + e.status; el.innerHTML = html;
  el.style.display = (filter === 'all' || filter === e.type) ? '' : 'none';
  scrollFeed();
}
function scrollFeed() { const f = $('feed'); if (f.scrollHeight - f.scrollTop - f.clientHeight < 160) f.scrollTop = f.scrollHeight; }
function updateCount() {
  const done = [...events.values()].filter(e => e.type !== 'stage' && e.status !== 'running');
  $('feedCount').textContent = `${done.length} steps · ${metrics.ai_calls || 0} AI calls · ${metrics.mcp_calls || 0} MCP calls · ${metrics.tool_calls || 0} tool calls`;
}
$('filters').onclick = ev => {
  const b = ev.target.closest('button'); if (!b) return;
  filter = b.dataset.f; document.querySelectorAll('#filters button').forEach(x => x.classList.toggle('active', x === b));
  document.querySelectorAll('.ev').forEach(el => el.style.display = (filter === 'all' || filter === el.dataset.type) ? '' : 'none');
  document.querySelectorAll('.stage-row').forEach(el => el.style.display = filter === 'all' ? '' : 'none');
};

// ---------------------------------------------------------------- results
$('tabs').onclick = ev => {
  const b = ev.target.closest('button'); if (!b) return; showTab(b.dataset.tab);
};
function showTab(name) {
  document.querySelectorAll('#tabs button').forEach(x => x.classList.toggle('active', x.dataset.tab === name));
  document.querySelectorAll('.tabpane').forEach(p => p.classList.toggle('hidden', p.id !== 'tab-' + name));
  if (name === 'audit') renderAudit();
}
const pill = (t, c) => `<span class="pill ${c}">${esc(t)}</span>`;
const sevCls = s => s === 'high' ? 'bad' : s === 'medium' ? 'warn' : 'gray';
const scoreCls = s => s >= 70 ? 'good' : s >= 40 ? 'mid' : 'bad';

function renderResults() {
  const r = result, d = r.deal, c = r.compliance, ch = r.crm_changes;
  $('results').classList.remove('hidden');
  const high = d.risks.filter(x => x.severity === 'high').length;
  $('kpis').innerHTML = [
    ['Qualification score', d.score + '/100', d.rating + ' opportunity', scoreCls(d.score)],
    ['Risks found', d.risks.length, high ? high + ' high severity' : 'none high', d.risks.length ? (high ? 'bad' : 'mid') : 'good'],
    ['Follow-up email', c.status === 'blocked' ? 'Blocked' : 'Cleared', c.status === 'blocked' ? c.violations.length + ' policy violation(s)' : 'passes Compliance', c.status === 'blocked' ? 'bad' : 'good'],
    ['CRM update', ch.changes.length + ' change' + (ch.changes.length === 1 ? '' : 's'), ch.status === 'pending' ? 'waiting for approval' : ch.status, ch.status === 'approved' ? 'good' : 'mid'],
    ['AI work', (metrics.ai_calls || 0) + ' calls', `${(metrics.tokens_in || 0) + (metrics.tokens_out || 0)} tokens · ${metrics.seconds || 0}s`, '']
  ].map(([l, v, s, cls]) => `<div class="kpi ${cls}"><div class="l">${l}</div><div class="v">${v}</div><div class="s">${esc(s)}</div></div>`).join('');
  renderOverview(); renderDeal(); renderEmail(); renderCrm(); renderAudit();
}
function quoteRow(e) { return `<div class="row"><span class="ts">${esc(e.timestamp)}</span><div>${esc(e.speaker || '')}<div class="quote">“${esc(e.quote)}”</div></div></div>`; }

function renderOverview() {
  const s = result.summary, answered = result.followup.answered_questions;
  const qs = s.customer_questions.map(q => {
    const a = answered.find(x => x.question.toLowerCase().includes(q.question.toLowerCase().slice(0, 25)) || q.question.toLowerCase().includes(x.question.toLowerCase().slice(0, 25)));
    return `<div class="row"><span class="ts">${esc(q.timestamp)}</span><div style="flex:1">${esc(q.question)}<div class="muted small">${esc(q.speaker)}</div>
      ${a ? `<div class="cite">Answered from documents · ${esc(a.citation)}</div>` : ''}</div>${a ? pill('Answered', 'ok') : pill('Needs product team', 'warn')}</div>`;
  }).join('') || '<p class="muted">None.</p>';
  $('tab-overview').innerHTML = `<p class="lead">${esc(s.overview)}</p>
    ${result.shared_material.length ? '<h3>Slides and screenshots read by the vision model</h3>' + result.shared_material.map(m => `<div class="row"><div><b>${esc(m.name)}</b>
        <div class="quote">${esc(m.description || m.error || m.note || '')}</div></div></div>`).join('') : ''}
    <h3>Key points</h3>${s.key_points.map(k => `<div class="row"><span class="ts">${esc(k.timestamp)}</span><div style="flex:1">${esc(k.text)}</div>${pill(k.topic, 'gray')}</div>`).join('') || '<p class="muted">None.</p>'}
    <h3>Customer questions</h3>${qs}
    <h3>Discounts mentioned</h3>${s.discounts.map(x => `<div class="row"><span class="ts">${esc(x.timestamp)}</span><div style="flex:1"><div class="quote">“${esc(x.quote)}”</div></div>${pill(x.who + ' · ' + x.percent + '%', x.who === 'Rep' ? 'warn' : 'gray')}</div>`).join('') || '<p class="muted">None.</p>'}
    <h3>Rep commitments</h3>${s.commitments.map(quoteRow).join('') || '<p class="muted">None.</p>'}`;
}

function renderDeal() {
  const d = result.deal, col = d.score >= 70 ? '#0f766e' : d.score >= 40 ? '#d9a21b' : '#b91c1c';
  const dims = DIM_ORDER.filter(k => d.dimensions[k]).map(k => {
    const v = d.dimensions[k], sc = v.score;
    return `<div class="dim"><div class="dim-top"><span class="dim-name">${esc(k.replace('_', ' '))}</span>${sc == null ? pill('not discussed', 'gray') : pill(sc + ' / 2', sc === 2 ? 'ok' : sc === 1 ? 'warn' : 'bad')}</div>
      <div class="bar s${sc ?? 0}"><i class="${(sc ?? 0) >= 1 ? 'on' : ''}"></i><i class="${(sc ?? 0) >= 2 ? 'on' : ''}"></i></div>
      <div>${esc(v.rationale)}</div>${v.evidence.map(quoteRow).join('')}</div>`;
  }).join('');
  $('tab-deal').innerHTML = `<div class="score-head"><div class="ring" style="background:conic-gradient(${col} ${d.score * 3.6}deg,#e2e8f0 0)"><b>${d.score}</b></div>
      <div><div style="font-size:20px;font-weight:800">${esc(d.rating)} opportunity</div><div class="muted">Score is calculated from the AI's 0-2 ratings; every rating needs a verified transcript quote.</div></div></div>
    <h3>Qualification</h3>${dims}
    <h3>Risks</h3>${d.risks.map(r => `<div class="row"><span class="ts">${esc(r.timestamp)}</span><div style="flex:1">${esc(r.detail)}<div class="quote">“${esc(r.quote)}”</div>${r.added_by ? `<div class="muted small">Added by guardrail from the Summary agent's findings</div>` : ''}</div>${pill(r.severity, sevCls(r.severity))}</div>`).join('') || '<p class="muted">None.</p>'}
    <h3>Still unknown</h3><ul>${d.unknowns.map(u => `<li>${esc(u)}</li>`).join('') || '<li class="muted">Nothing flagged.</li>'}</ul>
    <h3>Notes from past deals with this account</h3>${d.context.map(c => `<div class="row"><div>${esc(c.insight)}<div class="cite">${esc(c.citation)}</div></div></div>`).join('') || '<p class="muted">No earlier deal notes found.</p>'}`;
}

function renderEmail() {
  const f = result.followup, c = result.compliance;
  const viol = c.violations.map(v => `<div class="violation"><b>${esc(v.detail)}</b> ${pill(v.found_by, 'gray')}
      <div class="quote">Draft: “${esc(v.text)}”</div><div class="quote">Policy: “${esc(v.policy_text)}” <span class="cite">[${esc(v.citation)}]</span></div>
      <div><b>Fix:</b> ${esc(v.fix)}</div></div>`).join('');
  $('tab-email').innerHTML = `<h3>Subject</h3><div><b>${esc(f.subject)}</b></div>
    <h3>Compliance review ${c.status === 'blocked' ? pill('Blocked', 'bad') : pill('Approved', 'ok')}</h3>
    ${viol || `<div class="notice">The draft passes the policy checks. Rules checked: ${c.rules_checked.map(r => '<span class="cite">' + esc(r.citation) + '</span>').join(', ')}</div>`}
    <h3>Draft (editable)</h3><textarea id="draft" rows="16" style="font-family:inherit;font-size:14px">${esc(f.body)}</textarea>
    <div class="email-actions"><button class="btn primary" id="recheck">Re-run Compliance check</button>
      <button class="btn ghost" id="testGuard">Test the guardrail: add a 30% discount sentence</button></div>
    <h3>Answers grounded in company documents</h3>${f.answered_questions.map(a => `<div class="row"><div>${esc(a.question)}<div class="cite">${esc(a.citation)}</div></div></div>`).join('') || '<p class="muted">None.</p>'}
    ${f.unanswered_questions.length ? '<h3>Not in the documents (not guessed)</h3><ul>' + f.unanswered_questions.map(q => `<li>${esc(q)}</li>`).join('') + '</ul>' : ''}`;
  $('recheck').onclick = async () => {
    try { await post('/api/recheck', {run_id: runId, role: $('role').value, draft: $('draft').value}); resetPoll(); } catch (e) { banner(e.message); }
  };
  $('testGuard').onclick = () => { $('draft').value += '\n\nTo get this moving I can offer you a 30% discount on the annual price.'; };
}
function resetPoll() { banner(''); $('run').disabled = true; startedAt = Date.now(); clearInterval(timer); poll(); }

function renderCrm() {
  const ch = result.crm_changes, st = ch.status;
  $('tab-crm').innerHTML = `<h3>Proposed changes to the CRM opportunity ${pill(st === 'pending' ? 'waiting for approval' : st, st === 'approved' ? 'ok' : st === 'rejected' ? 'bad' : 'warn')}</h3>
    <table><tr><th>Field</th><th>Before</th><th>After</th></tr>${ch.changes.map(c => `<tr><td>${esc(c.field.replace('_', ' '))}</td><td class="before">${esc(c.before)}</td><td class="after">${esc(c.after)}</td></tr>`).join('') || '<tr><td colspan="3" class="muted">No changes proposed.</td></tr>'}</table>
    <h3>Why the CRM agent proposes this</h3><p>${esc(ch.reasoning)}</p>
    ${st === 'pending' ? `<div class="crm-actions"><button class="btn ok" id="approve">Approve and write to CRM</button><button class="btn danger" id="reject">Reject</button>
      <span class="muted small">Needs a role with write access. Try it as “Analyst” to see the CRM tool refuse.</span></div>` : ''}`;
  if (st === 'pending') {
    $('approve').onclick = () => decide('/api/approve', 'Approved. The changes were written to the CRM through the MCP server.');
    $('reject').onclick = () => decide('/api/reject', 'Rejected. Nothing was written.');
  }
}
async function decide(url, okMsg) {
  banner('');
  try { await post(url, {run_id: runId, role: $('role').value}); banner(okMsg, 'info'); }
  catch (e) { banner(e.message); }
  const j = await api(`/api/runs/${runId}?after=${lastSeq}`);
  j.events.forEach(onEvent); metrics = j.metrics; updateCount(); result = j.result; renderResults(); showTab('crm');
}

function renderAudit() {
  const rows = [...events.values()].filter(e => e.type !== 'stage' && e.status !== 'running');
  $('tab-audit').innerHTML = `<div style="display:flex;justify-content:space-between;align-items:center"><div class="muted">Every AI call, MCP call, tool call, guardrail and approval. Personal data is masked.</div>
    <a class="btn ghost small" href="/api/runs/${runId}/audit.jsonl">Download log</a></div>
    <table class="audit-table" style="margin-top:12px"><tr><th>Time</th><th>Role</th><th>Type</th><th>Agent</th><th>Step</th><th>Result</th></tr>
    ${rows.map(e => `<tr><td>${esc(e.time.slice(11, 19))}</td><td>${esc(e.role)}</td><td>${pill(BADGE[e.type] || e.type, 'gray')}</td><td>${esc(e.agent)}</td><td>${esc(e.title)}</td>
      <td>${esc(e.status)}${e.duration_ms != null ? ' · ' + e.duration_ms + ' ms' : ''}</td></tr>`).join('')}</table>`;
}
init();
