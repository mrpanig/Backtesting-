{
'use strict';
const E = window.OptEngine;
const $ = (id) => document.getElementById(id);
const STORE = 'optbt.v1', DATA_STORE = 'optbt.data.v1';
const store = {
  get(k) { try { return JSON.parse(localStorage.getItem(k)); } catch (e) { return null; } },
  set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) { /* kein Speicher */ } }
};
const esc = (s) => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const num = (id) => { const v = parseFloat(String($(id).value).replace(/\s/g, '').replace(',', '.')); return isFinite(v) ? v : 0; };
const nf0 = new Intl.NumberFormat('de-DE', { maximumFractionDigits: 0 });
const nf2 = new Intl.NumberFormat('de-DE', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const pf = new Intl.NumberFormat('de-DE', { style: 'percent', minimumFractionDigits: 1, maximumFractionDigits: 1 });
const money = (v) => isFinite(v) ? nf0.format(v) : '–';
const pct = (v) => isFinite(v) ? pf.format(v) : '–';
const signed = (v, f) => (v > 0 ? '+' : '') + f(v);
const cls = (v) => v > 0 ? 'pos' : v < 0 ? 'neg' : '';

// ---------- Strategie-Vorlagen ----------
const PRESETS = E.PRESETS;

const FIELDS = ['demoYears', 'demoStart', 'demoDrift', 'demoVol', 'demoSeed', 'csvSym', 'provider', 'symbol', 'apikey',
  'preset', 'dte', 'entryWeekday', 'waitDays', 'expiryFriday', 'pt', 'sl', 'closeDte',
  'ivMode', 'hvLookback', 'ivMult', 'ivAdd', 'ivFixed', 'skew', 'r', 'q', 'commission', 'slippage', 'strikeStep',
  'capital', 'units', 'startDate', 'endDate', 'cashInterest',
  'maxPos', 'entryGap', 'ivrMin', 'ivrMax', 'sizing', 'sizePct', 'marginCheck', 'pricing', 'fill', 'doltSym',
  'rData', 'divs', 'earnAvoid', 'widthTol', 'maxLossPerTrade', 'trendSma'];

let legs = PRESETS.csp.legs.map(l => ({ ...l }));
let src = 'demo';
let data = null;
let result = null;
let shown = 30;

// ---------- Beine bearbeiten ----------
function legHTML(L, i) {
  const opt = (v, t, cur) => `<option value="${v}"${String(v) === String(cur) ? ' selected' : ''}>${t}</option>`;
  const refs = legs.map((x, j) => j < i && x.kind !== 'S' ? opt(j + 1, 'Bein ' + (j + 1), L.ref) : '').join('');
  const isOpt = L.kind !== 'S';
  const val = String(L.value ?? '').replace('.', ',');
  return `<div class="leg" data-i="${i}">
    <header>Bein ${i + 1}<button type="button" data-act="del" aria-label="Bein ${i + 1} entfernen">Entfernen</button></header>
    <div class="row">
      <label>Art<select data-k="kind">${opt('C', 'Call', L.kind)}${opt('P', 'Put', L.kind)}${opt('S', 'Aktie', L.kind)}</select></label>
      <label>Richtung<select data-k="side">${opt(1, 'Long', L.side)}${opt(-1, 'Short', L.side)}</select></label>
      <label>${isOpt ? 'Kontrakte' : '× 100 Aktien'}<input data-k="qty" inputmode="numeric" value="${L.qty}"></label>
    </div>
    ${isOpt ? `<div class="row">
      <label>Strike per<select data-k="mode">${opt('delta', 'Delta', L.mode)}${opt('pct', '% zum Kurs', L.mode)}${refs ? opt('width', 'Abstand', L.mode) : ''}</select></label>
      <label>${L.mode === 'delta' ? 'Delta' : L.mode === 'pct' ? '%' : 'Punkte'}<input data-k="value" inputmode="decimal" value="${esc(val)}"></label>
      ${L.mode === 'width' && refs ? `<label>zu<select data-k="ref">${refs}</select></label>` : '<span></span>'}
    </div>
    <div class="row">
      <label>Eigene Laufzeit Tage (leer = Standard)<input data-k="dte" inputmode="numeric" value="${L.dte > 0 ? L.dte : ''}" placeholder="wie oben"></label>
    </div>` : ''}
  </div>`;
}
function renderLegs() {
  $('legs').innerHTML = legs.map(legHTML).join('');
  $('stratSum').textContent = describeLegs();
  updatePreview();
}
function describeLegs() { return E.describeLegs(legs); }
$('legs').addEventListener('change', (e) => {
  const el = e.target, box = el.closest('.leg'); if (!box || !el.dataset.k) return;
  const L = legs[+box.dataset.i], k = el.dataset.k;
  let v = el.value;
  if (k === 'side' || k === 'ref') v = +v;
  else if (k === 'qty') v = Math.max(1, Math.round(parseFloat(v) || 1));
  else if (k === 'value') v = parseFloat(v.replace(',', '.')) || 0;
  else if (k === 'dte') v = Math.max(0, Math.round(parseFloat(v.replace(',', '.')) || 0));
  if (k === 'dte' && !v) delete L.dte; else L[k] = v;
  if (k === 'kind' && v !== 'S' && !L.mode) Object.assign(L, { mode: 'delta', value: 0.3, ref: 1 });
  if (k === 'mode') L.value = v === 'delta' ? 0.3 : 0;
  $('preset').value = 'custom';
  renderLegs(); save();
});
$('legs').addEventListener('click', (e) => {
  if (e.target.dataset.act !== 'del') return;
  const i = +e.target.closest('.leg').dataset.i;
  legs.splice(i, 1);
  legs.forEach(L => { if (L.ref > i + 1) L.ref--; else if (L.ref === i + 1) L.ref = 1; });
  $('preset').value = 'custom';
  renderLegs(); save();
});
$('addLeg').addEventListener('click', () => {
  legs.push({ kind: 'C', side: -1, qty: 1, mode: 'delta', value: 0.3, ref: 1 });
  $('preset').value = 'custom'; renderLegs(); save();
});
$('preset').addEventListener('change', () => {
  const p = PRESETS[$('preset').value]; if (!p) return;
  legs = p.legs.map(l => ({ ...l }));
  for (const [k, v] of Object.entries(p.exit)) $(k).value = v;
  renderLegs(); summarize(); save();
});

// ---------- Datenquellen ----------
function setSrc(s) {
  src = s;
  document.querySelectorAll('[data-src]').forEach(b => b.setAttribute('aria-pressed', b.dataset.src === s));
  document.querySelectorAll('[data-pane]').forEach(p => { p.hidden = p.dataset.pane !== s; });
}
document.querySelectorAll('[data-src]').forEach(b => b.addEventListener('click', () => { setSrc(b.dataset.src); save(); }));

function setData(d, persist) {
  data = d;
  const st = $('dataStatus');
  st.classList.remove('err');
  const extra = [d.iv ? 'mit echter IV' : '', d.chain ? nf0.format(d.chain.length) + ' Optionsketten' : '',
    d.div ? 'Dividenden' : '', d.earn ? 'Quartalszahlen' : '', d.rate ? 'echte Zinsen' : ''].filter(Boolean).join(', ');
  st.textContent = `${d.symbol}: ${nf0.format(d.close.length)} Handelstage, ${E.fmtDate(d.dates[0])} bis ${E.fmtDate(d.dates[d.dates.length - 1])}, letzter Kurs ${nf2.format(d.close[d.close.length - 1])}${extra ? ' · ' + extra : ''}`;
  $('dataSum').textContent = d.symbol;
  if (persist) store.set(DATA_STORE, d);
  updatePreview();
}
function dataError(msg) {
  const st = $('dataStatus'); st.classList.add('err'); st.textContent = msg;
}
function makeDemo() {
  const d = E.demoData({ years: num('demoYears') || 8, start: num('demoStart') || 400, drift: num('demoDrift') / 100, vol: (num('demoVol') || 18) / 100, seed: num('demoSeed') || 1 });
  d.symbol = 'DEMO';
  setData(d, false);
  store.set(DATA_STORE, { demo: true });
}
$('demoBtn').addEventListener('click', () => { makeDemo(); save(); });

// Echte Daten (DoltHub), als Dateien in docs/data/ mitgeliefert
let doltIndex = [];
async function loadDoltIndex() {
  try {
    const r = await fetch('data/index.json', { cache: 'no-cache' });
    if (!r.ok) throw new Error(r.status);
    doltIndex = await r.json();
  } catch (e) { doltIndex = []; }
  $('doltSym').innerHTML = doltIndex.length
    ? doltIndex.map(x => `<option value="${esc(x.symbol)}">${esc(x.symbol)} · ${esc(x.from.slice(0, 4))}–${esc(x.to.slice(0, 4))} · ${nf0.format(x.snapshots)} Ketten</option>`).join('')
    : '<option value="">keine Daten gefunden</option>';
  return doltIndex;
}
async function fetchText(url, label) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  if (!r.body || !r.body.getReader) return r.text();
  const reader = r.body.getReader(), parts = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); got += value.length;
    $('dataStatus').textContent = `Lade ${label} … ${nf2.format(got / 1048576)} MB`;
  }
  return new TextDecoder().decode(await new Blob(parts).arrayBuffer());
}
async function loadDolt(sym, setModes) {
  const st = $('dataStatus'); st.classList.remove('err');
  try {
    const d = E.parseCSV(await fetchText(`data/${encodeURIComponent(sym)}.csv`, sym + '-Kurse'));
    d.symbol = sym;
    try { d.chain = JSON.parse(await fetchText(`data/${encodeURIComponent(sym)}.chain.json`, sym + '-Optionsketten')); }
    catch (e) { d.chain = null; }
    try { E.attachRates(d, await fetchText('data/rates.csv', 'Zinsen')); } catch (e) { /* ohne echte Zinsen weiter */ }
    if (setModes) {
      if (d.iv) $('ivMode').value = 'data';
      if (d.chain) $('pricing').value = 'chain';
      summarize();
    }
    setData(d, false);
    store.set(DATA_STORE, { dolt: sym });
    save();
  } catch (e) { dataError('Laden fehlgeschlagen: ' + e.message); }
}
$('doltBtn').addEventListener('click', () => { if ($('doltSym').value) loadDolt($('doltSym').value, true); });

$('csvFile').addEventListener('change', async () => {
  const f = $('csvFile').files[0]; if (!f) return;
  try {
    const d = E.parseCSV(await f.text());
    d.symbol = ($('csvSym').value.trim() || f.name.replace(/\.[^.]+$/, '')).toUpperCase();
    setData(d, true);
  } catch (e) { dataError('CSV-Fehler: ' + e.message); }
});

$('apiBtn').addEventListener('click', async () => {
  const sym = $('symbol').value.trim().toUpperCase(), key = $('apikey').value.trim();
  if (!sym || !key) return dataError('Bitte Symbol und API-Schlüssel eingeben.');
  save();
  const st = $('dataStatus'); st.classList.remove('err'); st.textContent = 'Lade ' + sym + ' …';
  try {
    let dates = [], close = [];
    if ($('provider').value === 'td') {
      const u = `https://api.twelvedata.com/time_series?symbol=${encodeURIComponent(sym)}&interval=1day&outputsize=5000&order=ASC&apikey=${encodeURIComponent(key)}`;
      const j = await (await fetch(u)).json();
      if (j.status === 'error' || !j.values) throw new Error(j.message || 'Keine Daten erhalten.');
      for (const v of j.values) { const t = E.parseDate(v.datetime), c = parseFloat(v.close); if (isFinite(t) && c > 0) { dates.push(t); close.push(c); } }
    } else {
      const u = `https://www.alphavantage.co/query?function=TIME_SERIES_DAILY&outputsize=full&symbol=${encodeURIComponent(sym)}&apikey=${encodeURIComponent(key)}`;
      let j = await (await fetch(u)).json();
      if (!j['Time Series (Daily)'] && (j.Information || j.Note)) {
        j = await (await fetch(u.replace('outputsize=full', 'outputsize=compact'))).json();
      }
      const ts = j['Time Series (Daily)'];
      if (!ts) throw new Error(j['Error Message'] || j.Information || j.Note || 'Keine Daten erhalten.');
      const rows = Object.entries(ts).map(([d, v]) => [E.parseDate(d), parseFloat(v['4. close'])]).filter(r => isFinite(r[0]) && r[1] > 0).sort((a, b) => a[0] - b[0]);
      dates = rows.map(r => r[0]); close = rows.map(r => r[1]);
    }
    if (close.length < 30) throw new Error('Zu wenige Kurse erhalten (' + close.length + ').');
    setData({ symbol: sym, dates, close }, true);
  } catch (e) {
    dataError('Laden fehlgeschlagen: ' + (e.message === 'Failed to fetch' || e.message === 'Load failed' ? 'keine Verbindung zum Anbieter (offline oder hier blockiert). Alternativ CSV verwenden.' : e.message));
  }
});

// ---------- Einstellungen ----------
const int = (id, min) => Math.max(min, Math.round(num(id)));
function readCfg() {
  return {
    capital: num('capital'), units: int('units', 1), legs,
    sizing: $('sizing').value, sizePct: num('sizePct'), marginCheck: $('marginCheck').checked,
    dte: int('dte', 1), expiryFriday: $('expiryFriday').checked,
    closeDte: num('closeDte'), pt: num('pt'), sl: num('sl'),
    waitDays: num('waitDays'), entryWeekday: +$('entryWeekday').value,
    maxPos: int('maxPos', 1), entryGap: num('entryGap'), ivrMin: num('ivrMin'), ivrMax: num('ivrMax') || 100,
    ivMode: $('ivMode').value, hvLookback: int('hvLookback', 2), ivMult: num('ivMult'), ivAdd: num('ivAdd'), ivFixed: num('ivFixed'), skew: num('skew'),
    pricing: $('pricing').value, fill: $('fill').value,
    r: num('r'), q: num('q'), commission: num('commission'), slippage: num('slippage'), strikeStep: num('strikeStep'),
    cashInterest: $('cashInterest').checked, startDate: $('startDate').value, endDate: $('endDate').value,
    rData: $('rData').checked, divs: $('divs').checked, earnAvoid: $('earnAvoid').checked,
    widthTol: +$('widthTol').value, maxLossPerTrade: num('maxLossPerTrade'), trendSma: Math.round(num('trendSma')) || 0
  };
}
function summarize() {
  $('exitSum').textContent = `${num('dte')} T · ${num('pt') ? num('pt') + ' %' : '–'} / ${num('sl') ? num('sl') + ' %' : '–'}${int('maxPos', 1) > 1 ? ' · ' + int('maxPos', 1) + ' Pos.' : ''}`;
  const iv = ($('ivMode').value === 'hv' ? `HV×${$('ivMult').value}` : $('ivMode').value === 'data' ? 'echte IV' : `IV ${$('ivFixed').value} %`) + ($('pricing').value === 'chain' ? ' · echte Kurse' : '');
  $('volSum').textContent = iv;
  $('capSum').textContent = money(num('capital'));
  document.querySelectorAll('[data-iv]').forEach(l => { l.hidden = l.dataset.iv !== $('ivMode').value; });
  document.querySelectorAll('[data-pricing]').forEach(l => { l.hidden = l.dataset.pricing !== $('pricing').value; });
  document.querySelectorAll('[data-size]').forEach(l => { l.hidden = l.dataset.size !== $('sizing').value; });
}
function save() {
  const s = { src, legs };
  for (const f of FIELDS) { const el = $(f); s[f] = el.type === 'checkbox' ? el.checked : el.value; }
  store.set(STORE, s);
}
function applyFields(s) {
  for (const f of FIELDS) {
    if (!(f in s)) continue;
    const el = $(f);
    if (el.type === 'checkbox') el.checked = !!s[f];
    else el.value = typeof s[f] === 'number' ? String(s[f]).replace('.', ',') : s[f];
  }
}
function load() {
  const s = store.get(STORE);
  if (s) {
    applyFields(s);
    if (Array.isArray(s.legs) && s.legs.length) legs = s.legs;
    if (s.src) src = s.src;
  }
  setSrc(src);
  const d = store.get(DATA_STORE);
  loadDoltIndex().then(idx => {
    if (d && d.dolt && idx.some(x => x.symbol === d.dolt)) { $('doltSym').value = d.dolt; loadDolt(d.dolt, false); }
    else if (!d && idx.length) { setSrc('dolt'); const first = idx.find(x => x.symbol === 'SPY') || idx[0]; $('doltSym').value = first.symbol; loadDolt(first.symbol, true); }
  });
  if (d && d.dates && d.close) setData(d, false); else makeDemo();
}
document.querySelector('#cfg').addEventListener('change', (e) => { if (!e.target.closest('#legs') && !e.target.closest('#cfgIn')) { summarize(); save(); updatePreview(); } });

// ---------- Auszahlungsprofil ----------
function updatePreview() {
  const svg = $('poSvg'), info = $('poInfo');
  if (!svg || !data) return;
  let pv;
  try { pv = E.preview(data, readCfg()); }
  catch (e) { svg.innerHTML = ''; info.textContent = e.message; return; }
  const W = svg.clientWidth || 320, H = 180, L = 52, R = 8, T = 8, B = 20;
  const c = pv.curve;
  const ys = c.flatMap(p => [p.expiry, p.mid]);
  let lo = Math.min(0, ...ys), hi = Math.max(0, ...ys);
  const pad = (hi - lo) * 0.08 || 1; lo -= pad; hi += pad;
  const x0 = c[0].x, x1 = c[c.length - 1].x;
  const X = (v) => L + (W - L - R) * (v - x0) / (x1 - x0);
  const Y = (v) => T + (H - T - B) * (1 - (v - lo) / (hi - lo));
  const line = (k) => c.map((p, i) => (i ? 'L' : 'M') + X(p.x).toFixed(1) + ' ' + Y(p[k]).toFixed(1)).join('');
  const xt = [x0, pv.S, x1].map(v => `<text x="${X(v)}" y="${H - 4}" text-anchor="${v === x0 ? 'start' : v === x1 ? 'end' : 'middle'}">${nf0.format(v)}</text>`).join('');
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.innerHTML = `<line x1="${L}" x2="${W - R}" y1="${Y(0)}" y2="${Y(0)}" stroke="var(--line)"/>` +
    `<text x="${L - 6}" y="${Y(hi - pad) + 4}" text-anchor="end">${money(hi - pad)}</text><text x="${L - 6}" y="${Y(lo + pad) + 4}" text-anchor="end">${money(lo + pad)}</text>` +
    `<line x1="${X(pv.S)}" x2="${X(pv.S)}" y1="${T}" y2="${H - B}" stroke="var(--ink)" stroke-dasharray="3 3" opacity=".5"/>` +
    pv.legs.filter(l => l.K != null).map(l => `<line x1="${X(l.K)}" x2="${X(l.K)}" y1="${H - B - 6}" y2="${H - B}" stroke="var(--ink)"/>`).join('') +
    `<path d="${line('mid')}" fill="none" stroke="var(--mute)" stroke-dasharray="4 3" stroke-width="1.5"/>` +
    `<path d="${line('expiry')}" fill="none" stroke="var(--acc)" stroke-width="2.2"/>` + xt;
  const inf = (v, s) => isFinite(v) ? money(v) : s;
  info.textContent = `${pv.real ? "Echte Kette vom" : "Beispiel"} ${pv.date}: Kurs ${nf2.format(pv.S)}, IV ${pct(pv.sigma)}, ${pv.dte} Tage · Strikes ${strikesText(pv)} · ` +
    `Prämie ${signed(pv.premium, money)} · max. Gewinn ${inf(pv.maxProfit, 'unbegrenzt')} · max. Verlust ${inf(pv.maxLoss, 'unbegrenzt')} · ` +
    `Breakeven ${pv.breakevens.map(v => nf2.format(v)).join(' / ') || '–'} · Kapitalbedarf ${money(pv.margin)} je Einheit`;
}

// ---------- Austausch mit dem Chat ----------
const SHARE = FIELDS.filter(f => !['doltSym', 'demoYears', 'demoStart', 'demoDrift', 'demoVol', 'demoSeed', 'csvSym', 'provider', 'symbol', 'apikey'].includes(f));
function cfgExport() {
  const o = { format: 'optbt-1' };
  const c = readCfg();
  for (const f of SHARE) o[f] = f in c ? c[f] : $(f).value;
  o.legs = legs.map(L => L.kind === 'S' ? { kind: 'S', side: L.side, qty: L.qty } : { kind: L.kind, side: L.side, qty: L.qty, mode: L.mode, value: L.value, ...(L.mode === 'width' ? { ref: L.ref } : {}), ...(L.dte > 0 ? { dte: L.dte } : {}) });
  return o;
}
async function copyText(text, msgEl) {
  try { await navigator.clipboard.writeText(text); msgEl.textContent = 'Kopiert – jetzt im Chat einfügen.'; }
  catch (e) {
    msgEl.textContent = 'Automatisches Kopieren nicht erlaubt – Text unten markieren und kopieren.';
    let ta = msgEl.nextElementSibling;
    if (!ta || ta.tagName !== 'TEXTAREA') { ta = document.createElement('textarea'); ta.rows = 8; ta.readOnly = true; msgEl.after(ta); }
    ta.value = text; ta.focus(); ta.select();
  }
}
$('cfgCopy').addEventListener('click', () => copyText(JSON.stringify(cfgExport(), null, 1), $('xStatus')));
$('cfgApply').addEventListener('click', () => {
  const msg = $('xStatus');
  try {
    const raw = $('cfgIn').value;
    const m = raw.match(/\{[\s\S]*\}/);
    if (!m) throw new Error('Kein JSON-Block gefunden.');
    const o = JSON.parse(m[0]);
    if (o.legs != null) {
      if (!Array.isArray(o.legs) || !o.legs.length) throw new Error('"legs" muss eine Liste mit mindestens einem Bein sein.');
      o.legs.forEach((L, i) => {
        if (!['C', 'P', 'S'].includes(L.kind)) throw new Error(`Bein ${i + 1}: kind muss C, P oder S sein.`);
        if (![1, -1].includes(L.side)) throw new Error(`Bein ${i + 1}: side muss 1 (Long) oder -1 (Short) sein.`);
        if (L.kind !== 'S' && !['delta', 'pct', 'width'].includes(L.mode)) throw new Error(`Bein ${i + 1}: mode muss delta, pct oder width sein.`);
      });
      legs = o.legs.map(L => ({ qty: 1, ref: 1, value: 0, ...L }));
    }
    const known = Object.keys(o).filter(k => SHARE.includes(k) || k === 'legs' || k === 'format');
    const unknown = Object.keys(o).filter(k => !known.includes(k));
    applyFields(o);
    if (o.legs && !o.preset) $('preset').value = 'custom';
    renderLegs(); summarize(); save(); updatePreview();
    msg.textContent = `Übernommen (${known.length - (o.format ? 1 : 0)} Werte).` + (unknown.length ? ' Unbekannt und ignoriert: ' + unknown.join(', ') : '');
  } catch (e) { msg.textContent = 'Fehler: ' + e.message; }
});

function resultText() {
  const r = result, s = r.stats, b = s.bench, c = r.cfg;
  const f2 = (v) => isFinite(v) ? v.toFixed(2) : '–';
  const p1 = (v) => isFinite(v) ? (v * 100).toFixed(1) + ' %' : '–';
  const yb = new Map(b.years.map(y => [y.year, y.ret]));
  return [
    'OPTBT-ERGEBNIS',
    `Daten: ${data.symbol}${data.symbol === 'DEMO' ? ' (simuliert)' : ''}, ${E.fmtDate(r.dates[0])} bis ${E.fmtDate(r.dates[r.dates.length - 1])}, ${r.dates.length} Handelstage`,
    `Strategie: ${(PRESETS[$('preset').value] || { name: 'Eigene' }).name} (${describeLegs()})`,
    'Einstellungen: ' + JSON.stringify(cfgExport()),
    '',
    `Rendite p.a.: ${p1(s.cagr)} (Halten: ${p1(b.cagr)}) | gesamt ${p1(s.totalReturn)}`,
    `Max. Drawdown: ${p1(s.maxDD)} (Halten: ${p1(b.maxDD)}) | Sharpe ${f2(s.sharpe)} (Halten ${f2(b.sharpe)}) | Calmar ${f2(s.calmar)}`,
    `Trades: ${s.trades} | Trefferquote ${p1(s.winRate)} | Ø Gewinn ${f2(s.avgWin)} | Ø Verlust ${f2(s.avgLoss)} | Profit-Faktor ${f2(s.profitFactor)}`,
    `Bester/schlechtester Trade: ${f2(s.bestTrade)} / ${f2(s.worstTrade)} | längste Verlustserie ${s.lossStreak} | Ø Haltedauer ${f2(s.avgDays)} Tage`,
    `Max. Kapitalbedarf: ${p1(s.maxMarginPct)} des Kapitals | Ø offene Positionen ${f2(s.avgOpen)} | Gebühren ${f2(s.fees)} | Ø Prämie (Ausführung) ${f2(s.avgFillPremium)} | Ø Gebühren je Trade ${f2(s.avgFees)}`,
    'Übersprungene Einstiege (Tage): ' + E.skipReasons(s).map(([k, v]) => `${k} ${v}`).join(', '),
    ...E.runNotes(s, c),
    `Zinsen: ${s.ratesReal ? 'echte US-Zinsen (T-Bill 3 Monate)' : 'fest ' + c.r + ' %'} | Dividenden: ${s.benchDivs ? 'echt (Halten inkl. wieder angelegter Dividenden; Dividenden auf Aktien-Beine ' + f2(s.divIncome) + ')' : 'nicht berücksichtigt (Halten ohne Dividenden)'}`,
    'Ausstiegsgründe: ' + Object.entries(s.reasons).map(([k, v]) => `${k} ${v}`).join(', '),
    'Jahresrenditen (Strategie / Halten): ' + s.years.map(y => `${y.year}: ${p1(y.ret)} / ${p1(yb.get(y.year))}`).join('; '),
    c.pricing === 'chain'
      ? `Hinweis: echte Optionskurse (DoltHub), Ausführung ${c.fill === 'bidask' ? 'zu Bid/Ask' : 'zur Mitte ± ' + c.slippage}. Einstiege zu echten Kursen; Ausstiege: ` + Object.entries(E.exitKinds(s)).map(([k, v]) => `${k} ${v}`).join(', ') + ' (IV-Fläche: Spread geschätzt).'
      : `Hinweis: Optionspreise modelliert (Black-Scholes, IV ${c.ivMode === 'hv' ? 'HV×' + c.ivMult + '+' + c.ivAdd + ' %' : c.ivMode === 'data' ? 'echte IV aus Daten' : 'fest ' + c.ivFixed + ' %'}, Skew ${c.skew}).`
  ].join('\n');
}

// ---------- Vergleich ----------
const CMP_STORE = 'optbt.cmp.v1';
let compare = store.get(CMP_STORE);
function keepCompare() {
  const s = result.stats;
  compare = {
    label: `${(PRESETS[$('preset').value] || { name: 'Eigene' }).name} (${describeLegs()}, ${result.cfg.dte} T)`,
    capital: result.cfg.capital, dates: result.dates, equity: result.equity.map(v => Math.round(v)),
    stats: { cagr: s.cagr, maxDD: s.maxDD, sharpe: s.sharpe, calmar: s.calmar, winRate: s.winRate, trades: s.trades, profitFactor: s.profitFactor, worstTrade: s.worstTrade }
  };
  store.set(CMP_STORE, compare);
  render();
}

// ---------- Ergebnis ----------
function strikesText(t) {
  return t.legs.map(L => L.kind === 'S' ? (L.side > 0 ? '+' : '−') + 'Aktie' : `${L.side > 0 ? '+' : '−'}${L.qty > 1 ? L.qty : ''}${L.kind}${nf2.format(L.K).replace(/,00$/, '')}`).join(' ');
}
function render() {
  const r = result, s = r.stats, b = s.bench;
  const better = s.cagr > b.cagr;
  const name = (PRESETS[$('preset').value] || { name: 'Eigene Strategie' }).name;
  const head = isFinite(s.cagr)
    ? `${name}: ${signed(s.cagr, pct)} p.a. – ${better ? 'besser' : 'schwächer'} als Kaufen & Halten (${signed(b.cagr, pct)})`
    : `${name}: Kapital aufgebraucht`;
  const reasons = s.reasons;
  const maxR = Math.max(1, ...Object.values(reasons));
  const f2 = (v) => isFinite(v) ? nf2.format(v) : '–';
  const kpi = (label, val, c, sub) => `<div class="kpi"><span>${label}</span><b class="${c || ''}">${val}</b>${sub ? `<i>${sub}</i>` : ''}</div>`;
  const yb = new Map(b.years.map(y => [y.year, y.ret]));
  const cs = compare && compare.stats;
  const cmpRow = (label, a, c, fmt, higherBetter) => {
    const win = isFinite(a) && isFinite(c) && a !== c ? ((a > c) === higherBetter ? 'cur' : 'cmp') : '';
    return `<tr><td>${label}</td><td class="n${win === 'cmp' ? ' pos' : ''}">${fmt(c)}</td><td class="n${win === 'cur' ? ' pos' : ''}">${fmt(a)}</td></tr>`;
  };
  $('out').innerHTML = `
    <h2>${esc(head)}</h2>
    <p class="sub">${esc(data.symbol)} · ${E.fmtDate(r.dates[0])} bis ${E.fmtDate(r.dates[r.dates.length - 1])} · ${esc(describeLegs())} · ${r.cfg.dte} Tage Laufzeit${r.cfg.maxPos > 1 ? ' · bis ' + r.cfg.maxPos + ' Positionen' : ''}</p>
    <div class="tools"><button type="button" class="pri" id="copyRes">Ergebnis für Chat kopieren</button><button type="button" id="keepCmp">Als Vergleich merken</button><span id="resMsg" class="note" role="status"></span></div>
    <div class="kpis">
      ${kpi('Endkapital', money(s.final), cls(s.totalReturn), signed(s.totalReturn, pct) + ' gesamt')}
      ${kpi('Max. Drawdown', pct(-s.maxDD), 'neg', 'Halten: ' + pct(-b.maxDD))}
      ${kpi('Sharpe', f2(s.sharpe), '', 'Halten: ' + f2(b.sharpe))}
      ${kpi('Calmar', f2(s.calmar), '', 'Halten: ' + f2(b.calmar))}
      ${kpi('Trefferquote', pct(s.winRate), '', nf0.format(s.trades) + ' Trades')}
      ${kpi('Ø Gewinn / Verlust', money(s.avgWin) + ' / ' + money(s.avgLoss), '', 'Profit-Faktor ' + f2(s.profitFactor))}
      ${kpi('Schlechtester Trade', money(s.worstTrade), 'neg', 'Verlustserie max. ' + s.lossStreak + ' Trades')}
      ${kpi('Kapitalbedarf max.', pct(s.maxMarginPct), '', 'Ø ' + f2(s.avgOpen) + ' Pos. offen' + (s.skippedMargin ? ' · ' + s.skippedMargin + '× zu wenig Kapital' : ''))}
    </div>
    <p class="note">${E.skipReasons(s).filter(([, v]) => v > 0).map(([k, v]) => `${nf0.format(v)} Einstiegstage ausgelassen (${esc(k)}) · `).join('')}Ø Prämie ${money(s.avgFillPremium)} · Ø Gebühren je Trade ${money(s.avgFees)} · Gebühren gesamt ${money(s.fees)} · Ø Haltedauer ${nf0.format(s.avgDays || 0)} Tage${s.divIncome ? ' · Dividenden auf Aktien ' + money(s.divIncome) : ''}.<br>Zinsen: ${s.ratesReal ? 'echte US-Zinsen' : 'fest ' + nf2.format(r.cfg.r) + ' %'} · Kaufen &amp; Halten ${s.benchDivs ? 'mit' : 'ohne'} Dividenden.${E.runNotes(s, r.cfg).map(n => '<br>' + esc(n) + '.').join('')}</p>
    <div class="chart" id="chart"><svg id="eqSvg" height="260" aria-label="Kapitalkurve"></svg><svg id="ddSvg" height="90" aria-label="Drawdown"></svg><div id="tip"></div></div>
    <div class="legend"><span style="--c:var(--acc)">Strategie</span><span style="--c:var(--bench)">Kaufen &amp; Halten ${esc(data.symbol)}</span>${compare ? '<span style="--c:var(--cmp)">Vergleich</span>' : ''}<span style="--c:var(--neg)">Drawdown Strategie</span></div>
    ${compare ? `<h3>Vergleich</h3>
    <table class="cmp"><thead><tr><th>Kennzahl</th><th>Gemerkt: ${esc(compare.label)}</th><th>Aktuell</th></tr></thead><tbody>
      ${cmpRow('Rendite p.a.', s.cagr, cs.cagr, pct, true)}
      ${cmpRow('Max. Drawdown', -s.maxDD, -cs.maxDD, pct, true)}
      ${cmpRow('Sharpe', s.sharpe, cs.sharpe, f2, true)}
      ${cmpRow('Calmar', s.calmar, cs.calmar, f2, true)}
      ${cmpRow('Trefferquote', s.winRate, cs.winRate, pct, true)}
      ${cmpRow('Profit-Faktor', s.profitFactor, cs.profitFactor, f2, true)}
      ${cmpRow('Schlechtester Trade', s.worstTrade, cs.worstTrade, money, true)}
      ${cmpRow('Trades', s.trades, cs.trades, money, true)}
    </tbody></table>
    <div class="tools"><button type="button" id="dropCmp">Vergleich entfernen</button></div>` : ''}
    <h3>Jahresrenditen</h3>
    <table class="yrs"><thead><tr><th>Jahr</th><th>Strategie</th><th>Halten</th></tr></thead><tbody>
      ${s.years.map(y => `<tr><td>${y.year}</td><td class="n ${cls(y.ret)}">${signed(y.ret, pct)}</td><td class="n ${cls(yb.get(y.year))}">${signed(yb.get(y.year), pct)}</td></tr>`).join('')}
    </tbody></table>
    <h3>Ausstiegsgründe</h3>
    <div class="bars">${Object.entries(reasons).sort((a, b) => b[1] - a[1]).map(([k, v]) => `<div class="bar"><span>${esc(k)}</span><div style="width:${v / maxR * 100}%"></div><span>${v}</span></div>`).join('')}</div>
    <h3>Trades</h3>
    <div class="tools"><button type="button" id="copyCsv">Trades als CSV kopieren</button><span id="copyMsg" class="note" role="status"></span></div>
    <table class="stack"><thead><tr><th>Einstieg</th><th>Ausstieg</th><th>Strikes</th><th>Kurs</th><th>Prämie</th><th>Ergebnis</th><th>Grund</th></tr></thead><tbody id="tbody"></tbody></table>
    <div class="tools"><button type="button" id="more" hidden>Weitere Trades zeigen</button></div>
    <p class="note">${r.cfg.pricing === 'chain'
      ? `Echte Optionskurse (DoltHub): Einstiege zu echten Kursen. Ausstiege: ${nf0.format(s.quotedExits - s.expiredExits)} exakt notiert, ${nf0.format(s.expiredExits)} Verfall, ${nf0.format(s.surfaceExits)} aus der echten IV-Fläche desselben Tages bewertet (der genaue Strike/Verfall war nicht notiert; Spread vom nächsten Kurs), ${nf0.format(s.trades - s.quotedExits - s.surfaceExits)} per Modell (in der Liste mit * markiert). Der Wert eines Spreads wird nie schlechter angesetzt als sein schlechtestes Ergebnis bei Verfall.`
      : `Optionspreise sind modelliert (Black-Scholes, ${r.cfg.ivMode === 'data' ? 'echte IV aus den Daten' : 'IV aus historischer Volatilität'}), keine echten Marktpreise.`} Kapitalbedarf ist eine Schätzung; vorzeitige Ausübung (z. B. von Short Calls vor dem Dividendentermin) wird nicht berücksichtigt.</p>`;
  shown = 30;
  renderTrades();
  $('more').addEventListener('click', () => { shown += 100; renderTrades(); });
  $('copyCsv').addEventListener('click', copyCsv);
  $('copyRes').addEventListener('click', () => copyText(resultText(), $('resMsg')));
  $('keepCmp').addEventListener('click', keepCompare);
  if ($('dropCmp')) $('dropCmp').addEventListener('click', () => { compare = null; try { localStorage.removeItem(CMP_STORE); } catch (e) { /* egal */ } render(); });
  drawCharts();
}
function renderTrades() {
  const ts = result.trades.slice().reverse().slice(0, shown);
  $('tbody').innerHTML = ts.map(t => `<tr>
    <td>${t.entry}</td><td>${t.exit} <span class="note">(${t.days} T)</span></td><td>${t.units > 1 ? t.units + '× ' : ''}${esc(strikesText(t))}</td>
    <td class="n">${nf2.format(t.Sentry)} → ${nf2.format(t.Sexit)}</td>
    <td class="n">${t.premium >= 0 ? '+' : ''}${money(t.premium)}</td>
    <td class="n ${cls(t.pnl)}">${t.pnl > 0 ? '+' : ''}${money(t.pnl)}</td><td>${esc(t.reason)}${result.stats.chain && !t.real ? '*' : ''}</td></tr>`).join('');
  $('more').hidden = shown >= result.trades.length;
}
function copyCsv() {
  const rows = [['Einstieg', 'Ausstieg', 'Verfall', 'Tage', 'Einheiten', 'Kurs_Einstieg', 'Kurs_Ausstieg', 'IV', 'Strikes', 'Praemie', 'Kapitalbedarf', 'Ergebnis', 'Grund']];
  for (const t of result.trades) rows.push([t.entry, t.exit, t.expiry, t.days, t.units, t.Sentry, t.Sexit, t.iv.toFixed(4), strikesText(t), t.premium.toFixed(2), t.margin.toFixed(0), t.pnl.toFixed(2), t.reason]);
  copyText(rows.map(r => r.join(';')).join('\n'), $('copyMsg'));
}

// ---------- Diagramme ----------
function drawCharts() {
  const eqSvg = $('eqSvg'), ddSvg = $('ddSvg');
  if (!eqSvg) return;
  const W = eqSvg.clientWidth || 320, H = 260, H2 = 90, L = 52, R = 8, T = 10, B = 22;
  const { dates, equity, bench } = result;
  const n = dates.length;
  let cmp = null;
  if (compare && compare.dates) {
    const m = new Map(compare.dates.map((t, k) => [t, compare.equity[k] * result.cfg.capital / compare.capital]));
    cmp = dates.map(t => m.get(t));
    if (!cmp.some(v => v != null)) cmp = null;
  }
  const cv = cmp ? cmp.filter(v => v != null) : [];
  const lo = Math.min(...equity, ...bench, ...cv), hi = Math.max(...equity, ...bench, ...cv);
  const pad = (hi - lo) * 0.05 || 1;
  const y0 = lo - pad, y1 = hi + pad;
  const x = (i) => L + (W - L - R) * i / Math.max(1, n - 1);
  const y = (v) => T + (H - T - B) * (1 - (v - y0) / (y1 - y0));
  const step = Math.max(1, Math.floor(n / (W * 1.5)));
  const path = (arr, fy) => { let d = ''; for (let i = 0; i < n; i += step) d += (d ? 'L' : 'M') + x(i).toFixed(1) + ' ' + fy(arr[i]).toFixed(1); return d + 'L' + x(n - 1).toFixed(1) + ' ' + fy(arr[n - 1]).toFixed(1); };
  const fmtAx = (v) => Math.abs(v) >= 1e6 ? nf2.format(v / 1e6) + ' Mio' : Math.abs(v) >= 1e4 ? nf0.format(v / 1e3) + 'k' : nf0.format(v);
  let grid = '';
  for (let k = 0; k <= 4; k++) {
    const v = y0 + (y1 - y0) * k / 4, yy = y(v);
    grid += `<line x1="${L}" x2="${W - R}" y1="${yy}" y2="${yy}" stroke="var(--line)"/><text x="${L - 6}" y="${yy + 4}" text-anchor="end">${fmtAx(v)}</text>`;
  }
  let lastYear = null, xt = '';
  const minGap = 44; let lastX = -1e9;
  for (let i = 0; i < n; i++) {
    const yr = new Date(dates[i]).getUTCFullYear();
    if (yr !== lastYear) { if (lastYear !== null && x(i) - lastX > minGap) { xt += `<text x="${x(i)}" y="${H - 6}" text-anchor="middle">${yr}</text><line x1="${x(i)}" x2="${x(i)}" y1="${T}" y2="${H - B}" stroke="var(--line)" stroke-dasharray="2 4"/>`; lastX = x(i); } lastYear = yr; }
  }
  eqSvg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  eqSvg.innerHTML = grid + xt +
    `<path d="${path(bench, y)}" fill="none" stroke="var(--bench)" stroke-width="1.5"/>` +
    (cmp ? `<path d="${cmp.map((v, i) => v == null || i % step ? '' : (i && cmp[i - step] != null ? 'L' : 'M') + x(i).toFixed(1) + ' ' + y(v).toFixed(1)).join('')}" fill="none" stroke="var(--cmp)" stroke-width="1.6" stroke-dasharray="5 3"/>` : '') +
    `<path d="${path(equity, y)}" fill="none" stroke="var(--acc)" stroke-width="2.2"/>` +
    `<line id="cross" y1="${T}" y2="${H2 + H}" stroke="var(--ink)" stroke-width="1" opacity="0"/>`;
  // Drawdown
  const dd = []; let peak = -Infinity;
  for (const v of equity) { peak = Math.max(peak, v); dd.push(peak > 0 ? (v - peak) / peak : 0); }
  const ddMin = Math.min(-0.01, ...dd);
  const yd = (v) => 4 + (H2 - 8) * (v / ddMin);
  ddSvg.setAttribute('viewBox', `0 0 ${W} ${H2}`);
  ddSvg.innerHTML = `<line x1="${L}" x2="${W - R}" y1="4" y2="4" stroke="var(--line)"/><text x="${L - 6}" y="${H2 - 4}" text-anchor="end">${pct(ddMin)}</text>` +
    `<path d="${path(dd, yd)}L${x(n - 1)} 4L${L} 4Z" fill="var(--neg)" opacity=".35"/>` +
    `<line id="cross2" y1="0" y2="${H2}" stroke="var(--ink)" opacity="0"/>`;
  const box = $('chart'), tip = $('tip');
  const move = (ev) => {
    const rect = eqSvg.getBoundingClientRect();
    const px = (ev.clientX - rect.left) * W / rect.width;
    const i = Math.max(0, Math.min(n - 1, Math.round((px - L) / (W - L - R) * (n - 1))));
    const cx = x(i);
    for (const id of ['cross', 'cross2']) { const c = $(id); c.setAttribute('x1', cx); c.setAttribute('x2', cx); c.setAttribute('opacity', '.4'); }
    tip.style.display = 'block';
    tip.innerHTML = `${E.fmtDate(dates[i])}<br><b style="color:var(--acc)">${money(equity[i])}</b> · <span style="color:var(--bench)">${money(bench[i])}</span>${cmp && cmp[i] != null ? ` · <span style="color:var(--cmp)">${money(cmp[i])}</span>` : ''} · <span class="neg">${pct(dd[i])}</span>`;
    const left = cx * rect.width / W;
    tip.style.left = Math.min(rect.width - tip.offsetWidth, Math.max(0, left - tip.offsetWidth / 2)) + 'px';
  };
  const leave = () => { tip.style.display = 'none'; ['cross', 'cross2'].forEach(id => $(id) && $(id).setAttribute('opacity', 0)); };
  box.onpointermove = move; box.onpointerdown = move; box.onpointerleave = leave; box.onpointercancel = leave;
}
const chartRO = new ResizeObserver(() => { if (result) drawCharts(); updatePreview(); });
chartRO.observe($('out'));
document.querySelectorAll('details').forEach(d => d.addEventListener('toggle', updatePreview));

// ---------- Start ----------
$('runBtn').addEventListener('click', () => {
  if (!data) return dataError('Bitte zuerst Kursdaten laden.');
  save();
  const btn = $('runBtn'); btn.disabled = true; btn.textContent = 'Rechne …';
  setTimeout(() => {
    try {
      result = E.backtest(data, readCfg());
      if (!result.trades.length) {
        const st = result.stats, why = [];
        if (st.skippedMargin) why.push(`${st.skippedMargin}× reichte das Kapital nicht (Kapitalbedarf je Einheit siehe Auszahlungsprofil – Startkapital oder „% vom Kapital“ erhöhen)`);
        if (st.skippedIvr) why.push(`${st.skippedIvr} Tage durch den IV-Rang-Filter ausgeschlossen`);
        for (const [k, v] of E.skipReasons(st).slice(2)) if (v) why.push(`${v} Tage ausgeschlossen (${k})`);
        throw new Error('Keine Trades im Zeitraum. ' + (why.length ? 'Grund: ' + why.join('; ') + '.' : 'Zeitraum oder Einstiegsregeln prüfen.'));
      }
      render();
      if (window.matchMedia('(max-width: 899px)').matches) $('out').scrollIntoView({ behavior: 'smooth' });
    } catch (e) {
      result = null;
      $('out').innerHTML = `<div class="empty"><b>Fehler</b>${esc(e.message)}</div>`;
      $('out').scrollIntoView({ behavior: 'smooth' });
    }
    btn.disabled = false; btn.textContent = 'Backtest starten';
  }, 20);
});

load();
renderLegs();
summarize();

if ('serviceWorker' in navigator && location.protocol === 'https:') {
  try { navigator.serviceWorker.register('sw.js').catch(() => {}); } catch (e) { /* nicht verfügbar */ }
}
}
