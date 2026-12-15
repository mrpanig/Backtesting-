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
const P = (side, mode, value, ref) => ({ kind: 'P', side, qty: 1, mode, value, ref: ref || 1 });
const C = (side, mode, value, ref) => ({ kind: 'C', side, qty: 1, mode, value, ref: ref || 1 });
const credit = { pt: 50, sl: 200, closeDte: 21 };
const PRESETS = {
  csp: { name: 'Cash-Secured Put', legs: [P(-1, 'delta', 0.3)], exit: credit },
  cc: { name: 'Covered Call', legs: [{ kind: 'S', side: 1, qty: 1 }, C(-1, 'delta', 0.3)], exit: { pt: 0, sl: 0, closeDte: 0 } },
  bps: { name: 'Bull-Put-Spread', legs: [P(-1, 'delta', 0.3), P(1, 'width', -10, 1)], exit: credit },
  bcs: { name: 'Bear-Call-Spread', legs: [C(-1, 'delta', 0.3), C(1, 'width', 10, 1)], exit: credit },
  ic: { name: 'Iron Condor', legs: [P(-1, 'delta', 0.16), P(1, 'width', -10, 1), C(-1, 'delta', 0.16), C(1, 'width', 10, 3)], exit: credit },
  ss: { name: 'Short Strangle', legs: [P(-1, 'delta', 0.16), C(-1, 'delta', 0.16)], exit: credit },
  lstr: { name: 'Long Straddle', legs: [C(1, 'pct', 0), P(1, 'width', 0, 1)], exit: { pt: 50, sl: 40, closeDte: 14 } },
  lc: { name: 'Long Call', legs: [C(1, 'delta', 0.5)], exit: { pt: 100, sl: 50, closeDte: 14 } },
  lp: { name: 'Long Put', legs: [P(1, 'delta', 0.5)], exit: { pt: 100, sl: 50, closeDte: 14 } }
};

const FIELDS = ['demoYears', 'demoStart', 'demoDrift', 'demoVol', 'demoSeed', 'csvSym', 'provider', 'symbol', 'apikey',
  'preset', 'dte', 'entryWeekday', 'waitDays', 'expiryFriday', 'pt', 'sl', 'closeDte',
  'ivMode', 'hvLookback', 'ivMult', 'ivAdd', 'ivFixed', 'skew', 'r', 'q', 'commission', 'slippage', 'strikeStep',
  'capital', 'units', 'startDate', 'endDate', 'cashInterest'];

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
    </div>` : ''}
  </div>`;
}
function renderLegs() {
  $('legs').innerHTML = legs.map(legHTML).join('');
  $('stratSum').textContent = describeLegs();
}
function describeLegs() {
  return legs.map(L => (L.side > 0 ? '+' : '−') + (L.qty > 1 ? L.qty : '') + (L.kind === 'S' ? 'Aktie' : L.kind)).join(' ');
}
$('legs').addEventListener('change', (e) => {
  const el = e.target, box = el.closest('.leg'); if (!box || !el.dataset.k) return;
  const L = legs[+box.dataset.i], k = el.dataset.k;
  let v = el.value;
  if (k === 'side' || k === 'ref') v = +v;
  else if (k === 'qty') v = Math.max(1, Math.round(parseFloat(v) || 1));
  else if (k === 'value') v = parseFloat(v.replace(',', '.')) || 0;
  L[k] = v;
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
  st.textContent = `${d.symbol}: ${nf0.format(d.close.length)} Handelstage, ${E.fmtDate(d.dates[0])} bis ${E.fmtDate(d.dates[d.dates.length - 1])}, letzter Kurs ${nf2.format(d.close[d.close.length - 1])}`;
  $('dataSum').textContent = d.symbol;
  if (persist) store.set(DATA_STORE, d);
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
function readCfg() {
  return {
    capital: num('capital'), units: Math.max(1, Math.round(num('units'))), legs,
    dte: Math.max(1, Math.round(num('dte'))), expiryFriday: $('expiryFriday').checked,
    closeDte: num('closeDte'), pt: num('pt'), sl: num('sl'),
    waitDays: num('waitDays'), entryWeekday: +$('entryWeekday').value,
    ivMode: $('ivMode').value, hvLookback: Math.max(2, Math.round(num('hvLookback'))), ivMult: num('ivMult'), ivAdd: num('ivAdd'), ivFixed: num('ivFixed'), skew: num('skew'),
    r: num('r'), q: num('q'), commission: num('commission'), slippage: num('slippage'), strikeStep: num('strikeStep'),
    cashInterest: $('cashInterest').checked, startDate: $('startDate').value, endDate: $('endDate').value
  };
}
function summarize() {
  $('exitSum').textContent = `${num('dte')} T · ${num('pt') ? num('pt') + ' %' : '–'} / ${num('sl') ? num('sl') + ' %' : '–'}`;
  const iv = $('ivMode').value === 'hv' ? `HV×${$('ivMult').value}` : `IV ${$('ivFixed').value} %`;
  $('volSum').textContent = iv;
  $('capSum').textContent = money(num('capital'));
  document.querySelectorAll('[data-iv]').forEach(l => { l.hidden = l.dataset.iv !== $('ivMode').value; });
}
function save() {
  const s = { src, legs };
  for (const f of FIELDS) { const el = $(f); s[f] = el.type === 'checkbox' ? el.checked : el.value; }
  store.set(STORE, s);
}
function load() {
  const s = store.get(STORE);
  if (s) {
    for (const f of FIELDS) { const el = $(f); if (f in s) { if (el.type === 'checkbox') el.checked = s[f]; else el.value = s[f]; } }
    if (Array.isArray(s.legs) && s.legs.length) legs = s.legs;
    if (s.src) src = s.src;
  }
  setSrc(src);
  const d = store.get(DATA_STORE);
  if (d && d.dates && d.close) setData(d, false); else makeDemo();
}
document.querySelector('#cfg').addEventListener('change', (e) => { if (!e.target.closest('#legs')) { summarize(); save(); } });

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
  const reasons = {};
  r.trades.forEach(t => { reasons[t.reason] = (reasons[t.reason] || 0) + 1; });
  const maxR = Math.max(1, ...Object.values(reasons));
  const kpi = (label, val, c, sub) => `<div class="kpi"><span>${label}</span><b class="${c || ''}">${val}</b>${sub ? `<i>${sub}</i>` : ''}</div>`;
  $('out').innerHTML = `
    <h2>${esc(head)}</h2>
    <p class="sub">${esc(data.symbol)} · ${E.fmtDate(r.dates[0])} bis ${E.fmtDate(r.dates[r.dates.length - 1])} · ${esc(describeLegs())} · ${r.cfg.dte} Tage Laufzeit</p>
    <div class="kpis">
      ${kpi('Endkapital', money(s.final), cls(s.totalReturn), signed(s.totalReturn, pct) + ' gesamt')}
      ${kpi('Max. Drawdown', pct(-s.maxDD), 'neg', 'Halten: ' + pct(-b.maxDD))}
      ${kpi('Sharpe', isFinite(s.sharpe) ? nf2.format(s.sharpe) : '–', '', 'Halten: ' + (isFinite(b.sharpe) ? nf2.format(b.sharpe) : '–'))}
      ${kpi('Trefferquote', pct(s.winRate), '', nf0.format(s.trades) + ' Trades')}
      ${kpi('Ø Gewinn / Verlust', money(s.avgWin) + ' / ' + money(s.avgLoss), '', 'Profit-Faktor ' + (isFinite(s.profitFactor) ? nf2.format(s.profitFactor) : '–'))}
      ${kpi('Schlechtester Trade', money(s.worstTrade), 'neg', 'Gebühren ' + money(s.fees) + ' · Ø ' + nf0.format(s.avgDays || 0) + ' Tage')}
    </div>
    <div class="chart" id="chart"><svg id="eqSvg" height="260" aria-label="Kapitalkurve"></svg><svg id="ddSvg" height="90" aria-label="Drawdown"></svg><div id="tip"></div></div>
    <div class="legend"><span style="--c:var(--acc)">Strategie</span><span style="--c:var(--bench)">Kaufen &amp; Halten ${esc(data.symbol)}</span><span style="--c:var(--neg)">Drawdown Strategie</span></div>
    <h3>Ausstiegsgründe</h3>
    <div class="bars">${Object.entries(reasons).sort((a, b) => b[1] - a[1]).map(([k, v]) => `<div class="bar"><span>${esc(k)}</span><div style="width:${v / maxR * 100}%"></div><span>${v}</span></div>`).join('')}</div>
    <h3>Trades</h3>
    <div class="tools"><button type="button" id="copyCsv">Trades als CSV kopieren</button><span id="copyMsg" class="note" role="status"></span></div>
    <table class="stack"><thead><tr><th>Einstieg</th><th>Ausstieg</th><th>Strikes</th><th>Kurs</th><th>Prämie</th><th>Ergebnis</th><th>Grund</th></tr></thead><tbody id="tbody"></tbody></table>
    <div class="tools"><button type="button" id="more" hidden>Weitere Trades zeigen</button></div>
    <p class="note">Optionspreise sind modelliert (Black-Scholes, IV aus historischer Volatilität), keine echten Marktpreise. Margin, vorzeitige Ausübung und Dividendensprünge werden nicht berücksichtigt.</p>`;
  shown = 30;
  renderTrades();
  $('more').addEventListener('click', () => { shown += 100; renderTrades(); });
  $('copyCsv').addEventListener('click', copyCsv);
  drawCharts();
}
function renderTrades() {
  const ts = result.trades.slice().reverse().slice(0, shown);
  $('tbody').innerHTML = ts.map(t => `<tr>
    <td>${t.entry}</td><td>${t.exit} <span class="note">(${t.days} T)</span></td><td>${esc(strikesText(t))}</td>
    <td class="n">${nf2.format(t.Sentry)} → ${nf2.format(t.Sexit)}</td>
    <td class="n">${t.premium >= 0 ? '+' : ''}${money(t.premium)}</td>
    <td class="n ${cls(t.pnl)}">${t.pnl > 0 ? '+' : ''}${money(t.pnl)}</td><td>${esc(t.reason)}</td></tr>`).join('');
  $('more').hidden = shown >= result.trades.length;
}
async function copyCsv() {
  const rows = [['Einstieg', 'Ausstieg', 'Verfall', 'Tage', 'Kurs_Einstieg', 'Kurs_Ausstieg', 'IV', 'Strikes', 'Praemie', 'Ergebnis', 'Grund']];
  for (const t of result.trades) rows.push([t.entry, t.exit, t.expiry, t.days, t.Sentry, t.Sexit, t.iv.toFixed(4), strikesText(t), t.premium.toFixed(2), t.pnl.toFixed(2), t.reason]);
  const csv = rows.map(r => r.join(';')).join('\n');
  try { await navigator.clipboard.writeText(csv); $('copyMsg').textContent = 'Kopiert.'; }
  catch (e) { $('copyMsg').textContent = 'Kopieren nicht erlaubt.'; }
}

// ---------- Diagramme ----------
function drawCharts() {
  const eqSvg = $('eqSvg'), ddSvg = $('ddSvg');
  if (!eqSvg) return;
  const W = eqSvg.clientWidth || 320, H = 260, H2 = 90, L = 52, R = 8, T = 10, B = 22;
  const { dates, equity, bench } = result;
  const n = dates.length;
  const lo = Math.min(...equity, ...bench), hi = Math.max(...equity, ...bench);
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
    tip.innerHTML = `${E.fmtDate(dates[i])}<br><b style="color:var(--acc)">${money(equity[i])}</b> · <span style="color:var(--bench)">${money(bench[i])}</span> · <span class="neg">${pct(dd[i])}</span>`;
    const left = cx * rect.width / W;
    tip.style.left = Math.min(rect.width - tip.offsetWidth, Math.max(0, left - tip.offsetWidth / 2)) + 'px';
  };
  const leave = () => { tip.style.display = 'none'; ['cross', 'cross2'].forEach(id => $(id) && $(id).setAttribute('opacity', 0)); };
  box.onpointermove = move; box.onpointerdown = move; box.onpointerleave = leave; box.onpointercancel = leave;
}
const chartRO = new ResizeObserver(() => { if (result) drawCharts(); });
chartRO.observe($('out'));

// ---------- Start ----------
$('runBtn').addEventListener('click', () => {
  if (!data) return dataError('Bitte zuerst Kursdaten laden.');
  save();
  const btn = $('runBtn'); btn.disabled = true; btn.textContent = 'Rechne …';
  setTimeout(() => {
    try {
      result = E.backtest(data, readCfg());
      if (!result.trades.length) throw new Error('Keine Trades im Zeitraum – Zeitraum oder Einstiegsregeln prüfen.');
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
