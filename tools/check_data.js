#!/usr/bin/env node
// Datenprüfung (kein Strategietest): Struktur von Optionsketten aus DoltHub, Alpha Vantage und ThetaData.
// Keine P&L, keine Kursentwicklung. Rohdaten nur lokal in tools/.rohdaten/ (gitignoriert, Lizenz).
//
// Aufruf:
//   node tools/check_data.js                 alle Quellen, soweit erreichbar
//   node tools/check_data.js --nur dolt,av   nur bestimmte Quellen (dolt | av | td)
//   node tools/check_data.js --offline       nichts abrufen, nur vorhandene Rohdaten auswerten
//
// Alpha Vantage: Schlüssel nur aus der Umgebungsvariable AV_KEY (wird nie ausgegeben).
//   Höchstens 18 Abrufe (3 Symbole × 6 Tage); bereits gespeicherte Antworten werden nicht erneut abgerufen.
//   Meldet der erste Abruf einen Fehler (z. B. Premium-Funktion), bricht Teil 1 ab.
// ThetaData: braucht ein laufendes Theta Terminal (Login dort), Standard http://127.0.0.1:25503 (v3),
//   anderer Ort über TD_URL. Gratis-Stufe: EOD ab 2023-06-01.
// DoltHub: aus dem Zwischenspeicher von dolthub_fetch.py (tools/.cache/chain, unbereinigte Rohkurse).
'use strict';
const fs = require('fs'), path = require('path'), { execFileSync } = require('child_process');
const E = require('../docs/engine.js');

const ROOT = path.join(__dirname, '..');
const RAW = path.join(__dirname, '.rohdaten');
const CACHE = path.join(__dirname, '.cache');
const CUT = '2025-01-01'; // keine Daten ab diesem Tag
const AV_DAYS = ['2019-03-15', '2019-09-20', '2020-03-16', '2020-11-20', '2021-06-18', '2022-06-17'];
const AV_SYMS = ['SPY', 'XLK', 'KO'];
const TD_DAYS = ['2023-06-16', '2023-12-15'];
const TD_SYMS = ['SPY', 'XLK'];
const MAX_DTE = 70;
// „nahe“ an 14/30/60 Tagen: höchstens so viele Tage Abweichung
const TARGETS = [[14, 4], [30, 7], [60, 10]];

const args = process.argv.slice(2);
const only = (args[args.indexOf('--nur') + 1] || '').split(',').filter(Boolean);
const want = s => args.indexOf('--nur') < 0 || only.includes(s);
const offline = args.includes('--offline');
const log = (...a) => console.error(...a);

// ---------- Hilfen ----------
const DAY = 86400000;
const dms = s => Date.parse(s + 'T00:00:00Z');
const median = a => { if (!a.length) return NaN; const b = [...a].sort((x, y) => x - y), m = b.length >> 1; return b.length % 2 ? b[m] : (b[m - 1] + b[m]) / 2; };
const pct = (a, b) => b ? Math.round(a / b * 100) : NaN;
const num = v => v === null || v === undefined || v === '' ? NaN : +v;
function guard(day) { if (day >= CUT) throw new Error(`Fehler: ${day} liegt ab ${CUT} – keine Daten ab diesem Tag.`); }

let rates = null;
function rateOn(day) {
  if (!rates) rates = fs.readFileSync(path.join(ROOT, 'docs/data/rates.csv'), 'utf8').trim().split('\n').slice(1).map(l => l.split(','));
  let r = 2;
  for (const [d, v] of rates) { if (d > day) break; r = +v; }
  return r / 100;
}
// Kurs des Basiswerts aus dem DoltHub-Zwischenspeicher (unbereinigt), nächster Handelstag davor
function doltClose(sym, day) {
  const base = path.join(CACHE, 'px');
  for (let k = 0; k < 6; k++) {
    const d = E.fmtDate(dms(day) - k * DAY);
    for (const g of fs.existsSync(base) ? fs.readdirSync(base) : []) {
      const f = path.join(base, g, d + '.json');
      if (!fs.existsSync(f)) continue;
      const row = JSON.parse(fs.readFileSync(f, 'utf8')).find(r => r.act_symbol === sym);
      if (row) return +row.close;
    }
  }
  return NaN;
}
// Delta aus der Mitte rechnen (nur wenn die Quelle kein Delta liefert)
function deltaFromMid(c, S, day) {
  const mid = (c.bid + c.ask) / 2, T = (dms(c.exp) - dms(day)) / DAY / 365, r = rateOn(day);
  if (!(mid > 0) || !(T > 0) || !(S > 0)) return NaN;
  let lo = 0.01, hi = 5;
  if (E.bs(c.type, S, c.K, T, r, 0, hi).price < mid || E.bs(c.type, S, c.K, T, r, 0, lo).price > mid) return NaN;
  for (let i = 0; i < 60; i++) { const m = (lo + hi) / 2; if (E.bs(c.type, S, c.K, T, r, 0, m).price > mid) hi = m; else lo = m; }
  return E.bs(c.type, S, c.K, T, r, 0, (lo + hi) / 2).delta;
}

// ---------- Kennzahlen ----------
// rows: [{exp, K, type:'C'|'P', bid, ask, iv, delta, oi}], S = Kurs, fields = vorhandene Felder
function metrics(rows, S, day, fields) {
  const t0 = dms(day);
  const allExp = [...new Set(rows.map(r => r.exp))].sort();
  const dteOf = e => Math.round((dms(e) - t0) / DAY);
  const exps = allExp.filter(e => dteOf(e) > 0 && dteOf(e) <= MAX_DTE);
  const near = TARGETS.map(([t, tol]) => {
    let best = null;
    for (const e of exps) if (best === null || Math.abs(dteOf(e) - t) < Math.abs(dteOf(best) - t)) best = e;
    return { t, exp: best, dte: best && dteOf(best), ok: best !== null && Math.abs(dteOf(best) - t) <= tol };
  });
  // Strikes ±10 %
  const perExp = {}, gapsAll = {};
  let gapN = 0;
  for (const e of exps) {
    const ks = [...new Set(rows.filter(r => r.exp === e && Math.abs(r.K / S - 1) <= 0.10).map(r => r.K))].sort((a, b) => a - b);
    const gaps = {};
    for (let i = 1; i < ks.length; i++) { const g = +(ks[i] - ks[i - 1]).toFixed(2); gaps[g] = (gaps[g] || 0) + 1; gapsAll[g] = (gapsAll[g] || 0) + 1; gapN++; }
    const n = ks.length - 1;
    perExp[e] = { dte: dteOf(e), n: ks.length, le1: n > 0 ? pct(Object.entries(gaps).filter(([g]) => +g <= 1).reduce((a, [, c]) => a + c, 0), n) : NaN, gaps };
  }
  const inWin = rows.filter(r => exps.includes(r.exp));
  const valid = r => r.bid > 0 && r.ask > r.bid;
  const rel = r => (r.ask - r.bid) / ((r.ask + r.bid) / 2);
  // Spanne: je Verfall (≤ 70 Tage) ein Kontrakt, Median über die Verfälle
  const atmC = [], c30 = [], p30 = [];
  let deltaSrc = fields.delta ? 'Quelle' : 'berechnet';
  for (const e of exps) {
    const cs = inWin.filter(r => r.exp === e && valid(r));
    const calls = cs.filter(r => r.type === 'C'), puts = cs.filter(r => r.type === 'P');
    if (calls.length) atmC.push(rel(calls.reduce((a, b) => Math.abs(b.K - S) < Math.abs(a.K - S) ? b : a)));
    const d = r => fields.delta && isFinite(r.delta) ? r.delta : deltaFromMid(r, S, day);
    const pick = (list, target) => {
      let best = null, bd = 1;
      for (const r of list) { const x = Math.abs(Math.abs(d(r)) - target); if (x < bd) { bd = x; best = r; } }
      return bd <= 0.1 ? best : null; // nur, wenn ein Kontrakt mit |Delta| 0,2–0,4 existiert
    };
    const c = pick(calls, 0.3), p = pick(puts, 0.3);
    if (c) c30.push(rel(c));
    if (p) p30.push(rel(p));
  }
  return {
    S, nAll: rows.length, nExpAll: allExp.length, maxDteAll: allExp.length ? dteOf(allExp[allExp.length - 1]) : NaN,
    exps: exps.map(dteOf), near, perExp, gapsAll, gapN,
    validPct: pct(inWin.filter(valid).length, inWin.length), nWin: inWin.length,
    sprAtmC: median(atmC), sprC30: median(c30), sprP30: median(p30), deltaSrc, fields
  };
}

// ---------- Quellen ----------
function loadDolt(sym, day) {
  // DoltHub-Schnappschüsse liegen oft einen Tag später (Samstag) – nächster Schnappschuss bis 3 Tage danach
  for (let k = 0; k <= 3; k++) {
    const d = E.fmtDate(dms(day) + k * DAY);
    if (d >= CUT) break;
    const f = path.join(CACHE, 'chain', sym, d + '.json');
    if (!fs.existsSync(f)) continue;
    const rows = JSON.parse(fs.readFileSync(f, 'utf8')).map(r => ({
      exp: r.expiration, K: +r.strike, type: r.call_put === 'Call' ? 'C' : 'P', bid: num(r.bid), ask: num(r.ask), iv: num(r.vol), delta: num(r.delta), oi: NaN
    }));
    const has = k => rows.some(r => isFinite(r[k]));
    return { rows, S: doltClose(sym, day), snap: d, fields: { S: 'aus stocks.ohlcv', iv: has('iv'), delta: has('delta'), oi: false } };
  }
  return null;
}

function curlJSON(url, keyParam) {
  // Schlüssel über stdin an curl (taucht nicht in Prozessliste oder Logs auf)
  const cfg = keyParam ? `url = "${url}&apikey=${keyParam}"\n` : `url = "${url}"\n`;
  const out = execFileSync('curl', ['-sS', '--max-time', '120', '-K', '-'], { input: cfg, maxBuffer: 1 << 30 }).toString();
  return out;
}

let avStop = null, avCalls = 0;
function loadAV(sym, day) {
  guard(day);
  const f = path.join(RAW, 'av', `${sym}_${day}.json`);
  let txt;
  if (fs.existsSync(f)) txt = fs.readFileSync(f, 'utf8');
  else {
    if (offline || avStop) return null;
    if (!process.env.AV_KEY) { avStop = 'Umgebungsvariable AV_KEY fehlt – kein Abruf.'; return null; }
    if (avCalls >= 18) return null;
    avCalls++;
    log(`AV-Abruf ${avCalls}: HISTORICAL_OPTIONS ${sym} ${day}`);
    try { txt = curlJSON(`https://www.alphavantage.co/query?function=HISTORICAL_OPTIONS&symbol=${sym}&date=${day}`, process.env.AV_KEY); }
    catch (e) { avStop = 'Abruf fehlgeschlagen: ' + String(e.message).split('\n')[0].replace(process.env.AV_KEY, '***'); return null; }
    let j; try { j = JSON.parse(txt); } catch (e) { avStop = 'Antwort ist kein JSON: ' + txt.slice(0, 300).replace(process.env.AV_KEY, '***'); return null; }
    if (!Array.isArray(j.data)) { avStop = 'Antwort ohne Daten: ' + JSON.stringify(j).replace(process.env.AV_KEY, '***'); return null; }
    fs.mkdirSync(path.dirname(f), { recursive: true });
    fs.writeFileSync(f, txt);
  }
  const j = JSON.parse(txt);
  if (!j.data.length) return { rows: [], S: NaN, fields: {}, empty: true };
  const rows = j.data.map(r => ({
    exp: r.expiration, K: +r.strike, type: /^c/i.test(r.type) ? 'C' : 'P', bid: num(r.bid), ask: num(r.ask),
    iv: num(r.implied_volatility), delta: num(r.delta), oi: num(r.open_interest)
  }));
  const has = k => rows.some(r => isFinite(r[k]) && r[k] !== 0);
  const sKey = ['underlying_price', 'underlying_last', 'stock_price'].find(k => k in j.data[0]);
  const S = sKey ? +j.data[0][sKey] : doltClose(sym, day);
  return { rows, S, fields: { S: sKey ? 'ja' : 'nein (Kurs aus DoltHub ergänzt)', iv: has('iv'), delta: has('delta'), oi: has('oi') } };
}

// ThetaData v3: Antwort als Liste von Objekten, {response:[…]} oder spaltenweise {feld:[…]}
function tdRows(j) {
  if (Array.isArray(j)) return j;
  if (j && Array.isArray(j.response)) return j.response;
  if (j && typeof j === 'object') {
    const keys = Object.keys(j).filter(k => Array.isArray(j[k]));
    if (keys.length) return j[keys[0]].map((_, i) => Object.fromEntries(keys.map(k => [k, j[k][i]])));
  }
  return [];
}
let tdStop = null;
function loadTD(sym, day) {
  guard(day);
  const base = process.env.TD_URL || 'http://127.0.0.1:25503';
  const f = path.join(RAW, 'td', `${sym}_${day}.json`), ymd = day.replace(/-/g, '');
  let txt;
  if (fs.existsSync(f)) txt = fs.readFileSync(f, 'utf8');
  else {
    if (offline || tdStop) return null;
    try { txt = curlJSON(`${base}/v3/option/history/eod?symbol=${sym}&expiration=*&start_date=${ymd}&end_date=${ymd}&format=json`); }
    catch (e) { tdStop = `Theta Terminal unter ${base} nicht erreichbar (${String(e.message).split('\n')[0]})`; return null; }
    let j; try { j = JSON.parse(txt); } catch (e) { tdStop = 'Antwort ist kein JSON: ' + txt.slice(0, 300); return null; }
    if (!tdRows(j).length) { tdStop = 'Antwort ohne Daten: ' + txt.slice(0, 300); return null; }
    fs.mkdirSync(path.dirname(f), { recursive: true });
    fs.writeFileSync(f, txt);
  }
  const raw = tdRows(JSON.parse(txt));
  const g = (r, ...ks) => { for (const k of ks) if (r[k] !== undefined) return r[k]; return undefined; };
  let rows = raw.map(r => {
    let exp = String(g(r, 'expiration', 'exp'));
    if (/^\d{8}$/.test(exp)) exp = `${exp.slice(0, 4)}-${exp.slice(4, 6)}-${exp.slice(6)}`;
    return { exp: exp.slice(0, 10), K: num(g(r, 'strike')), type: /^c/i.test(String(g(r, 'right', 'call_put'))) ? 'C' : 'P',
      bid: num(g(r, 'bid', 'closing_bid')), ask: num(g(r, 'ask', 'closing_ask')), iv: num(g(r, 'implied_vol', 'iv')), delta: num(g(r, 'delta')), oi: num(g(r, 'open_interest')),
      S: num(g(r, 'underlying_price')) };
  });
  const S0 = rows.find(r => isFinite(r.S)) ? rows.find(r => isFinite(r.S)).S : doltClose(sym, day);
  if (median(rows.map(r => r.K)) > 50 * S0) rows = rows.map(r => ({ ...r, K: r.K / 1000 })); // Strike in 1/1000 $
  const has = k => rows.some(r => isFinite(r[k]));
  return { rows, S: S0, fields: { S: has('S') ? 'ja' : 'nein (Kurs aus DoltHub ergänzt)', iv: has('iv'), delta: has('delta'), oi: has('oi') } };
}

// ---------- Bericht ----------
const f1 = v => isFinite(v) ? (v * 100).toLocaleString('de-DE', { maximumFractionDigits: 1 }) + ' %' : '–';
const yn = v => v === true ? 'ja' : v === false ? 'nein' : v;
function gapText(g, n) {
  return Object.entries(g).sort((a, b) => b[1] - a[1]).slice(0, 4).map(([k, c]) => `${(+k).toLocaleString('de-DE')} $: ${pct(c, n)} %`).join(', ') || '–';
}
function row(src, sym, day, m, extra) {
  const near = m.near.map(x => `${x.t}→${x.dte ?? '–'}${x.ok ? '' : '✗'}`).join(' ');
  const strikes = Object.values(m.perExp).map(p => `${p.dte}T:${p.n}`).join(' ');
  return `| ${src} | ${sym} | ${day}${extra || ''} | ${m.exps.length} (${m.exps.join(', ')}) | ${near} | ${strikes} | ${gapText(m.gapsAll, m.gapN)} | ${m.validPct} % | ${f1(m.sprAtmC)} | ${f1(m.sprC30)} | ${f1(m.sprP30)} | ${m.fields.S} / ${yn(m.fields.iv)} / ${yn(m.fields.delta)}${m.deltaSrc === 'berechnet' ? ' (ber.)' : ''} / ${yn(m.fields.oi)} |`;
}
// tauglich: SPY-Verfälle nahe 30 und 60 Tagen mit ≥ 80 % der Strike-Abstände ≤ 1 $ (±10 %), ≥ 90 % gültige Bid/Ask, Verfälle nahe 14/30/60
function verdict(list) {
  const spy = list.filter(x => x.sym === 'SPY');
  if (!spy.length) return { ok: null, why: 'keine SPY-Daten' };
  const n = spy.length, bad = { grid: [], near: [], valid: [] };
  let le1 = [];
  for (const { day, m } of spy) {
    let gridOk = true;
    for (const t of [30, 60]) {
      const x = m.near.find(y => y.t === t), pe = x && x.exp && m.perExp[x.exp];
      if (pe) le1.push(isFinite(pe.le1) ? pe.le1 : 0);
      if (!pe || !(pe.le1 >= 80)) gridOk = false;
    }
    if (!gridOk) bad.grid.push(day);
    if (!m.near.every(x => x.ok)) bad.near.push(day);
    if (!(m.validPct >= 90)) bad.valid.push(`${day} (${m.validPct} %)`);
  }
  const why = [];
  if (bad.grid.length) why.push(`1-$-Raster bei 30/60 T fehlt an ${bad.grid.length} von ${n} Tagen (Anteil Abstände ≤ 1 $: ${Math.min(...le1)}–${Math.max(...le1)} %)`);
  if (bad.near.length) why.push(`kein Verfall nahe 14/30/60 T: ${bad.near.join(', ')}`);
  if (bad.valid.length) why.push(`< 90 % gültige Bid/Ask: ${bad.valid.join(', ')}`);
  return { ok: !why.length, why: why.length ? why.join('; ') : `alle Kriterien an ${n} von ${n} Tagen erfüllt` };
}

const results = { dolt: [], av: [], td: [] };
const notes = [];
if (want('dolt')) for (const sym of AV_SYMS) for (const day of AV_DAYS) {
  const d = loadDolt(sym, day);
  if (!d) { notes.push(`DoltHub ${sym} ${day}: kein Schnappschuss im Zwischenspeicher (python3 tools/dolthub_fetch.py ${sym} laden)`); continue; }
  results.dolt.push({ sym, day, snap: d.snap, m: metrics(d.rows, d.S, d.snap, d.fields) });
}
if (want('av')) for (const day of AV_DAYS) for (const sym of AV_SYMS) {
  const d = loadAV(sym, day);
  if (!d) continue;
  if (d.empty) { notes.push(`Alpha Vantage ${sym} ${day}: leere Antwort`); continue; }
  results.av.push({ sym, day, m: metrics(d.rows, d.S, day, d.fields) });
}
if (avStop) notes.push('Alpha Vantage: ' + avStop);
if (want('td')) for (const day of TD_DAYS) for (const sym of TD_SYMS) {
  const d = loadTD(sym, day);
  if (d) results.td.push({ sym, day, m: metrics(d.rows, d.S, day, d.fields) });
}
if (tdStop) notes.push('ThetaData: ' + tdStop);

const out = [];
out.push('DATENPRÜFUNG');
out.push(`Verfälle bis ${MAX_DTE} Tage · Strikes ±10 % um den Kurs · gültig = Bid > 0 und Ask > Bid · Spanne = (Ask−Bid)/Mitte, Median über die Verfälle ≤ ${MAX_DTE} T`);
out.push(`„nahe“: 14 ± 4, 30 ± 7, 60 ± 10 Tage (✗ = keiner). Delta ≈ 0,3: |Delta| 0,2–0,4, sonst ausgelassen. (ber.) = Delta aus der Mitte per Black-Scholes berechnet.`);
out.push('');
out.push('| Quelle | Symbol | Tag | Verfälle ≤ 70 T (Restlaufzeiten) | nahe 14/30/60 | Strikes ±10 % je Verfall | Strike-Abstände | gültige Bid/Ask | Spanne Call ATM | Spanne Call Δ0,3 | Spanne Put Δ0,3 | Kurs / IV / Delta / OI |');
out.push('|---|---|---|---|---|---|---|---|---|---|---|---|');
for (const x of results.av) out.push(row('Alpha Vantage', x.sym, x.day, x.m));
for (const x of results.td) out.push(row('ThetaData', x.sym, x.day, x.m));
for (const x of results.dolt) out.push(row('DoltHub', x.sym, x.day, x.m, x.snap !== x.day ? ` (Schnappschuss ${x.snap})` : ''));
if (results.av.length) {
  out.push('');
  out.push('Alpha Vantage – vollständige Kette je Abruf? ' + results.av.map(x => `${x.sym} ${x.day}: ${x.m.nExpAll} Verfälle, längster ${x.m.maxDteAll} T, ${x.m.nAll} Kontrakte`).join(' · '));
}
out.push('');
out.push('| Quelle | Bewertung | Begründung |');
out.push('|---|---|---|');
for (const [k, name] of [['av', 'Alpha Vantage'], ['td', 'ThetaData'], ['dolt', 'DoltHub']]) {
  if (!results[k].length) { out.push(`| ${name} | nicht geprüft | keine Daten abgerufen (siehe Hinweise) |`); continue; }
  const v = verdict(results[k]);
  out.push(`| ${name} | ${v.ok ? 'tauglich' : v.ok === false ? 'nicht tauglich' : 'offen'} | ${v.why} |`);
}
if (notes.length) { out.push(''); out.push('Hinweise:'); for (const n of notes) out.push('- ' + n); }
console.log(out.join('\n'));
