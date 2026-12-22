#!/usr/bin/env node
// Kommandozeilen-Tester: rechnet Testaufträge aus dem Strategie-Chat mit den echten Daten in docs/data.
//
//   node tools/bt.js auftrag.json            Testauftrag (format "optbt-auftrag-1") → OPTBT-REPORT
//   node tools/bt.js -                       dasselbe, Auftrag von der Standardeingabe
//   node tools/bt.js --sym SPY einst.json    Einzellauf mit App-Einstellungen ("optbt-1") → OPTBT-ERGEBNIS
//   Statt einer Datei geht auch der JSON-Text direkt als Argument. --out datei.md schreibt den Bericht zusätzlich in eine Datei.
//   --quelle av: Alpha-Vantage-Daten aus av-data/ (tägliche Ketten ab 2008, nur bis 2024-12-31).
//   --holdout:   mit --quelle av auch die gesperrten Daten ab 2025-01-01 laden (nur für die Endprüfung).
//
// Das Format ist in CHAT-ANLEITUNG.md beschrieben. Keine Abhängigkeiten außer Node.
'use strict';
const fs = require('fs');
const path = require('path');
const E = require('../docs/engine.js');

const DATA_DIR = path.join(__dirname, '..', 'docs', 'data');
const AV = require('./av_load.js');
const QUELLEN = { dolthub: 'DoltHub', av: 'Alpha Vantage' };
// Datenquelle für diesen Aufruf; holdout nur über die Kommandozeile (--holdout), nie aus dem Auftrag
const SRC = { quelle: 'dolthub', holdout: false, maxDte: 90 };
const MAX_RUNS = 3000;
// Grundeinstellungen wie in der App direkt nach dem Laden echter Daten
const APP_BASIS = { ...E.DEFAULTS, ...E.PRESETS.csp.exit, legs: E.PRESETS.csp.legs, preset: 'csp', ivMode: 'data', pricing: 'chain', fill: 'bidask', sizePct: 20 };
const BOOL = new Set(Object.keys(E.DEFAULTS).filter(k => typeof E.DEFAULTS[k] === 'boolean'));
const NUMS = new Set(Object.keys(E.DEFAULTS).filter(k => typeof E.DEFAULTS[k] === 'number'));

// ---------- Hilfen ----------
function fail(msg) { console.error('Fehler: ' + msg); process.exit(1); }
function toNum(v, key) {
  const n = typeof v === 'number' ? v : parseFloat(String(v).trim().replace(',', '.'));
  if (!isFinite(n)) fail(`"${key}" ist keine Zahl: ${JSON.stringify(v)}`);
  return n;
}
function parseJSONText(raw) {
  const m = raw.match(/\{[\s\S]*\}/);
  if (!m) fail('Kein JSON-Block gefunden.');
  try { return JSON.parse(m[0]); } catch (e) { fail('JSON ungültig: ' + e.message); }
}
const p1 = (v) => isFinite(v) ? (v * 100).toFixed(1) + ' %' : '–';
const f2 = (v) => isFinite(v) ? v.toFixed(2) : (v === Infinity ? '∞' : '–');

// ---------- Daten ----------
const dataCache = new Map();
function loadData(sym) {
  sym = String(sym).toUpperCase();
  if (dataCache.has(sym)) return dataCache.get(sym);
  if (!/^[A-Z0-9.^-]+$/.test(sym)) fail('Ungültiges Symbol: ' + sym);
  if (SRC.quelle === 'av') {
    let d;
    try { d = AV.engineData(sym, { holdout: SRC.holdout, maxDte: SRC.maxDte }); } catch (e) { fail(e.message); }
    if (d.dates.length < 3) fail(`Zu wenige Alpha-Vantage-Daten für ${sym}.`);
    dataCache.set(sym, d);
    return d;
  }
  const csv = path.join(DATA_DIR, sym + '.csv');
  if (!fs.existsSync(csv)) {
    const avail = fs.readdirSync(DATA_DIR).filter(f => f.endsWith('.csv')).map(f => f.slice(0, -4));
    fail(`Keine Daten für ${sym}. Vorhanden: ${avail.join(', ')}. Weitere mit: python3 tools/dolthub_fetch.py ${sym}`);
  }
  const d = E.parseCSV(fs.readFileSync(csv, 'utf8'));
  d.symbol = sym;
  const ch = path.join(DATA_DIR, sym + '.chain.json');
  d.chain = fs.existsSync(ch) ? JSON.parse(fs.readFileSync(ch, 'utf8')) : null;
  const rates = path.join(DATA_DIR, 'rates.csv');
  if (fs.existsSync(rates)) E.attachRates(d, fs.readFileSync(rates, 'utf8'));
  dataCache.set(sym, d);
  return d;
}

// ---------- Einstellungen ----------
function normLegs(legs) {
  if (!Array.isArray(legs) || !legs.length) fail('"legs" muss eine Liste mit mindestens einem Bein sein.');
  return legs.map((L, i) => {
    if (!['C', 'P', 'S'].includes(L.kind)) fail(`Bein ${i + 1}: kind muss C, P oder S sein.`);
    const side = +L.side;
    if (![1, -1].includes(side)) fail(`Bein ${i + 1}: side muss 1 (Long) oder -1 (Short) sein.`);
    if (L.kind === 'S') return { kind: 'S', side, qty: Math.max(1, Math.round(+L.qty || 1)) };
    if (!['delta', 'pct', 'width'].includes(L.mode)) fail(`Bein ${i + 1}: mode muss delta, pct oder width sein.`);
    const out = { qty: 1, ref: 1, value: 0, ...L, side };
    out.qty = Math.max(1, Math.round(toNum(out.qty, 'qty')));
    out.value = toNum(out.value, `Bein ${i + 1} value`);
    out.ref = Math.round(toNum(out.ref, 'ref'));
    if (out.dte != null && out.dte !== '') { out.dte = Math.round(toNum(out.dte, `Bein ${i + 1} dte`)); if (!(out.dte > 0)) delete out.dte; } else delete out.dte;
    return out;
  });
}
// Wendet Einstellungen (wie in der App beim Einfügen) auf eine Konfiguration an.
// Eine Vorlage (preset) setzt zuerst Beine und Ausstieg, ausdrücklich angegebene Werte gehen vor.
function applyCfg(base, o) {
  const c = { ...base, legs: base.legs.map(L => ({ ...L })) };
  if (o.preset && o.preset !== base.preset && E.PRESETS[o.preset]) {
    const p = E.PRESETS[o.preset];
    c.legs = p.legs.map(L => ({ ...L }));
    Object.assign(c, p.exit);
  }
  for (const [k, v] of Object.entries(o)) {
    if (k === 'format' || k === 'legs') continue;
    if (NUMS.has(k)) c[k] = toNum(v, k);
    else if (BOOL.has(k)) c[k] = v === true || v === 'true' || v === 1;
    else c[k] = v;
  }
  if (o.legs != null) c.legs = normLegs(o.legs);
  if (!c.ivrMax) c.ivrMax = 100;
  return c;
}
function unknownKeys(o) {
  return Object.keys(o).filter(k => !(k in APP_BASIS) && !['format', 'legs', 'preset'].includes(k));
}
// Unbekannte Felder führen zum Abbruch statt still ignoriert zu werden (Tippfehler würden sonst Standardwerte rechnen).
const AUFTRAG_KEYS = ['format', 'titel', 'ziel', 'quelle', 'basis', 'symbole', 'varianten', 'zeitraeume', 'sortierung', 'top', 'mindestTrades'];
const LEG_KEYS = ['kind', 'side', 'qty', 'mode', 'value', 'ref', 'dte'];
function checkLegs(legs, where) {
  if (!Array.isArray(legs)) return;
  legs.forEach((L, i) => {
    const u = Object.keys(L || {}).filter(k => !LEG_KEYS.includes(k));
    if (u.length) fail(`Unbekannte Felder in ${where} Bein ${i + 1}: ${u.join(', ')}. Erlaubt: ${LEG_KEYS.join(', ')}.`);
  });
}
function checkCfgKeys(o, where) {
  const u = unknownKeys(o);
  if (u.length) fail(`Unbekannte Felder in ${where}: ${u.join(', ')}. Bitte Schreibweise prüfen oder Feld entfernen (siehe CHAT-ANLEITUNG.md).`);
  checkLegs(o.legs, where);
}
function checkAuftrag(o) {
  const top = Object.keys(o).filter(k => !AUFTRAG_KEYS.includes(k));
  if (top.length) fail(`Unbekannte Felder im Testauftrag: ${top.join(', ')}. Erlaubt: ${AUFTRAG_KEYS.join(', ')}.`);
  checkCfgKeys(o.basis || {}, '"basis"');
  for (const [k, v] of Object.entries(o.varianten || {})) {
    const m = k.match(/^bein(\d+)\.(\w+)$/i) || k.match(/^legs\[(\d+)\]\.(\w+)$/);
    if (m) { if (!LEG_KEYS.includes(m[2])) fail(`Variante "${k}": unbekanntes Bein-Feld "${m[2]}". Erlaubt: ${LEG_KEYS.join(', ')}.`); continue; }
    if (k === 'legs') { (Array.isArray(v) ? v : [v]).forEach((L, j) => checkLegs(L, `Variante "legs" Wert ${j + 1}`)); continue; }
    if (k === 'preset') continue;
    if (!(k in APP_BASIS)) fail(`Variante "${k}": unbekanntes Einstellungsfeld. Bitte Schreibweise prüfen (siehe CHAT-ANLEITUNG.md).`);
  }
  (Array.isArray(o.zeitraeume) ? o.zeitraeume : []).forEach((z, i) => {
    const u = Object.keys(z || {}).filter(k => !['von', 'bis'].includes(k));
    if (u.length) fail(`Unbekannte Felder in "zeitraeume" Eintrag ${i + 1}: ${u.join(', ')}. Erlaubt: von, bis.`);
  });
  if (o.quelle != null && !QUELLEN[o.quelle]) fail(`"quelle" unbekannt: ${JSON.stringify(o.quelle)}. Erlaubt: ${Object.keys(QUELLEN).join(', ')}.`);
  if (o.sortierung != null && !METRICS[o.sortierung]) fail(`"sortierung" unbekannt: ${JSON.stringify(o.sortierung)}. Erlaubt: ${Object.keys(METRICS).join(', ')}.`);
}
// Variantenpfade: "dte", "sl", "bein1.value" (1-basiert), auch "legs[0].value" (0-basiert)
function setPath(cfg, key, v) {
  let m = key.match(/^bein(\d+)\.(\w+)$/i) || null, idx;
  if (m) idx = +m[1] - 1;
  else if ((m = key.match(/^legs\[(\d+)\]\.(\w+)$/))) idx = +m[1];
  if (m) {
    if (!cfg.legs[idx]) fail(`Variante "${key}": Bein ${idx + 1} gibt es nicht.`);
    cfg.legs = cfg.legs.map(L => ({ ...L }));
    cfg.legs = normLegs(Object.assign(cfg.legs, { [idx]: { ...cfg.legs[idx], [m[2]]: v } }));
    return cfg;
  }
  if (key === 'legs') { cfg.legs = normLegs(v); return cfg; }
  return applyCfg(cfg, { [key]: v });
}

// ---------- Rechnen ----------
function run(sym, cfg) {
  const d = loadData(sym);
  if (cfg.pricing === 'chain' && !d.chain) fail(`${sym} hat keine Optionsketten – pricing "model" verwenden.`);
  if (cfg.ivMode === 'data' && !d.iv) fail(`${sym} hat keine IV-Spalte – ivMode "hv" verwenden.`);
  const r = E.backtest(d, cfg);
  const s = r.stats;
  return {
    r, sym,
    cagr: s.cagr, maxDD: s.maxDD, sharpe: s.sharpe, calmar: s.calmar, trades: s.trades, winRate: s.winRate,
    pf: s.profitFactor, worst: s.worstTrade, total: s.totalReturn, years: s.years,
    modelExits: cfg.pricing === 'chain' ? s.trades - s.quotedExits - s.surfaceExits : 0,
    skippedMargin: s.skippedMargin, maxMarginPct: s.maxMarginPct, earnRisk: !!d.earn && !cfg.earnAvoid,
    bench: s.bench, from: E.fmtDate(r.dates[0]), to: E.fmtDate(r.dates[r.dates.length - 1]),
    ...kontrakt(r)
  };
}
// Kennzahlen je Kontrakt (eine Einheit der Strategie, alle Beine): Kapitalbedarf, schlechtester Verlust, Prämien
function median(a) { const b = a.filter(isFinite).sort((x, y) => x - y); if (!b.length) return NaN; const m = b.length >> 1; return b.length % 2 ? b[m] : (b[m - 1] + b[m]) / 2; }
function kontrakt(r) {
  const t = r.trades.filter(x => x.units > 0);
  const per = (f) => t.map(x => f(x) / x.units);
  const gz = t.filter(x => x.reason === 'Gewinnziel');
  return {
    kapMed: median(per(x => x.margin)), kapMax: t.length ? Math.max(...per(x => x.margin)) : NaN,
    worstK: t.length ? Math.min(...per(x => x.pnl)) : NaN,
    premFill: mean(per(x => x.fillPremium)), premMid: mean(per(x => x.premium)), feesK: mean(per(x => x.fees)),
    gzN: gz.length, gzLoss: gz.filter(x => x.pnl < 0).length
  };
}
// Stressfenster: Drawdown von Strategie und Kaufen & Halten innerhalb des Fensters (Spitze ab Fensterbeginn)
const STRESS = [['Finanzkrise', '2008-09-01', '2009-03-31'], ['US-Rating 2011', '2011-07-01', '2011-10-31'], ['China/Öl', '2015-08-01', '2016-02-29'],
  ['Q4 2018', '2018-10-01', '2018-12-31'], ['Corona', '2020-02-15', '2020-04-30'], ['Bärenmarkt 2022', '2022-01-01', '2022-10-31']];
function windowDD(dates, eq, von, bis) {
  const a = E.parseDate(von), b = E.parseDate(bis);
  let peak = -Infinity, dd = 0, n = 0;
  for (let k = 0; k < dates.length; k++) {
    if (dates[k] < a || dates[k] > b) continue;
    n++; if (eq[k] > peak) peak = eq[k];
    if (peak > 0) dd = Math.max(dd, (peak - eq[k]) / peak);
  }
  return n >= 20 ? dd : NaN;
}
function stressText(x) {
  const r = x.r;
  // offen im Fenster: mindestens eine Position, die sich mit dem Fenster überschneidet
  const active = (von, bis) => r.trades.some(t => t.entry <= bis && t.exit >= von);
  const parts = STRESS.map(([name, von, bis]) => {
    const dd = windowDD(r.dates, r.equity, von, bis);
    return isFinite(dd) ? `${name} ${active(von, bis) ? p1(dd) : 'keine Trades'} (Halten ${p1(windowDD(r.dates, r.bench, von, bis))})` : null;
  }).filter(Boolean);
  return parts.length ? parts.join(', ') : 'kein Stressfenster im Zeitraum';
}
const f0 = (v) => isFinite(v) ? v.toFixed(0) : '–';
const METRICS = { sharpe: 'Sharpe', cagr: 'Rendite p.a.', calmar: 'Calmar', pf: 'Profit-Faktor' };
function score(x, metric) { const v = x[metric]; return isFinite(v) ? v : (v === Infinity ? 99 : -99); }

// Vollständige Einstellungen im App-Format (alle Felder, damit beim Einfügen nichts Altes stehen bleibt)
function appJSON(c) {
  const exp = { format: 'optbt-1' };
  for (const k of Object.keys(APP_BASIS)) if (k !== 'ivrLookback' && k !== 'legs') exp[k] = c[k];
  exp.legs = c.legs.map(L => L.kind === 'S' ? { kind: 'S', side: L.side, qty: L.qty } : { kind: L.kind, side: L.side, qty: L.qty, mode: L.mode, value: L.value, ...(L.mode === 'width' ? { ref: L.ref } : {}), ...(L.dte > 0 ? { dte: L.dte } : {}) });
  return exp;
}

// ---------- Einzellauf: gleicher Text wie "Ergebnis kopieren" in der App ----------
function resultText(res, cfg) {
  const { r } = res, s = r.stats, b = s.bench, c = cfg;
  const yb = new Map(b.years.map(y => [y.year, y.ret]));
  return [
    'OPTBT-ERGEBNIS',
    `Daten: ${res.sym}, ${res.from} bis ${res.to}, ${r.dates.length} Handelstage`,
    `Strategie: ${(E.PRESETS[c.preset] || { name: 'Eigene' }).name} (${E.describeLegs(c.legs)})`,
    'Einstellungen: ' + JSON.stringify(appJSON(c)),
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
      ? `Hinweis: echte Optionskurse (${quelleText()}), Ausführung ${c.fill === 'bidask' ? 'zu Bid/Ask' : 'zur Mitte ± ' + c.slippage}. Einstiege zu echten Kursen; Ausstiege: ` + Object.entries(E.exitKinds(s)).map(([k, v]) => `${k} ${v}`).join(', ') + ' (IV-Fläche: Spread geschätzt).'
      : `Hinweis: Optionspreise modelliert (Black-Scholes, IV ${c.ivMode === 'hv' ? 'HV×' + c.ivMult + '+' + c.ivAdd + ' %' : c.ivMode === 'data' ? 'echte IV aus Daten' : 'fest ' + c.ivFixed + ' %'}, Skew ${c.skew}).`
  ].join('\n');
}

function quelleText() {
  if (SRC.quelle !== 'av') return 'DoltHub';
  return 'Alpha Vantage, tägliche Ketten, IV/Delta selbst berechnet' + (SRC.holdout ? ', INKLUSIVE HOLDOUT ab ' + AV.HOLDOUT_AB : ', Holdout ab ' + AV.HOLDOUT_AB + ' gesperrt');
}
// Verfälle, die geladen werden müssen: etwas mehr als die größte Laufzeit, damit der nächstliegende Verfall dabei ist
function setMaxDte(dtes) {
  const m = Math.max(...dtes.map(Number).filter(isFinite), 1);
  SRC.maxDte = Math.min(90, Math.ceil(m * 1.5) + 14);
}
// Ohne --holdout darf kein Zeitraum in den gesperrten Bereich zeigen (sonst würde still kürzer gerechnet)
function checkHoldout(cfgs, periods) {
  if (SRC.quelle !== 'av' || SRC.holdout) return;
  const bad = [...cfgs.flatMap(c => [c.startDate, c.endDate]), ...periods.map(z => z.von)].filter(d => d && String(d) >= AV.HOLDOUT_AB);
  if (bad.length) fail(`Datum ${bad[0]} liegt im gesperrten Holdout (ab ${AV.HOLDOUT_AB}). Die Alpha-Vantage-Daten reichen ohne --holdout nur bis 2024-12-31.`);
}

// ---------- Testauftrag ----------
function cartesian(entries) {
  let out = [[]];
  for (const [k, vals] of entries) out = out.flatMap(acc => vals.map(v => [...acc, [k, v]]));
  return out;
}
function label(combo) { return combo.length ? combo.map(([k, v]) => `${k}=${typeof v === 'object' ? JSON.stringify(v) : v}`).join(', ') : 'Basis'; }
function mean(a) { const f = a.filter(isFinite); return f.length ? f.reduce((x, y) => x + y, 0) / f.length : NaN; }
function exBestYear(years) {
  if (years.length < 2) return NaN;
  const best = Math.max(...years.map(y => y.ret));
  let skipped = false, g = 1;
  for (const y of years) { if (!skipped && y.ret === best) { skipped = true; continue; } g *= 1 + y.ret; }
  return g - 1;
}

function auftrag(o) {
  const lines = [];
  const out = (s = '') => lines.push(s);
  checkAuftrag(o);
  const basisIn = o.basis || {};
  const basis = applyCfg(APP_BASIS, basisIn);
  const symbols = (Array.isArray(o.symbole) && o.symbole.length ? o.symbole : ['SPY']).map(s => String(s).toUpperCase());
  const metric = METRICS[o.sortierung] ? o.sortierung : 'sharpe';
  const topN = Math.max(1, Math.min(10, Math.round(+o.top || 3)));
  const minTrades = isFinite(+o.mindestTrades) && o.mindestTrades !== undefined ? +o.mindestTrades : 30;
  const varEntries = Object.entries(o.varianten || {}).map(([k, v]) => [k, Array.isArray(v) ? v : [v]]);
  for (const [k, v] of varEntries) if (!v.length) fail(`Variante "${k}" hat keine Werte.`);
  const combos = cartesian(varEntries);
  const periods = Array.isArray(o.zeitraeume) && o.zeitraeume.length
    ? o.zeitraeume.map(z => ({ von: z.von || '', bis: z.bis || '' }))
    : [{ von: '', bis: '2021-12-31' }, { von: '2022-01-01', bis: '' }];
  const runsMain = combos.length * symbols.length;
  if (runsMain > MAX_RUNS) fail(`${runsMain} Läufe sind zu viele (max. ${MAX_RUNS}). Bitte weniger Werte je Variante.`);
  if (o.quelle) SRC.quelle = o.quelle;
  if (SRC.holdout && SRC.quelle !== 'av') fail('--holdout gilt nur für die Quelle "av".');
  const cfgs = combos.map(combo => { let c = { ...basis, legs: basis.legs.map(L => ({ ...L })) }; combo.forEach(([k, v]) => { c = setPath(c, k, v); }); return c; });
  checkHoldout([basis, ...cfgs], periods);
  setMaxDte([basis, ...cfgs].flatMap(c => [c.dte, ...c.legs.map(L => L.dte || 0)]));
  symbols.forEach(loadData);

  // 1) Raster auf allen Symbolen, voller Zeitraum
  const rows = combos.map((combo, i) => {
    let cfg = { ...basis, legs: basis.legs.map(L => ({ ...L })) };
    // Vorlage zuerst, damit ausdrücklich variierte Werte gewinnen
    combo.filter(([k]) => k === 'preset').forEach(([k, v]) => { cfg = setPath(cfg, k, v); });
    combo.filter(([k]) => k !== 'preset').forEach(([k, v]) => { cfg = setPath(cfg, k, v); });
    const res = symbols.map(s => run(s, cfg));
    // Ausführung zur Mitte bzw. zu Bid/Ask zum Vergleich für jede Variante
    const altFill = cfg.pricing === 'chain' ? (cfg.fill === 'bidask' ? 'mid' : 'bidask') : null;
    const alt = altFill ? symbols.map(s => run(s, { ...cfg, fill: altFill })) : null;
    const sc = mean(res.map(x => score(x, metric)));
    const thin = res.some(x => x.trades < minTrades);
    return { i: i + 1, combo, cfg, res, alt, altFill, sc, thin };
  });
  const ranked = rows.filter(r => !r.thin).sort((a, b) => b.sc - a.sc);
  const thinRows = rows.filter(r => r.thin);
  const tops = ranked.slice(0, topN);

  // Kopf
  out('OPTBT-REPORT');
  if (o.titel) out('Auftrag: ' + o.titel);
  if (o.ziel) out('Ziel: ' + o.ziel);
  const d0 = loadData(symbols[0]);
  out(`Daten: ${symbols.join(', ')} (${quelleText()}), ${rows[0].res[0].from} bis ${rows[0].res[0].to}` + (basis.startDate || basis.endDate ? ' (begrenzt durch startDate/endDate)' : ''));
  out(`Strategie-Basis: ${(E.PRESETS[basis.preset] || { name: 'Eigene' }).name} (${E.describeLegs(basis.legs)}), Preise: ${basis.pricing === 'chain' ? 'echte Ketten, Ausführung ' + basis.fill : 'Modell, IV ' + basis.ivMode}` +
    `; Zinsen ${basis.rData ? 'echt' : 'fest ' + basis.r + ' %'}; Kaufen & Halten ${basis.divs ? 'mit' : 'ohne'} Dividenden${basis.earnAvoid ? '; keine Position über Quartalszahlen' : ''}`);
  out(`Getestet: ${combos.length} Varianten × ${symbols.length} Symbol(e) = ${runsMain} Läufe. Sortiert nach ${METRICS[metric]} (Mittel über die Symbole). Varianten mit < ${minTrades} Trades auf einem Symbol werden nicht gerankt.`);
  if (d0 && !d0.chain && basis.pricing === 'chain') out('Achtung: keine Optionsketten vorhanden.');
  out();

  // 2) Tabelle aller Varianten
  out('## Alle Varianten (voller Zeitraum)');
  const bench = symbols.map((s, k) => `${s}: Halten ${p1(rows[0].res[k].bench.cagr)} p.a., Sharpe ${f2(rows[0].res[k].bench.sharpe)}, max. DD ${p1(rows[0].res[k].bench.maxDD)}`);
  out('Vergleich Kaufen & Halten – ' + bench.join(' | '));
  out();
  out('| Nr | Variante | ' + symbols.map(s => `${s} p.a. / DD / Sharpe / Trades`).join(' | ') + ` | Ø ${METRICS[metric]} |`);
  out('|---|---|' + symbols.map(() => '---|').join('') + '---|');
  const order = [...ranked, ...thinRows];
  for (const r of order) {
    out(`| ${r.i}${r.thin ? '*' : ''} | ${label(r.combo)} | ` + r.res.map(x => `${p1(x.cagr)} / ${p1(x.maxDD)} / ${f2(x.sharpe)} / ${x.trades}`).join(' | ') + ` | ${f2(r.sc)} |`);
  }
  if (thinRows.length) out(`\n* zu wenige Trades (< ${minTrades}), nicht gerankt.`);
  out();

  // 2b) Kosten und Risiko je Variante und Symbol ($ je Kontrakt = eine Einheit der Strategie mit allen Beinen)
  out('## Kosten und Risiko je Variante ($ je Kontrakt)');
  out('| Nr | Symbol | p.a. ' + basis.fill + ' | p.a. ' + (rows[0].altFill || '–') + ' | PF | Kapital Median / Max | schlechtester Trade | Ø Prämie Ausführung / Mitte | Ø Gebühren (% der Prämie) | Gewinnziel mit Verlust | übersprungen | Ausstiege |');
  out('|---|---|---|---|---|---|---|---|---|---|---|---|');
  for (const r of order) {
    r.res.forEach((x, k) => {
      const a = r.alt ? r.alt[k] : null;
      const skip = E.skipReasons(x.r.stats).filter(([, v]) => v).map(([n, v]) => `${n} ${v}`).join(', ') || '–';
      const ex = Object.entries(E.exitKinds(x.r.stats)).map(([n, v]) => `${n} ${v}`).join(', ');
      const feePct = Math.abs(x.premFill) > 0 ? ` (${(x.feesK / Math.abs(x.premFill) * 100).toFixed(0)} %)` : '';
      out(`| ${r.i} | ${x.sym} | ${p1(x.cagr)} | ${a ? p1(a.cagr) : '–'} | ${f2(x.pf)} | ${f0(x.kapMed)} / ${f0(x.kapMax)} | ${f0(x.worstK)} | ${f2(x.premFill)} / ${f2(x.premMid)} | ${f2(x.feesK)}${feePct} | ${x.gzN ? `${x.gzLoss} von ${x.gzN} (${p1(x.gzLoss / x.gzN)})` : '–'} | ${skip} | ${ex} |`);
    });
  }
  out('Prämie > 0 = Einnahme. Gebühren je Kontrakt für Ein- und Ausstieg. Kapital = max. Verlust zu Ausführungspreisen inkl. Gebühren.');
  out();
  out('## Drawdown in Stressfenstern (Strategie, in Klammern Kaufen & Halten)');
  for (const r of order) out(`- ${r.i} ${label(r.combo)}: ` + r.res.map(x => `${x.sym}: ${stressText(x)}`).join(' | '));
  out('„keine Trades“ = im Fenster war keine Position offen (kein Risiko gemessen, z. B. weil das Kapital aufgebraucht war).');
  out();
  out('## Kapital aufgebraucht und Verfall trotz closeDte');
  const notes = order.flatMap(r => r.res.map(x => [r, x, E.runNotes(x.r.stats, r.cfg)])).filter(([, , n]) => n.length);
  for (const [r, x, n] of notes) out(`- ${r.i} ${x.sym}: ${n.join(' | ')}`);
  if (!notes.length) out('Nichts zu melden: Das Kapital reichte immer, kein Verfall trotz closeDte.');
  out();

  if (!tops.length) {
    out('Keine Variante hat genügend Trades für ein Ranking.');
    return lines.join('\n');
  }

  // 3) Robustheit der besten Varianten
  out(`## Top ${tops.length}: Robustheit`);
  const sym0 = symbols;
  tops.forEach((t, rank) => {
    out();
    out(`### ${rank + 1}. Variante ${t.i}: ${label(t.combo)}`);
    const warn = [];
    for (const x of t.res) {
      const exb = exBestYear(x.years);
      out(`${x.sym}: ${p1(x.cagr)} p.a. (Halten ${p1(x.bench.cagr)}), max. DD ${p1(x.maxDD)} (Halten ${p1(x.bench.maxDD)}), Sharpe ${f2(x.sharpe)}, Calmar ${f2(x.calmar)}, ${x.trades} Trades, Treffer ${p1(x.winRate)}, Profit-Faktor ${f2(x.pf)}, schlechtester Trade ${f2(x.worst)}, max. Kapitalbedarf ${p1(x.maxMarginPct)}`);
      out(`  Ø Prämie (Ausführung) ${f2(x.r.stats.avgFillPremium)}, Ø Gebühren je Trade ${f2(x.r.stats.avgFees)} | übersprungen: ` + E.skipReasons(x.r.stats).filter(([, v]) => v).map(([k, v]) => `${k} ${v}`).join(', ') + ` | Ausstiege: ` + Object.entries(E.exitKinds(x.r.stats)).map(([k, v]) => `${k} ${v}`).join(', '));
      out(`  Jahre: ` + x.years.map(y => `${y.year} ${p1(y.ret)}`).join(', '));
      if (isFinite(exb) && exb <= 0 && x.total > 0) warn.push(`${x.sym}: Ohne das beste Jahr bleibt kein Gewinn (${p1(exb)}) – Ergebnis hängt an einem Jahr.`);
      if (x.trades && x.modelExits / x.trades > 0.2) warn.push(`${x.sym}: ${x.modelExits} von ${x.trades} Ausstiegen nur per Modell bewertet.`);
      if (x.maxMarginPct < 0.2) warn.push(`${x.sym}: Höchstens ${p1(x.maxMarginPct)} des Kapitals im Einsatz – die Rendite stammt großteils aus Zinsen auf das Bargeld. Für einen fairen Vergleich sizing "pct" verwenden.`);
      if (x.earnRisk) warn.push(`${x.sym}: Einzelaktie – Positionen laufen auch über Quartalszahlen (Kurssprünge). Zum Vergleich mit "earnAvoid": true rechnen.`);
      if (x.skippedMargin > x.trades) warn.push(`${x.sym}: ${x.skippedMargin} Einstiege wegen Kapital übersprungen.`);
      if (x.pf < 1 && x.total > 0) warn.push(`${x.sym}: Profit-Faktor ${f2(x.pf)} < 1 – die Optionstrades verlieren, der Gewinn stammt nur aus Zinsen auf das Bargeld (cashInterest).`);
      if (x.maxDD > x.bench.maxDD) warn.push(`${x.sym}: Drawdown größer als bei Kaufen & Halten.`);
    }
    // Teilzeiträume
    const per = [];
    for (const z of periods) {
      const cfg = { ...t.cfg, startDate: z.von, endDate: z.bis };
      for (const s of sym0) {
        let x;
        try { x = run(s, cfg); } catch (e) { continue; }
        per.push(`${s} ${x.from}–${x.to}: ${p1(x.cagr)} p.a. (Halten ${p1(x.bench.cagr)}), DD ${x.trades ? p1(x.maxDD) : 'keine Trades'} (Halten ${p1(x.bench.maxDD)}), Sharpe ${x.trades ? f2(x.sharpe) : '–'} (Halten ${f2(x.bench.sharpe)}), ${x.trades} Trades` + (x.r.stats.capitalOut ? `, Kapital reicht ab ${x.r.stats.capitalOut.date} nicht mehr` : ''));
        if (x.cagr < 0) warn.push(`${s}: Verlust im Zeitraum ${x.from} bis ${x.to} (${p1(x.cagr)} p.a.).`);
      }
    }
    out('Teilzeiträume: ' + (per.length ? '\n  ' + per.join('\n  ') : 'keine'));
    // Ausführung und Preismodell
    if (t.cfg.pricing === 'chain') {
      const alt = t.altFill;
      const fx = t.alt;
      const mx = symbols.map(s => run(s, { ...t.cfg, pricing: 'model', ivMode: 'data' }));
      out(`Ausführung "${alt}" statt "${t.cfg.fill}": ` + fx.map(x => `${x.sym} ${p1(x.cagr)} p.a., Sharpe ${f2(x.sharpe)}`).join(' | '));
      out('Zum Vergleich Modell (Black-Scholes, echte IV): ' + mx.map(x => `${x.sym} ${p1(x.cagr)} p.a., Sharpe ${f2(x.sharpe)}`).join(' | '));
      fx.forEach((x, k) => {
        const [bid, mid] = t.cfg.fill === 'bidask' ? [t.res[k].cagr, x.cagr] : [x.cagr, t.res[k].cagr];
        if (mid - bid > Math.max(0.02, Math.abs(bid) * 0.5)) warn.push(`${x.sym}: stark spread-empfindlich (mid ${p1(mid)} gegenüber Bid/Ask ${p1(bid)} p.a.) – reale Ausführung entscheidet.`);
      });
    }
    // Nachbarn im Raster: Plateau oder Einzelspitze?
    const nb = rows.filter(r => r !== t && r.combo.filter(([k, v], j) => JSON.stringify(v) !== JSON.stringify(t.combo[j][1])).length === 1 &&
      r.combo.every(([k, v], j) => { const vals = varEntries[j][1].map(w => JSON.stringify(w)); return Math.abs(vals.indexOf(JSON.stringify(v)) - vals.indexOf(JSON.stringify(t.combo[j][1]))) <= 1; }));
    if (nb.length) {
      const nbs = mean(nb.map(r => r.sc));
      out(`Nachbarn im Raster (${nb.length}): Ø ${METRICS[metric]} ${f2(nbs)}, schwächster ${f2(Math.min(...nb.map(r => r.sc)))} (diese Variante ${f2(t.sc)})`);
      if (t.sc > 0 && nbs < t.sc * 0.6) warn.push('Einzelspitze: direkte Nachbarn im Raster sind deutlich schlechter – Verdacht auf Überanpassung.');
    }
    out('Warnungen: ' + (warn.length ? '\n  - ' + warn.join('\n  - ') : 'keine'));
    out('JSON für die App: ' + JSON.stringify(appJSON(t.cfg)));
  });
  out();
  out(`Hinweis: Es wurden ${combos.length} Varianten getestet. Die beste ist zum Teil Glück (Mehrfachtests) – entscheidend sind Plateau, Teilzeiträume und andere Symbole, nicht der Spitzenwert.`);
  return lines.join('\n');
}

// ---------- Aufruf ----------
function main() {
  const args = process.argv.slice(2);
  let sym = 'SPY', outFile = null, input = null;
  for (let i = 0; i < args.length; i++) {
    if (args[i] === '--sym') sym = args[++i];
    else if (args[i] === '--out') outFile = args[++i];
    else if (args[i] === '--quelle') { SRC.quelle = String(args[++i]).toLowerCase(); if (!QUELLEN[SRC.quelle]) fail(`--quelle unbekannt. Erlaubt: ${Object.keys(QUELLEN).join(', ')}.`); }
    else if (args[i] === '--holdout') SRC.holdout = true;
    else if (args[i] === '-h' || args[i] === '--help') { console.log(fs.readFileSync(__filename, 'utf8').split('\n').slice(1, 9).join('\n')); return; }
    else input = args[i];
  }
  if (!input) fail('Aufruf: node tools/bt.js auftrag.json  |  node tools/bt.js --sym SPY einstellungen.json');
  const raw = input === '-' ? fs.readFileSync(0, 'utf8') : input.trim().startsWith('{') ? input : fs.readFileSync(input, 'utf8');
  const o = parseJSONText(raw);
  let text;
  if (o.format === 'optbt-auftrag-1' || o.basis || o.varianten) text = auftrag(o);
  else {
    checkCfgKeys(o, 'den Einstellungen');
    const cfg = applyCfg(APP_BASIS, o);
    if (SRC.holdout && SRC.quelle !== 'av') fail('--holdout gilt nur mit --quelle av.');
    checkHoldout([cfg], []);
    setMaxDte([cfg.dte, ...cfg.legs.map(L => L.dte || 0)]);
    text = resultText(run(sym, cfg), cfg);
  }
  console.log(text);
  if (outFile) fs.writeFileSync(outFile, text + '\n');
}

if (require.main === module) main();
module.exports = { auftrag, applyCfg, resultText, run, APP_BASIS, SRC };
