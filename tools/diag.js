// Diagnose eines Bull-Put-Spreads (Short Put Delta 0,3 + Long Put Breite -1) mit echten Ketten.
// Nutzt nur Daten vor 2025-01-01 (CUT), damit spätere Splits/Daten nichts verfälschen.
// Aufruf:  node tools/diag.js [SYM …]      (Standard: KO XLF)
// Als Modul: const { load, cfg } = require('./diag.js')
const path = require('path'), fs = require('fs');
const E = require('../docs/engine.js');
const DIR = path.join(__dirname, '..', 'docs', 'data');
const CUT = '2025-01-01';

// Kurse, Zinsen und Ketten eines Symbols laden und bei CUT abschneiden
function load(sym, cut = CUT) {
  const d = E.parseCSV(fs.readFileSync(path.join(DIR, sym + '.csv'), 'utf8'));
  E.attachRates(d, fs.readFileSync(path.join(DIR, 'rates.csv'), 'utf8'));
  const n = d.dates.findIndex(t => E.fmtDate(t) >= cut);
  for (const k of ['dates', 'close', 'iv', 'div', 'earn', 'rate']) if (d[k] && n >= 0) d[k] = d[k].slice(0, n);
  d.chain = JSON.parse(fs.readFileSync(path.join(DIR, sym + '.chain.json'), 'utf8')).filter(s => s.d < cut);
  d.symbol = sym;
  return d;
}

const cfg = {
  ...E.DEFAULTS,
  legs: [{ kind: 'P', side: -1, qty: 1, mode: 'delta', value: 0.3, ref: 1 }, { kind: 'P', side: 1, qty: 1, mode: 'width', value: -1, ref: 1 }],
  dte: 30, pt: 50, sl: 0, closeDte: 7, maxPos: 1, capital: 2600, sizing: 'fixed', units: 1,
  pricing: 'chain', fill: 'bidask', ivMode: 'data', commission: 1.05, startDate: '2019-02-08', endDate: '2022-12-31'
};

const f = (v, n = 2) => v == null || !isFinite(v) ? '–' : v.toFixed(n);
const exitKind = t => t.real === 'quote' ? (t.reason === 'Verfall' ? 'Verfall' : 'exakt') : t.real === 'surface' ? 'IV-Fläche' : 'Modell';

function report(sym, c = cfg) {
  const d = load(sym);
  const bySnap = new Map(d.chain.map(s => [s.d, s]));
  // Strike-Abstände: Nachbarpaare je Verfall im Bereich ±15 % um den Kurs
  const gaps = {};
  for (const s of d.chain) if (s.d >= c.startDate && s.d <= c.endDate && s.S) for (const [, rows] of s.e) {
    const ks = rows.map(r => r[0]).filter(k => Math.abs(k / s.S - 1) < 0.15).sort((a, b) => a - b);
    for (let i = 1; i < ks.length; i++) { const g = +(ks[i] - ks[i - 1]).toFixed(2); gaps[g] = (gaps[g] || 0) + 1; }
  }
  const r = E.backtest(d, c), st = r.stats;
  console.log(`\n## ${sym}`);
  console.log(`Strike-Abstände (±15 % um den Kurs, Anzahl Nachbarpaare): ${Object.entries(gaps).sort((a, b) => b[1] - a[1]).slice(0, 8).map(([g, n]) => g + ': ' + n).join(', ')}`);
  console.log(`Ergebnis: ${st.trades} Trades, Endkapital ${f(st.final)}, max. DD ${f(st.maxDD * 100, 1)} %, Profitfaktor ${f(st.profitFactor)}`);
  console.log(`Übersprungen: ${E.skipReasons(st).filter(x => x[1]).map(x => x[0] + ' ' + x[1]).join(', ') || 'keine'}`);
  console.log('| # | Einstieg | Kurs | Short K | Long K | Breite | Short Bid/Ask | Long Bid/Ask | Prämie (Fill) | Prämie (Mitte) | Gebühren | Ausstieg | Grund | P&L | max. Verlust |');
  console.log('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|');
  r.trades.slice(0, 20).forEach((t, n) => {
    const [sh, lo] = t.legs;
    let snap = null; // Schnappschuss des Einstiegstags (oder bis 4 Tage danach)
    for (let k = 0; k < 5 && !snap; k++) snap = bySnap.get(E.fmtDate(E.parseDate(t.entry) + k * 86400000));
    const ex = snap && snap.e.find(([x]) => x === t.expiry);
    const row = K => ex && ex[1].find(rw => rw[0] === K);
    const rs = row(sh.K), rl = lo && row(lo.K);
    console.log(`| ${n + 1} | ${t.entry} | ${f(t.Sentry)} | ${sh.K} | ${lo ? lo.K : '–'} | ${lo ? f(sh.K - lo.K) : '–'} | ${rs ? f(rs[5]) + ' / ' + f(rs[6]) : '–'} | ${rl ? f(rl[5]) + ' / ' + f(rl[6]) : '–'} | ${f(t.fillPremium)} | ${f(t.premium)} | ${f(t.fees)} | ${exitKind(t)} | ${t.reason} | ${f(t.pnl)} | ${f(t.maxLoss)} |`);
  });
  const bad = r.trades.filter(t => t.pnl < -t.maxLoss - 0.01);
  console.log(`Trades mit Verlust größer als der max. Verlust: ${bad.length}`);
  return r;
}

if (require.main === module) for (const sym of process.argv.slice(2).length ? process.argv.slice(2) : ['KO', 'XLF']) report(sym);
module.exports = { load, cfg, report, exitKind, CUT };
