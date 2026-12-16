// Regressionstest Bull-Put-Spread nach den Korrekturen (Breite exakt, max. Verlust je Trade).
// Feste Konfiguration, keine Varianten; nur Daten vor 2025-01-01.
// Aufruf:  node tools/regression.js [SYM …]      (Standard: KO XLF)
const E = require('../docs/engine.js');
const { load, cfg, CUT } = require('./diag.js');

const base = { ...cfg, widthTol: 0, maxLossPerTrade: 110 };
const runs = {
  '(a) pt 50 / closeDte 7': { pt: 50, sl: 0, closeDte: 7 },
  '(b) bis Verfall (pt 0 / sl 0 / closeDte 0)': { pt: 0, sl: 0, closeDte: 0 }
};
const f = (v, n = 2) => v == null || !isFinite(v) ? (v === Infinity ? '∞' : '–') : v.toLocaleString('de-DE', { minimumFractionDigits: n, maximumFractionDigits: n });

console.log(`Regression Bull-Put-Spread · ${base.startDate} bis ${base.endDate} · Daten bis ${CUT} (exklusiv)`);
console.log(`Short Put Delta 0,3 + Long Put Breite −1 (Toleranz 0) · DTE ${base.dte} · Kapital ${base.capital} · 1 Kontrakt · Kette, Bid/Ask · Gebühr ${base.commission} · max. Verlust je Trade ${base.maxLossPerTrade} $`);
for (const sym of process.argv.slice(2).length ? process.argv.slice(2) : ['KO', 'XLF']) {
  const d = load(sym);
  for (const [name, x] of Object.entries(runs)) {
    const r = E.backtest(d, { ...base, ...x }), s = r.stats, k = E.exitKinds(s);
    const worst = r.trades.length ? Math.min(...r.trades.map(t => t.pnl)) : NaN;
    const maxML = r.trades.length ? Math.max(...r.trades.map(t => t.maxLoss)) : NaN;
    console.log(`\n${sym} ${name}`);
    console.log(`  Trades ${s.trades} · Endkapital ${f(s.final)} · max. DD ${f(s.maxDD * 100, 1)} % · Profitfaktor ${f(s.profitFactor)} · Trefferquote ${f(s.winRate * 100, 0)} %`);
    console.log(`  Ø Prämie (Bid/Ask) ${f(s.avgFillPremium)} $ · Ø Gebühren ${f(s.avgFees)} $ · größter Verlust ${f(worst)} $ · höchster max. Verlust beim Einstieg ${f(maxML)} $`);
    console.log(`  Übersprungen (Tage): ${E.skipReasons(s).map(([g, n]) => g + ' ' + (n || 0)).join(' · ')}`);
    console.log(`  Ausstiege: exakt ${k.exakt} · IV-Fläche ${k['IV-Fläche']} · Verfall ${k.Verfall} · Modell ${k.Modell} · Gründe ${Object.entries(s.reasons).map(([g, n]) => g + ' ' + n).join(', ')}`);
  }
}
