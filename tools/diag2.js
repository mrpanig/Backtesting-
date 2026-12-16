// Kurzdiagnose: erreichte Breiten, Ausstiegsarten und Ausreißer je Symbol (Konfiguration aus diag.js).
// Aufruf:  node tools/diag2.js [SYM …]      (Standard: KO XLF)
const E = require('../docs/engine.js');
const { load, cfg, exitKind } = require('./diag.js');

for (const sym of process.argv.slice(2).length ? process.argv.slice(2) : ['KO', 'XLF']) {
  const r = E.backtest(load(sym), cfg);
  const w = {}, ex = {}; let over = 0, ptNeg = 0;
  for (const t of r.trades) {
    const g = t.legs[1] ? +(t.legs[0].K - t.legs[1].K).toFixed(2) : 'ohne Long'; w[g] = (w[g] || 0) + 1;
    const k = exitKind(t); ex[k] = (ex[k] || 0) + 1;
    if (t.pnl < -t.maxLoss - 0.01) over++;
    if (t.reason === 'Gewinnziel' && t.pnl < 0) ptNeg++;
  }
  console.log(sym, 'Breiten:', JSON.stringify(w), '| Ausstiege:', JSON.stringify(ex), '| Verlust > max. Verlust:', over,
    '| Gewinnziel mit Verlust:', ptNeg, 'von', r.stats.reasons['Gewinnziel'] || 0);
}
