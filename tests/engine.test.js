// Ausführen mit: node --test tests/
const test = require('node:test');
const assert = require('node:assert');
const E = require('../docs/engine.js');

const near = (a, b, tol, msg) => assert.ok(Math.abs(a - b) <= tol, `${msg || ''} ${a} != ${b}`);

test('Black-Scholes Referenzwerte', () => {
  near(E.bs('C', 100, 100, 1, 0.05, 0, 0.2).price, 10.4506, 1e-4, 'Call');
  near(E.bs('P', 100, 100, 1, 0.05, 0, 0.2).price, 5.5735, 1e-4, 'Put');
  near(E.bs('C', 100, 100, 1, 0.05, 0, 0.2).delta, 0.6368, 1e-4, 'Delta');
});

test('Put-Call-Parität', () => {
  const S = 123, K = 117, T = 0.3, r = 0.04, q = 0.01, s = 0.27;
  const c = E.bs('C', S, K, T, r, q, s).price, p = E.bs('P', S, K, T, r, q, s).price;
  near(c - p, S * Math.exp(-q * T) - K * Math.exp(-r * T), 1e-9);
});

test('Strike aus Delta trifft das Delta', () => {
  for (const type of ['C', 'P']) for (const d of [0.1, 0.16, 0.3, 0.5, 0.7]) {
    const K = E.strikeForDelta(type, 400, 45 / 365, 0.03, 0.01, 0.22, d);
    near(Math.abs(E.bs(type, 400, K, 45 / 365, 0.03, 0.01, 0.22).delta), d, 1e-6, `${type} ${d}`);
  }
});

test('normInv ist Umkehrung von normCdf', () => {
  for (const p of [1e-6, 0.01, 0.2, 0.5, 0.9, 0.999]) near(E.normCdf(E.normInv(p)), p, 1e-12);
});

test('CSV: Yahoo- und deutsches Format', () => {
  const y = E.parseCSV('Date,Open,High,Low,Close,Adj Close,Volume\n2024-01-03,1,1,1,10,9.5,100\n2024-01-02,1,1,1,11,10.5,100\n2024-01-04,1,1,1,12,11.5,100\n');
  assert.deepStrictEqual(y.close, [10.5, 9.5, 11.5]);
  const d = E.parseCSV('Datum;Eröffnung;Schluss\n02.01.2024;1;1.234,50\n03.01.2024;1;1.240,00\n04.01.2024;1;1.250,25\n');
  assert.deepStrictEqual(d.close, [1234.5, 1240, 1250.25]);
});

test('Backtest läuft für alle Vorlagen ohne Fehler und Geld bleibt erhalten', () => {
  const data = E.demoData({ years: 5, seed: 7 });
  const strategies = {
    shortPut: [{ kind: 'P', side: -1, qty: 1, mode: 'delta', value: 0.3 }],
    ironCondor: [
      { kind: 'P', side: -1, qty: 1, mode: 'delta', value: 0.16 },
      { kind: 'P', side: 1, qty: 1, mode: 'width', value: -10, ref: 1 },
      { kind: 'C', side: -1, qty: 1, mode: 'delta', value: 0.16 },
      { kind: 'C', side: 1, qty: 1, mode: 'width', value: 10, ref: 3 }],
    coveredCall: [{ kind: 'S', side: 1, qty: 1 }, { kind: 'C', side: -1, qty: 1, mode: 'delta', value: 0.3 }],
    longCall: [{ kind: 'C', side: 1, qty: 1, mode: 'pct', value: 0 }]
  };
  for (const [name, legs] of Object.entries(strategies)) {
    const res = E.backtest(data, { legs, capital: 100000, pt: 50, sl: 200, cashInterest: false });
    assert.ok(res.trades.length > 10, name);
    // Summe der Trade-Ergebnisse = Endkapital - Startkapital (keine offene Position am Ende)
    const sum = res.trades.reduce((a, t) => a + t.pnl, 0);
    near(res.equity[res.equity.length - 1] - 100000, sum, 1e-6, name);
    assert.ok(res.equity.every(Number.isFinite), name);
  }
});

test('Ohne Kosten: gekaufter ATM-Straddle bis Verfall = innerer Wert', () => {
  const data = E.demoData({ years: 2, seed: 3 });
  const res = E.backtest(data, {
    legs: [{ kind: 'C', side: 1, qty: 1, mode: 'pct', value: 0 }, { kind: 'P', side: 1, qty: 1, mode: 'width', value: 0, ref: 1 }],
    pt: 0, sl: 0, commission: 0, slippage: 0
  });
  for (const t of res.trades.filter(t => t.reason === 'Verfall')) {
    const K = t.legs[0].K, intrinsic = Math.abs(t.Sexit - K) * 100;
    const paid = (t.legs[0].entry + t.legs[1].entry) * 100;
    near(t.pnl, intrinsic - paid, 1e-6);
  }
});

test('Kapitalbedarf: Cash-Secured Put, Spread, Covered Call, Long Call', () => {
  const put = [{ kind: 'P', side: -1, qty: 1, K: 95, entry: 2 }];
  near(E.marginPerUnit(put, 100), (95 - 2) * 100, 1e-9, 'CSP');
  const spread = [{ kind: 'P', side: -1, qty: 1, K: 95, entry: 2 }, { kind: 'P', side: 1, qty: 1, K: 90, entry: 1 }];
  near(E.marginPerUnit(spread, 100), (5 - 1) * 100, 1e-9, 'Spread');
  const cc = [{ kind: 'S', side: 1, qty: 1, entry: 100 }, { kind: 'C', side: -1, qty: 1, K: 105, entry: 1.5 }];
  near(E.marginPerUnit(cc, 100), (100 - 1.5) * 100, 1e-9, 'Covered Call');
  near(E.marginPerUnit([{ kind: 'C', side: 1, qty: 1, K: 100, entry: 4 }], 100), 400, 1e-9, 'Long Call');
  assert.ok(E.marginPerUnit([{ kind: 'C', side: -1, qty: 1, K: 105, entry: 1 }], 100) >= 1000, 'Naked Call mind. 10 %');
});

test('Mehrere Positionen, Positionsgröße und Kapitalprüfung', () => {
  const data = E.demoData({ years: 4, seed: 11 });
  const legs = [{ kind: 'P', side: -1, qty: 1, mode: 'delta', value: 0.3 }];
  const one = E.backtest(data, { legs, maxPos: 1, cashInterest: false });
  const many = E.backtest(data, { legs, maxPos: 4, entryWeekday: 1, pt: 0, sl: 0, capital: 1e6, cashInterest: false });
  assert.ok(many.stats.avgOpen > 2, 'im Schnitt mehrere offen: ' + many.stats.avgOpen);
  assert.ok(many.trades.length > one.trades.length * 0.8);
  near(many.equity[many.equity.length - 1] - 1e6, many.trades.reduce((a, t) => a + t.pnl, 0), 1e-6, 'Geld bleibt erhalten');
  // Kapital reicht nur für eine Position
  const tight = E.backtest(data, { legs, maxPos: 5, capital: 50000 });
  assert.ok(tight.stats.skippedMargin > 0 && tight.stats.maxMarginPct <= 1 + 1e-9);
  // Prozentuale Größe: Kapitalbedarf je Trade ≈ 50 % des Kapitals
  const pct = E.backtest(data, { legs, sizing: 'pct', sizePct: 50, capital: 1e6 });
  assert.ok(pct.trades.every(t => t.margin <= 0.5 * 2e6 && t.units >= 1));
  assert.ok(pct.trades[0].margin > 0.3 * 1e6, 'erste Position nutzt ~50 %');
});

test('IV-Rang-Filter reduziert Einstiege', () => {
  const data = E.demoData({ years: 6, seed: 5 });
  const legs = [{ kind: 'P', side: -1, qty: 1, mode: 'delta', value: 0.3 }];
  const all = E.backtest(data, { legs });
  const hi = E.backtest(data, { legs, ivrMin: 50 });
  assert.ok(hi.stats.skippedIvr > 0 && hi.trades.length < all.trades.length);
});

test('Payoff-Vorschau: Bull-Put-Spread', () => {
  const data = E.demoData({ years: 2, seed: 9 });
  const pv = E.preview(data, { legs: [{ kind: 'P', side: -1, qty: 1, mode: 'delta', value: 0.3 }, { kind: 'P', side: 1, qty: 1, mode: 'width', value: -10, ref: 1 }] });
  near(pv.maxProfit, pv.premium, 1e-6, 'max. Gewinn = Prämie');
  near(-pv.maxLoss, 1000 - pv.premium, 1e-6, 'max. Verlust = Breite - Prämie');
  near(pv.margin, -pv.maxLoss, 1e-6);
  assert.strictEqual(pv.breakevens.length, 1);
  near(pv.breakevens[0], pv.legs[0].K - pv.premium / 100, 0.01, 'Breakeven');
});
