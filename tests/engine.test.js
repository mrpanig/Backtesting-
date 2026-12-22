// Ausführen mit: node --test tests/*.test.js
const test = require('node:test');
const assert = require('node:assert');
const E = require('../docs/engine.js');
// Demodaten mit festem Enddatum, damit die Tests nicht vom heutigen Datum abhängen
const demo = (o) => E.demoData({ end: '2026-12-16', ...o });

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
  const data = demo({ years: 5, seed: 7 });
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
  const data = demo({ years: 2, seed: 3 });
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
  const data = demo({ years: 4, seed: 11 });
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
  const data = demo({ years: 6, seed: 5 });
  const legs = [{ kind: 'P', side: -1, qty: 1, mode: 'delta', value: 0.3 }];
  const all = E.backtest(data, { legs });
  const hi = E.backtest(data, { legs, ivrMin: 50 });
  assert.ok(hi.stats.skippedIvr > 0 && hi.trades.length < all.trades.length);
});

test('Payoff-Vorschau: Bull-Put-Spread', () => {
  const data = demo({ years: 2, seed: 9 });
  const pv = E.preview(data, { legs: [{ kind: 'P', side: -1, qty: 1, mode: 'delta', value: 0.3 }, { kind: 'P', side: 1, qty: 1, mode: 'width', value: -10, ref: 1 }] });
  near(pv.maxProfit, pv.premium, 1e-6, 'max. Gewinn = Prämie');
  near(-pv.maxLoss, 1000 - pv.premium, 1e-6, 'max. Verlust = Breite - Prämie');
  near(pv.margin, -pv.maxLoss, 1e-6);
  assert.strictEqual(pv.breakevens.length, 1);
  near(pv.breakevens[0], pv.legs[0].K - pv.premium / 100, 0.01, 'Breakeven');
});

// Künstliche Optionskette: Mo/Mi/Fr, drei Verfälle, Strikes im 5er-Raster, Spread 0,10
function fakeChain(data, sigma) {
  const chain = [];
  data.dates.forEach((t, i) => {
    const wd = new Date(t).getUTCDay();
    if (![1, 3, 5].includes(wd)) return;
    const S = data.close[i], e = [];
    for (const days of [14, 30, 60]) {
      let ex = t + days * E.DAY_MS; ex += ((5 - new Date(ex).getUTCDay() + 7) % 7) * E.DAY_MS;
      const T = (ex - t) / E.DAY_MS / 365, rows = [];
      for (let K = Math.ceil(S * 0.7 / 5) * 5; K <= S * 1.3; K += 5) {
        const c = E.bs('C', S, K, T, 0.03, 0, sigma), p = E.bs('P', S, K, T, 0.03, 0, sigma);
        const q = (x) => [Math.max(0, +(x.price - 0.05).toFixed(2)), +(x.price + 0.05).toFixed(2), sigma, x.delta];
        rows.push([K, ...q(c), ...q(p)]);
      }
      e.push([E.fmtDate(ex), rows]);
    }
    chain.push({ d: E.fmtDate(t), e });
  });
  return chain;
}

test('Echte Kurse: Einstieg zum Bid, Verfall zum inneren Wert, Geld bleibt erhalten', () => {
  const data = demo({ years: 2, seed: 21 });
  data.chain = fakeChain(data, 0.2);
  const legs = [{ kind: 'P', side: -1, qty: 1, mode: 'delta', value: 0.3 }];
  const res = E.backtest(data, { legs, pricing: 'chain', fill: 'bidask', ivMode: 'fixed', ivFixed: 20, dte: 30, pt: 0, sl: 0, closeDte: 0, cashInterest: false, commission: 0.65 });
  assert.ok(res.trades.length > 10);
  assert.strictEqual(res.stats.quotedExits, res.trades.filter(t => t.reason !== 'Testende').length);
  for (const t of res.trades.filter(t => t.reason === 'Verfall')) {
    const wd = new Date(t.entry + 'T00:00:00Z').getUTCDay();
    assert.ok([1, 3, 5].includes(wd), 'Einstieg nur an Tagen mit Kette');
    assert.strictEqual(t.legs[0].K % 5, 0, 'Strike aus der Kette');
    const bid = Math.max(0, +(t.legs[0].entry - 0.05).toFixed(2));
    near(t.pnl, (bid - Math.max(t.legs[0].K - t.Sexit, 0)) * 100 - 0.65, 0.02, t.entry);
  }
  near(res.equity[res.equity.length - 1] - 10000 * 10, res.trades.reduce((a, t) => a + t.pnl, 0), 1e-6);
});

test('Echte Kurse zur Mitte ≈ Modell, Bid/Ask kostet den Spread', () => {
  const data = demo({ years: 3, seed: 4 });
  data.chain = fakeChain(data, 0.2);
  const base = { legs: [{ kind: 'P', side: -1, qty: 1, mode: 'delta', value: 0.3 }], ivMode: 'fixed', ivFixed: 20, dte: 30, pt: 50, sl: 200, commission: 0, slippage: 0, cashInterest: false };
  const mid = E.backtest(data, { ...base, pricing: 'chain', fill: 'mid' });
  const ba = E.backtest(data, { ...base, pricing: 'chain', fill: 'bidask' });
  const sum = (r) => r.trades.reduce((a, t) => a + t.pnl, 0);
  assert.ok(sum(ba) < sum(mid), 'Spread kostet Geld');
  // Ausstiege per Gewinnziel nur an Tagen mit Kette
  for (const t of ba.trades.filter(t => t.reason === 'Gewinnziel')) assert.ok([1, 3, 5].includes(new Date(t.exit + 'T00:00:00Z').getUTCDay()));
  // jeder Ausstieg (außer Testende) zu echtem Kurs oder aus der IV-Fläche des Tages
  assert.ok(ba.trades.filter(t => t.reason !== 'Testende').every(t => t.real));
  assert.ok(ba.stats.surfaceExits > 0);
  // Fläche mit konstanter IV 20 %: Bewertung zur Mitte ≈ Modell mit IV 20 %
  const model = E.backtest(data, { ...base, pricing: 'model' });
  assert.ok(Math.abs(sum(mid) - sum(model)) < 0.15 * Math.abs(sum(model)) + 500, `Mitte ${sum(mid)} vs Modell ${sum(model)}`);
});

test('IV aus Daten und CSV mit IV-Spalte', () => {
  const d = E.parseCSV('date,close,iv\n2024-01-02,100,\n2024-01-03,101,0.2\n2024-01-04,102,\n2024-01-05,101,25\n');
  assert.ok(Number.isNaN(d.iv[0]));
  near(d.iv[1], 0.2, 1e-12); near(d.iv[3], 0.25, 1e-12);
  const data = demo({ years: 2, seed: 2 });
  data.iv = data.close.map((_, i) => i % 3 ? NaN : 0.18);
  const pv = E.preview(data, { ivMode: 'data' });
  near(pv.sigma, 0.18, 1e-12);
  assert.throws(() => E.backtest(demo({ years: 1 }), { ivMode: 'data' }), /keine implizite Volatilität/);
});

test('Dividenden: Halten mit wieder angelegten Dividenden, Aktien-Bein erhält sie', () => {
  const data = demo({ years: 2, seed: 3 });
  data.div = data.close.map((_, i) => i % 63 === 30 ? 1 : 0);
  const cfg = { legs: [{ kind: 'S', side: 1, qty: 1 }], dte: 30, cashInterest: false, commission: 0, slippage: 0 };
  const a = E.backtest(data, { ...cfg, divs: false });
  const b = E.backtest(data, { ...cfg, divs: true });
  assert.ok(b.stats.bench.totalReturn > a.stats.bench.totalReturn, 'Halten mit Dividenden höher');
  assert.ok(b.stats.divIncome > 0);
  near(b.equity[b.equity.length - 1] - a.equity[a.equity.length - 1], b.stats.divIncome, 1e-6, 'Dividenden landen im Kapital');
  near(b.trades.reduce((x, t) => x + t.pnl, 0) - a.trades.reduce((x, t) => x + t.pnl, 0), b.stats.divIncome, 1e-6, 'und im Trade-Ergebnis');
});

test('Echte Zinsen: Tageszins statt festem r für das Bargeld', () => {
  const data = demo({ years: 2, seed: 4 });
  const csv = 'date,r\n' + E.fmtDate(data.dates[0]) + ',0\n';
  E.attachRates(data, csv);
  assert.strictEqual(data.rate.length, data.dates.length);
  const cfg = { legs: [{ kind: 'P', side: -1, qty: 1, mode: 'delta', value: 0.2 }], r: 5, commission: 0, slippage: 0 };
  const zero = E.backtest(data, { ...cfg, rData: true });
  const fixed = E.backtest(data, { ...cfg, rData: false });
  const noInt = E.backtest(data, { ...cfg, rData: false, cashInterest: false });
  assert.ok(fixed.stats.final > zero.stats.final, '5 % Zins bringt mehr als 0 %');
  assert.ok(zero.stats.ratesReal && !fixed.stats.ratesReal);
  // mit 0 % Zins kein Zinsertrag auf Bargeld (Optionspreise ändern sich durch r, daher nur Richtung prüfen)
  assert.ok(Math.abs(zero.stats.final - noInt.stats.final) < Math.abs(fixed.stats.final - noInt.stats.final));
});

test('Quartalszahlen: keine Position über einen Zahlentermin', () => {
  const data = demo({ years: 3, seed: 5 });
  data.earn = data.close.map((_, i) => i % 63 === 40);
  const cfg = { legs: [{ kind: 'P', side: -1, qty: 1, mode: 'delta', value: 0.3 }], dte: 30, pt: 0, sl: 0 };
  const free = E.backtest(data, cfg);
  const safe = E.backtest(data, { ...cfg, earnAvoid: true });
  assert.ok(safe.stats.skippedEarn > 0 && free.stats.skippedEarn === 0);
  const eDays = data.dates.filter((_, i) => data.earn[i]).map(E.fmtDate);
  for (const t of safe.trades) for (const d of eDays) assert.ok(!(d > t.entry && d <= t.exit), `Trade ${t.entry}–${t.exit} über Termin ${d}`);
  assert.ok(free.trades.some(t => eDays.some(d => d > t.entry && d <= t.exit)), 'ohne Filter gibt es Trades über Termine');
});

test('CSV mit Dividenden- und Quartalszahlen-Spalte', () => {
  const d = E.parseCSV('date,close,iv,hv,div,earn\n2024-01-02,100,0.2,,,\n2024-01-03,101,,,0.5,\n2024-01-04,102,,,,1\n');
  assert.deepStrictEqual(d.div, [0, 0.5, 0]);
  assert.deepStrictEqual(d.earn, [false, false, true]);
  const e = E.parseCSV('date,close\n2024-01-02,100\n2024-01-03,101\n2024-01-04,102\n');
  assert.ok(!e.div && !e.earn);
});

test('optBounds: Grenzen des Verfallswerts je Aktie', () => {
  const bps = E.optBounds([{ kind: 'P', side: -1, qty: 1, K: 50 }, { kind: 'P', side: 1, qty: 1, K: 45 }]);
  assert.deepStrictEqual([bps.lo, bps.hi], [-5, 0]);
  const lc = E.optBounds([{ kind: 'C', side: 1, qty: 1, K: 100 }]);
  assert.ok(lc.lo === 0 && lc.hi === Infinity);
  const sc = E.optBounds([{ kind: 'C', side: -1, qty: 1, K: 100 }]);
  assert.ok(sc.lo === -Infinity && sc.hi === 0);
});

// Kette mit sehr breitem Bid/Ask (±w) für Grenzfälle
function wideChain(data, w) {
  return fakeChain(data, 0.25).map(s => ({ ...s, e: s.e.map(([x, rows]) => [x, rows.map(r => {
    const m = (r[1] + r[2]) / 2, p = (r[5] + r[6]) / 2;
    return [r[0], Math.max(0, m - w), m + w, r[3], r[4], Math.max(0, p - w), p + w, r[7], r[8]];
  })]) }));
}
const bpsLegs = (width) => [{ kind: 'P', side: -1, qty: 1, mode: 'delta', value: 0.3 }, { kind: 'P', side: 1, qty: 1, mode: 'width', value: width, ref: 1 }];

test('Spread: Verlust nie größer als Breite + Gebühren, Kapital nie negativ, Drawdown ≤ 100 %', () => {
  const data = demo({ years: 4, seed: 8 });
  data.chain = wideChain(data, 0.6);
  const res = E.backtest(data, { legs: bpsLegs(-5), pricing: 'chain', fill: 'bidask', ivMode: 'fixed', ivFixed: 25, dte: 30, pt: 50, sl: 0, closeDte: 7,
    capital: 1500, sizing: 'fixed', units: 1, commission: 1.05, cashInterest: false });
  assert.ok(res.trades.length > 5);
  for (const t of res.trades) {
    const w = (t.legs[0].K - t.legs[1].K) * 100;
    assert.ok(t.pnl >= -w - t.fees - 1e-6, `${t.entry}: ${t.pnl} < -${w}`);
    assert.ok(t.pnl >= -t.maxLoss - 1e-6, `${t.entry}: über max. Verlust`);
    assert.ok(t.fillPremium > 0, 'nur Einstiege mit Gutschrift');
  }
  assert.ok(Math.min(...res.equity) > -1e-6, 'Kapital nie negativ');
  assert.ok(res.stats.maxDD <= 1);
});

test('Kein Kreditspread mit Lastschrift: ungültige Kurse werden übersprungen', () => {
  const data = demo({ years: 2, seed: 3 });
  data.chain = wideChain(data, 3);
  const res = E.backtest(data, { legs: bpsLegs(-5), pricing: 'chain', fill: 'bidask', ivMode: 'fixed', ivFixed: 25, dte: 30, pt: 0, sl: 0 });
  assert.ok(res.stats.skippedQuote > 0);
  assert.ok(res.trades.every(t => t.fillPremium > 0));
});

test('widthTol 0: nur exakt erreichte Breite; maxLossPerTrade begrenzt den Einstieg', () => {
  const data = demo({ years: 2, seed: 11 });
  data.chain = fakeChain(data, 0.25);
  const base = { pricing: 'chain', fill: 'bidask', ivMode: 'fixed', ivFixed: 25, dte: 30, pt: 0, sl: 0, commission: 1, sizing: 'fixed', units: 1 };
  const odd = E.backtest(data, { ...base, legs: bpsLegs(-7), widthTol: 0 });
  assert.strictEqual(odd.trades.length, 0, 'Breite 7 gibt es im 5er-Raster nicht');
  assert.ok(odd.stats.skippedWidth > 0);
  const any = E.backtest(data, { ...base, legs: bpsLegs(-7) });
  assert.ok(any.trades.length > 0 && any.stats.skippedWidth === 0, 'ohne Toleranz nächster Strike');
  const five = E.backtest(data, { ...base, legs: bpsLegs(-5), widthTol: 0 });
  assert.ok(five.trades.length > 0 && five.trades.every(t => t.legs[0].K - t.legs[1].K === 5));
  // max. Verlust = Breite × 100 − Gutschrift (Bid/Ask) + Gebühren für Ein- und Ausstieg
  for (const t of five.trades) near(t.maxLoss, 500 - t.fillPremium + 4, 1e-6, t.entry);
  const capped = E.backtest(data, { ...base, legs: bpsLegs(-5), widthTol: 0, maxLossPerTrade: 300 });
  assert.strictEqual(capped.trades.length, 0);
  assert.ok(capped.stats.skippedMaxLoss > 0);
  const lim = Math.max(...five.trades.map(t => t.maxLoss)) - 1;
  const some = E.backtest(data, { ...base, legs: bpsLegs(-5), widthTol: 0, maxLossPerTrade: lim });
  assert.ok(some.trades.every(t => t.maxLoss <= lim) && some.stats.skippedMaxLoss > 0);
});

test('Trendfilter trendSma: nur über (N > 0) bzw. unter (N < 0) dem gleitenden Durchschnitt einsteigen', () => {
  const data = demo({ years: 4, seed: 13 });
  const legs = [{ kind: 'P', side: -1, qty: 1, mode: 'delta', value: 0.3 }];
  const base = { legs, ivMode: 'fixed', ivFixed: 20, dte: 30, pt: 0, sl: 0, closeDte: 0, maxPos: 1 };
  const sma = (i, n) => i < n - 1 ? NaN : data.close.slice(i - n + 1, i + 1).reduce((a, b) => a + b, 0) / n;
  const idx = (d) => data.dates.findIndex(t => E.fmtDate(t) === d);
  const aus = E.backtest(data, base);
  const up = E.backtest(data, { ...base, trendSma: 50 });
  const down = E.backtest(data, { ...base, trendSma: -50 });
  assert.strictEqual(aus.stats.skippedTrend, 0);
  assert.ok(up.trades.length > 0 && down.trades.length > 0);
  assert.ok(up.stats.skippedTrend > 0 && down.stats.skippedTrend > 0);
  for (const t of up.trades) { const i = idx(t.entry); assert.ok(data.close[i] > sma(i, 50), t.entry); }
  for (const t of down.trades) { const i = idx(t.entry); assert.ok(data.close[i] < sma(i, 50), t.entry); }
  // in den ersten 49 Tagen gibt es keinen Durchschnitt: kein Einstieg
  assert.ok(up.trades.every(t => idx(t.entry) >= 49) && down.trades.every(t => idx(t.entry) >= 49));
  assert.ok(E.skipReasons(up.stats).some(([k, v]) => k === 'Trend' && v === up.stats.skippedTrend));
});

test('Calendar: eigene Laufzeit je Bein, Position endet mit dem kürzesten Bein', () => {
  const calLegs = [{ kind: 'C', side: -1, qty: 1, mode: 'delta', value: 0.5 }, { kind: 'C', side: 1, qty: 1, mode: 'width', value: 0, ref: 1, dte: 60 }];
  // Modell
  const data = demo({ years: 3, seed: 17 });
  const res = E.backtest(data, { legs: calLegs, ivMode: 'fixed', ivFixed: 20, dte: 30, pt: 0, sl: 0, closeDte: 0, expiryFriday: false, cashInterest: false, commission: 0 });
  assert.ok(res.trades.length > 5);
  for (const t of res.trades) {
    assert.strictEqual(t.legs[0].K, t.legs[1].K, 'gleicher Strike');
    assert.strictEqual(t.legs[0].expiry, undefined, 'kurzes Bein = Positionsverfall');
    assert.strictEqual(Math.round((E.parseDate(t.legs[1].expiry) - E.parseDate(t.expiry)) / E.DAY_MS), 30, 'langes Bein 30 Tage später');
    assert.ok((E.parseDate(t.exit) - E.parseDate(t.expiry)) / E.DAY_MS <= 3 || t.reason === 'Testende', 'endet mit dem kurzen Bein (Wochenende: nächster Handelstag)');
    if (t.reason === 'Verfall') {
      const S = t.Sexit, K = t.legs[0].K;
      near(t.legs[0].exit, Math.max(0, S - K), 1e-9, 'kurzes Bein zum inneren Wert');
      assert.ok(t.legs[1].exit > Math.max(0, S - K), 'langes Bein mit Zeitwert');
    }
  }
  // Long-Calendar: max. Verlust = gezahlte Prämie
  for (const t of res.trades) near(t.maxLoss, -t.fillPremium + 0, 1e-6, t.entry);
  // echte Ketten (14/30/60 Tage): Beine aus verschiedenen Verfällen, Abrechnung des langen Beins zum Marktpreis
  data.chain = fakeChain(data, 0.2);
  const ch = E.backtest(data, { legs: calLegs, pricing: 'chain', fill: 'mid', slippage: 0, ivMode: 'fixed', ivFixed: 20, dte: 30, pt: 0, sl: 0, closeDte: 1, cashInterest: false, commission: 0 });
  assert.ok(ch.trades.length > 5);
  for (const t of ch.trades) {
    assert.ok(t.legs[1].expiry > t.expiry);
    assert.strictEqual(t.legs[0].K, t.legs[1].K);
  }
  // ohne Bein-Laufzeit: alles wie bisher (ein Verfall)
  const same = E.backtest(data, { legs: calLegs.map(({ dte, ...L }) => L), ivMode: 'fixed', ivFixed: 20, dte: 30, pt: 0, sl: 0, closeDte: 0 });
  assert.ok(same.trades.every(t => t.legs.every(L => L.expiry === undefined)));
});

test('Aktien-Bein mit sizing pct: Einheiten aus dem Kapitalbedarf inklusive Aktie', () => {
  const data = demo({ years: 2, seed: 19 });
  const cfg = { ...E.PRESETS.cc.exit, legs: E.PRESETS.cc.legs, ivMode: 'fixed', ivFixed: 20, dte: 30, capital: 200000, sizing: 'pct', sizePct: 50, marginCheck: true };
  const res = E.backtest(data, cfg);
  assert.ok(res.trades.length > 3);
  for (const t of res.trades) {
    const perUnit = t.margin / t.units;
    assert.ok(t.units >= 1);
    assert.ok(perUnit > t.Sentry * 100 * 0.8, 'Aktie zählt zum Kapitalbedarf');
    assert.ok(t.margin <= 0.5 * 200000 * 3, 'Größe folgt sizePct');
  }
  assert.ok(Math.max(...res.trades.map(t => t.units)) > 1);
  // zu wenig Kapital für 100 Aktien: übersprungen statt 0 Einheiten
  const klein = E.backtest(data, { ...cfg, capital: 5000 });
  assert.strictEqual(klein.trades.length, 0);
  assert.ok(klein.stats.skippedMargin > 0);
});

// Tägliche Kette mit festen Verfällen (ein Bein-Raster im Abstand 5), Handelstage ohne die Feiertage in frei
function festeVerfaelle(verfaelle, frei = []) {
  const src = demo({ years: 2, seed: 8 });
  const keep = src.dates.map((t, i) => i).filter(i => !frei.includes(E.fmtDate(src.dates[i])));
  const data = { symbol: 'T', dates: keep.map(i => src.dates[i]), close: keep.map(i => src.close[i]) };
  data.chain = data.dates.map((t, i) => {
    const S = data.close[i], e = [];
    for (const x of verfaelle) {
      const T = (E.parseDate(x) - t) / E.DAY_MS / 365;
      if (T <= 0 || T > 0.25) continue;
      const rows = [];
      for (let K = Math.ceil(S * 0.7 / 5) * 5; K <= S * 1.3; K += 5) {
        const q = (o) => [Math.max(0, +(o.price - 0.05).toFixed(2)), +(o.price + 0.05).toFixed(2), 0.2, o.delta];
        rows.push([K, ...q(E.bs('C', S, K, T, 0.03, 0, 0.2)), ...q(E.bs('P', S, K, T, 0.03, 0, 0.2))]);
      }
      e.push([x, rows]);
    }
    return { d: E.fmtDate(t), e };
  }).filter(s => s.e.length);
  return data;
}
const kurzPut = { legs: [{ kind: 'P', side: -1, qty: 1, mode: 'delta', value: 0.3 }], pricing: 'chain', fill: 'bidask', ivMode: 'fixed', ivFixed: 20, dte: 30, expiryFriday: false, pt: 0, sl: 0, cashInterest: false, startDate: '2026-04-01', endDate: '2026-07-31' };
const ersterTrade = (data, x) => E.backtest(data, { ...kurzPut, ...x }).trades[0];

test('closeDte > 0: Montagsverfall wird am Freitag geschlossen', () => {
  const data = festeVerfaelle(['2026-05-04']); // Montag
  const t = ersterTrade(data, { closeDte: 1 });
  assert.deepStrictEqual([t.expiry, t.exit, t.reason, t.real], ['2026-05-04', '2026-05-01', 'DTE-Ausstieg', 'quote']);
  // Freitagsverfall: weiter am Donnerstag
  assert.strictEqual(ersterTrade(festeVerfaelle(['2026-05-08']), { closeDte: 1 }).exit, '2026-05-07');
  // ohne Kette am Freitag: trotzdem nicht in den Verfall laufen
  const ohne = festeVerfaelle(['2026-05-04']);
  ohne.chain = ohne.chain.filter(s => s.d !== '2026-05-01');
  const o = ersterTrade(ohne, { closeDte: 1 });
  assert.deepStrictEqual([o.exit, o.reason, o.real], ['2026-05-01', 'DTE-Ausstieg', false]);
});

test('closeDte > 0: Verfall nach oder an einem Feiertag', () => {
  // Montag 25.05.2026 frei, Verfall Dienstag → Freitag 22.05.
  assert.strictEqual(ersterTrade(festeVerfaelle(['2026-05-26'], ['2026-05-25']), { closeDte: 1 }).exit, '2026-05-22');
  // Verfall fällt selbst auf den freien Freitag → Donnerstag
  assert.strictEqual(ersterTrade(festeVerfaelle(['2026-05-22'], ['2026-05-22']), { closeDte: 1 }).exit, '2026-05-21');
  // Donnerstag frei, Verfall Freitag → Mittwoch
  assert.strictEqual(ersterTrade(festeVerfaelle(['2026-05-22'], ['2026-05-21']), { closeDte: 1 }).exit, '2026-05-20');
});

test('closeDte 0 hält bis zum Verfall, closeDte 21 schließt wie bisher nach Kalendertagen', () => {
  const data = festeVerfaelle(['2026-05-04']);
  const v = ersterTrade(data, { closeDte: 0 });
  assert.deepStrictEqual([v.exit, v.reason], ['2026-05-04', 'Verfall']);
  assert.strictEqual(E.runNotes(E.backtest(data, { ...kurzPut, closeDte: 0 }).stats, { closeDte: 0 }).filter(n => /Verfall/.test(n)).length, 0);
  const z = ersterTrade(data, { closeDte: 21 });
  assert.deepStrictEqual([z.exit, z.reason], ['2026-04-13', 'DTE-Ausstieg']); // genau 21 Tage vorher
});

test('closeDte bei Calendars: das kürzeste Bein zählt', () => {
  const data = festeVerfaelle(['2026-05-04', '2026-06-01']);
  const t = ersterTrade(data, { closeDte: 1, legs: [{ kind: 'C', side: -1, qty: 1, mode: 'delta', value: 0.5 }, { kind: 'C', side: 1, qty: 1, mode: 'width', value: 0, ref: 1, dte: 60 }] });
  assert.strictEqual(t.legs[1].expiry, '2026-06-01');
  assert.deepStrictEqual([t.expiry, t.exit, t.reason], ['2026-05-04', '2026-05-01', 'DTE-Ausstieg']);
});

test('Einstieg am letzten Handelstag vor dem Verfall wird als Verfall trotz closeDte gemeldet', () => {
  const data = festeVerfaelle(['2026-05-04']);
  const r = E.backtest(data, { ...kurzPut, closeDte: 1, startDate: '2026-05-01' });
  assert.deepStrictEqual([r.trades[0].entry, r.trades[0].reason], ['2026-05-01', 'Verfall']);
  assert.strictEqual(r.stats.expiredLate, 1);
  assert.match(E.runNotes(r.stats, r.cfg).join(), /Verfall trotz closeDte 1: 1 Trades – Einstieg erst am letzten Handelstag vor dem Verfall 1$/);
});

test('capitalOut: Datum, ab dem das Kapital nicht mehr reicht', () => {
  const data = festeVerfaelle(['2026-05-04', '2026-06-01', '2026-06-29', '2026-07-27', '2026-08-24']);
  const arm = E.backtest(data, { ...kurzPut, closeDte: 1, capital: 100 });
  assert.strictEqual(arm.trades.length, 0);
  assert.deepStrictEqual(arm.stats.capitalOut, { date: '2026-04-01', equity: 100 });
  assert.match(E.runNotes(arm.stats, arm.cfg)[0], /^Kapital reicht ab 2026-04-01 nicht mehr/);
  // nur durch offene Positionen gebundenes Kapital zählt nicht als aufgebraucht
  const K = E.backtest(data, { ...kurzPut, closeDte: 1, capital: 1e6 }).trades[0].margin;
  const voll = E.backtest(data, { ...kurzPut, closeDte: 1, capital: K * 1.5, maxPos: 3 });
  assert.ok(voll.trades.length > 0 && voll.stats.skippedMargin > 0);
  assert.strictEqual(voll.stats.capitalOut, null);
});
