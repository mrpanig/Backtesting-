// Tests des Kommandozeilen-Testers tools/bt.js (nutzt die echten Daten in docs/data)
const test = require('node:test');
const assert = require('node:assert');
const fs = require('fs');
const path = require('path');
const E = require('../docs/engine.js');
const BT = require('../tools/bt.js');

const haveData = fs.existsSync(path.join(__dirname, '..', 'docs', 'data', 'SPY.csv'));

test('Vorlagen kommen aus der Engine', () => {
  assert.ok(E.PRESETS.csp && E.PRESETS.ic.legs.length === 4);
  assert.strictEqual(E.describeLegs(E.PRESETS.ic.legs), '−P +P −C +C');
  // Vorlage setzt Beine und Ausstieg, ausdrückliche Werte gehen vor
  const c = BT.applyCfg(BT.APP_BASIS, { preset: 'lc', sl: '30,5' });
  assert.strictEqual(c.legs[0].kind, 'C');
  assert.strictEqual(c.pt, 100);
  assert.strictEqual(c.sl, 30.5);
});

test('Einzellauf entspricht direktem Engine-Aufruf', { skip: !haveData }, () => {
  const cfg = BT.applyCfg(BT.APP_BASIS, { preset: 'csp', dte: 30 });
  const a = BT.run('SPY', cfg);
  const d = E.parseCSV(fs.readFileSync(path.join(__dirname, '..', 'docs', 'data', 'SPY.csv'), 'utf8'));
  d.chain = JSON.parse(fs.readFileSync(path.join(__dirname, '..', 'docs', 'data', 'SPY.chain.json'), 'utf8'));
  E.attachRates(d, fs.readFileSync(path.join(__dirname, '..', 'docs', 'data', 'rates.csv'), 'utf8'));
  const b = E.backtest(d, cfg);
  assert.strictEqual(a.trades, b.stats.trades);
  assert.strictEqual(a.cagr, b.stats.cagr);
  assert.match(BT.resultText(a, cfg), /^OPTBT-ERGEBNIS/);
});

test('Testauftrag rechnet das Raster und prüft die Besten', { skip: !haveData }, () => {
  const txt = BT.auftrag({
    format: 'optbt-auftrag-1', basis: { preset: 'csp', endDate: '2021-12-31' }, symbole: ['SPY'],
    varianten: { 'bein1.value': [0.2, 0.3], dte: [30, 45] }, top: 2, mindestTrades: 5,
    zeitraeume: [{ von: '', bis: '2020-06-30' }]
  });
  assert.match(txt, /^OPTBT-REPORT/);
  assert.match(txt, /4 Varianten × 1 Symbol/);
  assert.strictEqual((txt.match(/^### /gm) || []).length, 2);
  const j = JSON.parse(txt.match(/JSON für die App: (\{.*\})/)[1]);
  assert.strictEqual(j.format, 'optbt-1');
  assert.ok('dte' in j && 'capital' in j && j.legs.length === 1);
});

test('AAPL-Daten sind split-bereinigt', { skip: !haveData }, () => {
  const d = E.parseCSV(fs.readFileSync(path.join(__dirname, '..', 'docs', 'data', 'AAPL.csv'), 'utf8'));
  for (let i = 1; i < d.close.length; i++) assert.ok(d.close[i] / d.close[i - 1] > 0.7, 'Kurssprung am ' + E.fmtDate(d.dates[i]));
});

test('Unbekannte Felder führen zum Abbruch', () => {
  const { spawnSync } = require('child_process');
  const bt = path.join(__dirname, '..', 'tools', 'bt.js');
  const runBT = o => spawnSync(process.execPath, [bt, JSON.stringify(o)], { encoding: 'utf8' });
  const A = x => ({ format: 'optbt-auftrag-1', basis: { preset: 'csp' }, symbole: ['SPY'], ...x });
  const faelle = [
    [A({ basis: { preset: 'csp', maxLossPerTrad: 110 } }), /Unbekannte Felder in "basis": maxLossPerTrad/],
    [A({ zeitraum: [] }), /Unbekannte Felder im Testauftrag: zeitraum/],
    [A({ varianten: { dtee: [30] } }), /Variante "dtee": unbekanntes Einstellungsfeld/],
    [A({ varianten: { 'bein1.vaule': [0.2] } }), /Variante "bein1.vaule": unbekanntes Bein-Feld/],
    [A({ basis: { legs: [{ kind: 'P', side: -1, mode: 'delta', value: 0.2, delta: 0.3 }] } }), /Bein 1: delta/],
    [A({ zeitraeume: [{ von: '', bis: '', ende: '' }] }), /"zeitraeume" Eintrag 1: ende/],
    [A({ sortierung: 'sharp' }), /"sortierung" unbekannt/],
    [{ format: 'optbt-1', dtee: 30 }, /Unbekannte Felder in den Einstellungen: dtee/]
  ];
  for (const [o, re] of faelle) {
    const r = runBT(o);
    assert.strictEqual(r.status, 1, JSON.stringify(o));
    assert.match(r.stderr, /^Fehler: /);
    assert.match(r.stderr, re);
    assert.strictEqual(r.stdout, '');
  }
  // Neue Felder aus der Engine sind bekannt
  assert.ok('widthTol' in BT.APP_BASIS && 'maxLossPerTrade' in BT.APP_BASIS);
});

test('Bericht: Stressfenster ohne Trades und aufgebrauchtes Kapital', { skip: !haveData }, () => {
  const lauf = (capital) => BT.auftrag({
    format: 'optbt-auftrag-1', symbole: ['SPY'], varianten: { dte: [30] }, mindestTrades: 0, top: 1,
    basis: { preset: 'csp', capital, closeDte: 1, startDate: '2019-06-03', endDate: '2020-12-31' }, zeitraeume: [{ von: '2020-01-02', bis: '2020-12-31' }]
  });
  const arm = lauf(1000);
  assert.match(arm, /Corona keine Trades \(Halten \d+\.\d %\)/);
  assert.doesNotMatch(arm, /Corona 0\.0 %/);
  assert.match(arm, /- 1 SPY: Kapital reicht ab 2019-06-\d\d nicht mehr für einen Einstieg \(Stand 1000\.\d\d\)/);
  assert.match(arm, /DD keine Trades .* 0 Trades, Kapital reicht ab 2020-01-\d\d nicht mehr/);
  const reich = lauf(1000000);
  assert.match(reich, /Corona \d+\.\d % \(Halten/);
  assert.doesNotMatch(reich, /Kapital reicht ab/);
});
