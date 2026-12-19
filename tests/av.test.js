// Tests von tools/av_load.js (Alpha-Vantage-Daten) und der Quelle "av" in tools/bt.js.
// Nutzt einen kleinen künstlichen Datenordner, damit die Tests ohne die echten Daten (nicht in Git) laufen.
const test = require('node:test');
const assert = require('node:assert');
const fs = require('fs');
const os = require('os');
const path = require('path');
const zlib = require('zlib');
const { execFileSync } = require('child_process');

const ROOT = fs.mkdtempSync(path.join(os.tmpdir(), 'optbt-av-'));
process.env.OPTBT_AV_DIR = ROOT;
const AV = require('../tools/av_load.js');

const COLS = ['typ', 'verfall', 'strike', 'bid', 'ask', 'last', 'volume', 'oi', 'iv', 'delta', 'av_iv', 'av_delta', 'std'];
function schreibe(teil, d, S, rows) {
  const dir = path.join(ROOT, teil, 'TST', 'opt', d.slice(0, 4));
  fs.mkdirSync(dir, { recursive: true });
  const j = { format: 'optbt-av-1', symbol: 'TST', d, S, r: 2, q: 0, roh: rows.length, cols: COLS, rows };
  fs.writeFileSync(path.join(dir, d + '.json.gz'), zlib.gzipSync(JSON.stringify(j)));
}
// Split 2:1 am 2024-06-03: davor Kurs 200, danach 100
const tage = [['2024-05-30', 200], ['2024-05-31', 200], ['2024-06-03', 100], ['2024-06-04', 100], ['2025-01-02', 110]];
for (const [d, S] of tage) {
  const teil = d >= '2025-01-01' ? 'holdout' : 'train';
  const exp = d < '2024-06-03' ? '2024-06-28' : d < '2025-01-01' ? '2024-07-19' : '2025-01-31';
  schreibe(teil, d, S, [
    ['C', exp, S, S * 0.02, S * 0.021, null, 1, 1, 0.2, 0.5, 0.9, 0.9, 1],
    ['P', exp, S, S * 0.019, S * 0.02, null, 1, 1, 0.22, -0.5, 0.9, -0.9, 1],
    ['P', exp, S * 0.9, S * 0.004, S * 0.005, null, 1, 1, 0.25, -0.15, 0.9, -0.9, 1],
    ['P', exp, S * 0.8, 0.5, 0.6, null, 1, 1, 0.3, -0.05, 0.9, -0.9, 0], // angepasster Kontrakt → weglassen
    ['C', '2024-01-01', S, 1, 1.1, null, 1, 1, 0.2, 0.5, 0.2, 0.5, 1], // verfallen → weglassen
    ...(d === '2024-05-30' ? [['P', '2024-06-01', S * 0.95, 0.1, 0.2, null, 1, 1, 0.5, -0.1, 0.5, -0.1, 1]] : []) // Samstag → Freitag
  ]);
}
const kopf = 'date,open,high,low,close,volume,split,div,earn,r,q';
const zeile = (d, c, split = '', div = '', earn = '') => `${d},${c},${c},${c},${c},1000,${split},${div},${earn},2.0,0.01`;
fs.writeFileSync(path.join(ROOT, 'train', 'TST', 'daily.csv'), [kopf, zeile('2024-05-29', 199),
  zeile('2024-05-30', 200, '', 1.0), zeile('2024-05-31', 200, '', '', 1), zeile('2024-06-03', 100, 2), zeile('2024-06-04', 100)].join('\n') + '\n');
fs.writeFileSync(path.join(ROOT, 'train', 'TST', 'events.json'), JSON.stringify({ splits: [['2024-06-03', 2.0]], dividends: [], earnings: [] }));
fs.writeFileSync(path.join(ROOT, 'holdout', 'TST', 'daily.csv'), [kopf, zeile('2025-01-02', 110)].join('\n') + '\n');
fs.writeFileSync(path.join(ROOT, 'holdout', 'TST', 'events.json'), JSON.stringify({ splits: [], dividends: [], earnings: [] }));

test('Holdout ist ohne Schalter gesperrt', () => {
  assert.throws(() => AV.tag('TST', '2025-01-02'), /Holdout gesperrt/);
  assert.ok(AV.tag('TST', '2025-01-02', { holdout: true }));
  assert.deepStrictEqual(AV.tage('TST'), ['2024-05-30', '2024-05-31', '2024-06-03', '2024-06-04']);
  assert.strictEqual(AV.tage('TST', { holdout: true }).length, 5);
});

test('engineData: Engine-Format, Splits rückwirkend bereinigt, nur Standardkontrakte', () => {
  const d = AV.engineData('TST');
  // beginnt am ersten Tag mit Optionsdaten, endet vor dem Holdout
  assert.strictEqual(d.dates.length, 4);
  assert.strictEqual(new Date(d.dates[0]).toISOString().slice(0, 10), '2024-05-30');
  assert.deepStrictEqual(d.close, [100, 100, 100, 100]);
  assert.strictEqual(d.div[0], 0.5); // Dividende 1,00 vor dem 2:1-Split → 0,50
  assert.ok(d.earn[1] && !d.earn[0]);
  assert.deepStrictEqual(d.rate, [2, 2, 2, 2]);
  assert.strictEqual(d.chain.length, 4);
  // verfallener Verfall fehlt; Samstags-Verfall 2024-06-01 liegt auf dem Handelstag 2024-05-31
  assert.deepStrictEqual(d.chain[0].e.map(x => x[0]), ['2024-05-31', '2024-06-28']);
  const [exp, rows] = d.chain[0].e[1];
  assert.strictEqual(exp, '2024-06-28');
  assert.deepStrictEqual(rows.map(r => r[0]), [90, 100]); // Strike 160 (angepasst) fehlt, Strikes halbiert
  const atm = rows[1];
  assert.deepStrictEqual(atm.slice(1, 5), [2, 2.1, 0.2, 0.5]); // Call: Bid/Ask halbiert, eigene IV/Delta
  assert.deepStrictEqual(atm.slice(5, 9), [1.9, 2, 0.22, -0.5]);
  assert.strictEqual(rows[0][1], null); // kein Call bei 90
  assert.ok(Math.abs(d.iv[0] - (0.2 + 0.22 + 0.25) / 3) < 1e-9); // ATM-IV: zwei Strikes am Kurs, eigene Werte
  // mit Holdout: ein Tag mehr, Split bleibt bereinigt
  const h = AV.engineData('TST', { holdout: true });
  assert.strictEqual(h.dates.length, 5);
  assert.strictEqual(h.close[4], 110);
  // maxDte begrenzt die Verfälle
  assert.deepStrictEqual(AV.engineData('TST', { maxDte: 10 }).chain.map(s => s.e.map(x => x[0]).join()), ['2024-05-31']);
});

const BT = path.join(__dirname, '..', 'tools', 'bt.js');
function bt(args) {
  try {
    return { out: execFileSync('node', [BT, ...args], { env: { ...process.env, OPTBT_AV_DIR: ROOT }, encoding: 'utf8', stdio: 'pipe' }), code: 0 };
  } catch (e) { return { out: String(e.stderr) + String(e.stdout), code: e.status }; }
}

test('bt.js: Quelle av rechnet und nennt die Quelle, Holdout nur mit --holdout', () => {
  const a = bt(['--quelle', 'av', '--sym', 'TST', '{"format":"optbt-1","preset":"bps","dte":30}']);
  assert.strictEqual(a.code, 0, a.out);
  assert.match(a.out, /^OPTBT-ERGEBNIS/);
  assert.match(a.out, /2024-05-30 bis 2024-06-04/);
  assert.match(a.out, /Alpha Vantage.*Holdout ab 2025-01-01 gesperrt/);
  const b = bt(['--quelle', 'av', '--sym', 'TST', '{"format":"optbt-1","endDate":"2025-06-30"}']);
  assert.notStrictEqual(b.code, 0);
  assert.match(b.out, /gesperrten Holdout/);
  const c = bt(['--quelle', 'av', '--holdout', '--sym', 'TST', '{"format":"optbt-1","preset":"bps","dte":30}']);
  assert.strictEqual(c.code, 0, c.out);
  assert.match(c.out, /bis 2025-01-02/);
  assert.match(c.out, /INKLUSIVE HOLDOUT/);
  const d = bt(['--holdout', '--sym', 'SPY', '{"format":"optbt-1"}']);
  assert.notStrictEqual(d.code, 0);
  assert.match(d.out, /--holdout gilt nur/);
});

test('bt.js: Testauftrag mit "quelle", Zeitraum im Holdout wird abgelehnt', () => {
  const ok = bt([JSON.stringify({ format: 'optbt-auftrag-1', quelle: 'av', symbole: ['TST'], basis: { preset: 'bps' }, varianten: { dte: [20, 30] }, mindestTrades: 0, zeitraeume: [{ von: '', bis: '2024-05-31' }] })]);
  assert.strictEqual(ok.code, 0, ok.out);
  assert.match(ok.out, /Daten: TST \(Alpha Vantage/);
  const bad = bt([JSON.stringify({ format: 'optbt-auftrag-1', quelle: 'av', symbole: ['TST'], basis: { preset: 'bps' }, zeitraeume: [{ von: '2025-01-01', bis: '' }] })]);
  assert.notStrictEqual(bad.code, 0);
  assert.match(bad.out, /gesperrten Holdout/);
  const q = bt([JSON.stringify({ format: 'optbt-auftrag-1', quelle: 'xyz', symbole: ['TST'], basis: {} })]);
  assert.match(q.out, /"quelle" unbekannt/);
});

test.after(() => fs.rmSync(ROOT, { recursive: true, force: true }));
