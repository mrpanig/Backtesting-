'use strict';
/*
 * Liest die mit tools/av_fetch.py geladenen Alpha-Vantage-Daten (Standard: ./av-data).
 * Daten ab HOLDOUT_AB liegen in av-data/holdout/ und werden NUR geliefert, wenn
 * ausdrücklich { holdout: true } übergeben wird. Ohne Schalter bricht jeder Zugriff
 * auf ein Datum ab HOLDOUT_AB mit einem Fehler ab (kein stilles Abschneiden).
 *
 *   const av = require('./av_load');
 *   av.tage('SPY')                         → Handelstage mit Optionsdaten (nur Training)
 *   av.tag('SPY', '2020-03-16')            → { S, r, q, cols, rows, … }
 *   av.tageskurse('SPY')                   → [{ date, close, split, div, earn, r, q, … }]
 *   av.tag('SPY', '2025-03-03', { holdout: true })   → nur mit Schalter
 *   av.engineData('SPY', { maxDte: 60 })   → Daten im Format der Engine (dates, close, iv, div, earn,
 *                                           rate, chain), splitbereinigt wie die DoltHub-Daten
 *
 * Kommandozeile:  node tools/av_load.js SPY 2020-03-16 [--holdout]
 */
const fs = require('fs');
const path = require('path');
const zlib = require('zlib');

const HOLDOUT_AB = '2025-01-01';
const ROOT = process.env.OPTBT_AV_DIR || path.join(__dirname, '..', 'av-data');

function sperre(datum, opt) {
  if (datum >= HOLDOUT_AB && !(opt && opt.holdout === true)) {
    throw new Error(`Holdout gesperrt: ${datum} liegt ab ${HOLDOUT_AB}. Nur mit ausdrücklichem Schalter { holdout: true } bzw. --holdout.`);
  }
}

function teile(opt) {
  return opt && opt.holdout === true ? ['train', 'holdout'] : ['train'];
}

function tage(sym, opt) {
  const out = [];
  for (const t of teile(opt)) {
    const dir = path.join(ROOT, t, sym, 'opt');
    if (!fs.existsSync(dir)) continue;
    for (const j of fs.readdirSync(dir).sort()) {
      for (const f of fs.readdirSync(path.join(dir, j)).sort()) {
        if (f.endsWith('.json.gz')) out.push(f.slice(0, 10));
      }
    }
  }
  return out;
}

function tag(sym, datum, opt) {
  sperre(datum, opt);
  const t = datum >= HOLDOUT_AB ? 'holdout' : 'train';
  const p = path.join(ROOT, t, sym, 'opt', datum.slice(0, 4), datum + '.json.gz');
  if (!fs.existsSync(p)) return null;
  return JSON.parse(zlib.gunzipSync(fs.readFileSync(p)).toString());
}

function tageskurse(sym, opt) {
  const rows = [];
  for (const t of teile(opt)) {
    const p = path.join(ROOT, t, sym, 'daily.csv');
    if (!fs.existsSync(p)) continue;
    const [kopf, ...zeilen] = fs.readFileSync(p, 'utf8').trim().split('\n');
    const cols = kopf.split(',');
    for (const z of zeilen) {
      const v = z.split(',');
      const o = {};
      cols.forEach((c, i) => { o[c] = c === 'date' || c === 'quelle' ? v[i] : (v[i] === '' ? null : Number(v[i])); });
      rows.push(o);
    }
  }
  return rows;
}

// ---------- Umsetzung in das Engine-Format ----------
const DAY = 86400000;
const ms = (d) => Date.UTC(+d.slice(0, 4), +d.slice(5, 7) - 1, +d.slice(8, 10));
const rnd = (v, n) => v == null || !isFinite(v) ? null : +v.toFixed(n);

function splitsOf(sym, opt) {
  const out = [];
  for (const t of teile(opt)) {
    const p = path.join(ROOT, t, sym, 'events.json');
    if (fs.existsSync(p)) out.push(...(JSON.parse(fs.readFileSync(p, 'utf8')).splits || []));
  }
  return out;
}

// IV der Tageskurve: eigene IV (aus Bid/Ask-Mitte) der zwei Strikes am nächsten am Kurs,
// Calls und Puts gemittelt, im Verfall am nächsten an 30 Tagen (mindestens 7 Tage).
function atmIV(snap, S, t) {
  let best = null;
  for (const [x, rows] of snap) {
    const dte = (ms(x) - t) / DAY;
    if (dte < 7) continue;
    if (!best || Math.abs(dte - 30) < Math.abs(best.dte - 30)) best = { dte, rows };
  }
  if (!best) return NaN;
  const near = best.rows.slice().sort((a, b) => Math.abs(a[0] - S) - Math.abs(b[0] - S)).slice(0, 2);
  const v = [];
  for (const r of near) { if (r[3] > 0) v.push(r[3]); if (r[7] > 0) v.push(r[7]); }
  return v.length ? v.reduce((a, b) => a + b, 0) / v.length : NaN;
}

/*
 * Daten eines Symbols im Format der Engine:
 *   { symbol, quelle: 'av', dates, close, iv, div, earn, rate, chain }
 * - Zeitraum: erster Tag mit Optionsdaten bis letzter Tag (ohne Holdout bis 2024-12-31).
 * - Splits werden wie bei DoltHub rückwirkend bereinigt (Kurse, Strikes, Bid/Ask, Dividenden),
 *   nur mit Splits im geladenen Zeitraum. Delta und IV bleiben unverändert.
 * - Verfallsdaten auf einem handelsfreien Tag (bis 2015 Samstag) werden auf den letzten Handelstag davor gelegt.
 * - IV und Delta der Kette sind die selbst berechneten Werte (Spalten iv/delta), nicht die von Alpha Vantage.
 * - opt.maxDte: nur Verfälle bis zu so vielen Tagen behalten (spart Speicher).
 */
function engineData(sym, opt) {
  opt = opt || {};
  const maxDte = opt.maxDte > 0 ? opt.maxDte : 90;
  const days = tage(sym, opt);
  if (!days.length) throw new Error(`Keine Alpha-Vantage-Daten für ${sym} in ${ROOT}. Erst mit "python3 tools/r2_sync.py runter" holen.`);
  const daily = tageskurse(sym, opt).filter(r => r.date >= days[0] && r.close > 0);
  const splits = splitsOf(sym, opt).filter(([d]) => d > days[0] && d <= daily[daily.length - 1].date).sort();
  // Faktor je Datum: Produkt aller späteren Splits (am Split-Tag gelten schon die neuen Kurse)
  const factor = (d) => { let f = 1; for (const [sd, sf] of splits) if (d < sd) f *= sf; return f; };
  const dates = [], close = [], iv = [], div = [], earn = [], rate = [], chain = [];
  const byDay = new Set(days);
  // Verfallsdatum → letzter Handelstag am oder vor dem Verfall. Bis 2015 tragen die Standard-Verfälle einen
  // Samstag als Datum (gehandelt und abgerechnet am Freitag); ohne Umrechnung würde die Engine erst am Montag abrechnen.
  const tradeDays = daily.map(r => r.date);
  const lastDay = tradeDays[tradeDays.length - 1];
  const expMap = new Map();
  const handelsVerfall = (x) => {
    let v = expMap.get(x);
    if (v === undefined) {
      v = x;
      if (x <= lastDay && !byDay.has(x) && tradeDays.indexOf(x) < 0) {
        let lo = 0, hi = tradeDays.length - 1;
        while (lo < hi) { const m = (lo + hi + 1) >> 1; if (tradeDays[m] <= x) lo = m; else hi = m - 1; }
        // nur Wochenende/Feiertag überbrücken (höchstens 3 Tage), keine Lücken in den Kursdaten
        if (tradeDays[lo] <= x && (ms(x) - ms(tradeDays[lo])) / DAY <= 3) v = tradeDays[lo];
      }
      expMap.set(x, v);
    }
    return v;
  };
  for (const r of daily) {
    const f = factor(r.date), t = ms(r.date);
    dates.push(t); close.push(r.close / f); div.push(r.div > 0 ? r.div / f : 0);
    earn.push(r.earn === 1); rate.push(r.r != null ? r.r : NaN);
    let v = NaN;
    if (byDay.has(r.date)) {
      const x = tag(sym, r.date, opt);
      if (x && x.rows.length) {
        const c = x.cols, I = (n) => c.indexOf(n);
        const [iT, iE, iK, iB, iA, iV, iD, iS] = ['typ', 'verfall', 'strike', 'bid', 'ask', 'iv', 'delta', 'std'].map(I);
        const exps = new Map();
        for (const row of x.rows) {
          if (row[iS] === 0) continue; // angepasste Kontrakte (anderer Basiswert je Kontrakt) weglassen
          const dte = (ms(row[iE]) - t) / DAY;
          if (dte < 0 || dte > maxDte) continue;
          if (!(row[iA] > 0)) continue;
          const K = rnd(row[iK] / f, 4);
          const ve = handelsVerfall(row[iE]);
          let m = exps.get(ve); if (!m) exps.set(ve, m = new Map());
          let q = m.get(K); if (!q) m.set(K, q = [K, null, null, null, null, null, null, null, null]);
          const o = row[iT] === 'C' ? 1 : 5;
          q[o] = rnd(row[iB] / f, 4); q[o + 1] = rnd(row[iA] / f, 4); q[o + 2] = row[iV]; q[o + 3] = row[iD];
        }
        const e = [...exps.entries()].sort((a, b) => a[0] < b[0] ? -1 : 1)
          .map(([x2, m]) => [x2, [...m.values()].sort((a, b) => a[0] - b[0])]);
        if (e.length) { chain.push({ d: r.date, e }); v = atmIV(e, r.close / f, t); }
      }
    }
    iv.push(v);
  }
  const out = { symbol: sym, quelle: 'av', dates, close, chain, rate, holdout: opt.holdout === true };
  if (iv.some(v => v > 0)) out.iv = iv;
  if (div.some(v => v > 0)) out.div = div;
  if (earn.some(Boolean)) out.earn = earn;
  return out;
}

module.exports = { HOLDOUT_AB, ROOT, tage, tag, tageskurse, engineData };

if (require.main === module) {
  const a = process.argv.slice(2);
  const opt = { holdout: a.includes('--holdout') };
  const [sym, datum] = a.filter(x => !x.startsWith('--'));
  try {
    if (!datum) {
      const t = tage(sym, opt);
      console.log(`${sym}: ${t.length} Tage, ${t[0] || '–'} … ${t[t.length - 1] || '–'}`);
    } else {
      const d = tag(sym, datum, opt);
      if (!d) console.log('kein Datensatz');
      else console.log(JSON.stringify({ ...d, rows: d.rows.length + ' Kontrakte', beispiel: d.rows[Math.floor(d.rows.length / 2)] }, null, 1));
    }
  } catch (e) {
    console.error('Fehler: ' + e.message);
    process.exit(1);
  }
}
