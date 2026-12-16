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

module.exports = { HOLDOUT_AB, ROOT, tage, tag, tageskurse };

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
