#!/usr/bin/env node
// H7 · unabhängige Gegenprobe der Zählung (B7). Nutzt keinen Code aus vix_data.py / h7_*.py.
// Verfallstage kommen hier aus den VX-Kontraktdateien (letzter Tag), nicht aus der Kalenderregel.
// Aufruf: node tools/h7_gegenprobe.js H7_E1_Einstiege.csv   (vergleicht je Verfall und Variante)
'use strict';
const fs = require('fs'), path = require('path'), zlib = require('zlib');
const AV = process.env.OPTBT_AV_DIR || path.join(__dirname, '..', 'av-data');
const csv = p => { const [k, ...r] = fs.readFileSync(p, 'utf8').trim().split(/\r?\n/).map(l => l.split(',')); return r.map(z => Object.fromEntries(k.map((n, i) => [n, z[i]]))); };
const T = s => Date.parse(s) / 864e5;
const tage = csv(path.join(AV, 'train/SPY/daily.csv')).filter(z => z.date >= '2008-01-02' && z.date < '2025');
const zins = new Map(tage.map(z => [z.date, +z.r / 100]));
const vix = new Map(csv(path.join(AV, 'vix/cboe/VIX_History.csv')).filter(z => z.DATE < '2025').map(z => [z.DATE, +z.CLOSE]));
const soq = new Map(csv(path.join(AV, 'vix/cboe/soq.csv')).map(z => [z.verfall, +z.soq]));
const verfaelle = fs.readdirSync(path.join(AV, 'vix/cboe/vx')).map(f => csv(path.join(AV, 'vix/cboe/vx', f)).pop().tag).sort();
const datei = d => path.join(AV, 'vix/opt', d.slice(0, 4), d + '.json.gz');
const ende = tage.map(z => z.date).filter(d => fs.existsSync(datei(d))).pop();
const ok = (b, a) => b !== null && a !== null && a > 0 && b >= 0 && b <= a;

const erg = {}, tab = {};
for (const [v, breite, n] of [['V1', 1, 21], ['V2', 2, 21], ['V3', 1, 42], ['V4', 2, 42]]) for (const x of verfaelle) {
  const ziel = T(x) - n;
  if (ziel < T(tage[0].date)) continue;
  let e = null;
  for (const { date } of tage) if (e === null || Math.abs(T(date) - ziel) < Math.abs(T(e) - ziel)) e = date;   // aufsteigend: bei Gleichstand bleibt der frühere
  if (e > ende) continue;
  const z = e < '2014-04-01' ? 'Z1' : e < '2019-01-01' ? 'Z2' : 'Z3';
  const t = (tab[v + ' ' + z] ||= { a: 0, b: 0, c: 0, d: 0, e: 0, f: 0 });
  t.a++;
  const setze = s => { erg[v + ' ' + x] = { status: s, einstieg: e }; };
  const c = new Map(), p = new Map();
  if (fs.existsSync(datei(e))) for (const r of JSON.parse(zlib.gunzipSync(fs.readFileSync(datei(e)))).rows)
    if (r[1] === x) (r[0] === 'C' ? c : p).set(r[2], [r[3], r[4]]);
  let best = null;
  for (const K of [...c.keys()].sort((a, b) => a - b)) {
    if (!p.has(K) || !ok(...c.get(K)) || !ok(...p.get(K))) continue;
    const diff = (c.get(K)[0] + c.get(K)[1] - p.get(K)[0] - p.get(K)[1]) / 2;
    if (!best || Math.abs(diff) < Math.abs(best.diff) - 1e-9) best = { K, diff };
  }
  if (!best || !soq.get(x) || !vix.has(e)) { setze('nicht rechenbar'); continue; }
  const F = best.K + Math.exp(zins.get(e) * (T(x) - T(e)) / 365) * best.diff;
  const oben = [...p.keys()].sort((a, b) => Math.abs(a - F) - Math.abs(b - F) || a - b)[0], unten = oben - breite;
  if (!ok(...p.get(oben)) || (p.has(unten) && !ok(...p.get(unten)))) { setze('nicht rechenbar'); continue; }
  t.b++;
  const ht = tage.filter(q => q.date > e && q.date <= x).length;
  if (!((F - vix.get(e)) / ht >= 0.10)) { setze('Filter nicht erfüllt'); continue; }
  t.c++;
  if (!p.has(unten)) { t.d++; setze('Strike fehlt'); continue; }
  if (Math.round((p.get(oben)[1] - p.get(unten)[0]) * 1e4) >= breite * 1e4) { t.e++; setze('Preis >= Breite'); continue; }
  t.f++; setze('handelbar');
}
console.log('Gegenprobe (unabhängig, Node). Letzter Kettentag ' + ende);
for (const [k, t] of Object.entries(tab)) console.log(k, Object.entries(t).map(([a, b]) => a + '=' + b).join(' '));
if (process.argv[2]) {
  let gleich = 0, ab = 0;
  const haupt = csv(process.argv[2]).filter(z => z.zeitraum);
  for (const z of haupt) {
    const g = erg[z.variante + ' ' + z.verfall];
    if (g && g.status === z.status && g.einstieg === z.einstieg) gleich++;
    else { ab++; console.log('ABWEICHUNG', z.variante, z.verfall, z.einstieg, z.status, '| Gegenprobe:', g ? g.einstieg + ' ' + g.status : 'fehlt'); }
  }
  console.log(`Einzelvergleich: ${gleich} gleich, ${ab} abweichend; Zeilen Hauptskript ${haupt.length}, Gegenprobe ${Object.keys(erg).length}`);
}
