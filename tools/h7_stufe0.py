#!/usr/bin/env python3
"""
H7 · VIX-Put-Spread · Stufe 0: Datenprüfung und Zählung möglicher Einstiege.
Berechnet KEINE Gewinne, Verluste, Profitfaktoren oder Abrechnungen.

  python3 tools/h7_stufe0.py ZIELORDNER

Eingaben: av-data/vix/ (tools/vix_data.py laden), av-data/train/SPY/daily.csv (Handelstage, Zins) und, falls vorhanden,
  av-data/vix/cboe/                  VIX-Tageswerte, soq.csv, vx/ (tools/vix_data.py cboe)
Fehlen die Cboe-Dateien, bleiben alle davon abhängigen Angaben ausdrücklich „offen“ (nichts wird geschätzt).
"""
import collections, csv, datetime as dt, os, random, sys

import vix_data as V

ZEITRAEUME = [('Z1', '2008-01-01', '2014-03-31'), ('Z2', '2014-04-01', '2018-12-31'), ('Z3', '2019-01-01', '2024-12-31')]
LAUFZEITEN, BREITEN = (21, 42), (1, 2)
VARIANTEN = {'V1': (1, 21), 'V2': (2, 21), 'V3': (1, 42), 'V4': (2, 42)}
SCHWELLE = 0.10
STICHPROBE = {'Z1': 4, 'Z2': 3, 'Z3': 3}
CRASH = ('2008-10', '2018-02', '2020-03')


def zeitraum(d):
    return next((z for z, a, b in ZEITRAEUME if a <= d <= b), None)


# ---------------------------------------------------------------- Cboe-Dateien (optional)
def lies_vix(pfad):
    """{Tag: (Eröffnung, Schluss)}; Zeilen ab 2025 werden beim Einlesen verworfen."""
    if not os.path.exists(pfad):
        return {}
    out = {}
    with open(pfad, encoding='utf-8-sig') as f:
        for z in csv.DictReader(f):
            z = {(k or '').strip().upper(): v for k, v in z.items()}
            d = V.iso(z['DATE'])
            if d and V.VON <= d <= V.BIS:
                out[d] = (V.zahl(z.get('OPEN')), V.zahl(z.get('CLOSE')))
    return out


def lies_soq(pfad):
    if not os.path.exists(pfad):
        return {}
    with open(pfad) as f:
        return {z['verfall']: (float(z['soq']), z['quelle']) for z in csv.DictReader(f)
                if z['verfall'] < V.SPERRE and z['soq']}


# ---------------------------------------------------------------- Einstiegstag
def einstiegstage(verfall, n, tage):
    """
    Handelstage am nächsten an Verfall − n Kalendertage: [gezählter Tag, evtl. zweiter Tag bei Gleichstand].
    [] = der Zieltag liegt vor dem Beginn der Daten (dort ist kein Handelstag bekannt).
    """
    ziel = V.tag(verfall) - dt.timedelta(n)
    if ziel < V.tag(tage[0]):
        return []
    ab = sorted((abs((V.tag(t) - ziel).days), t) for t in tage if abs((V.tag(t) - ziel).days) <= 7)
    return [t for a, t in ab if a == ab[0][0]] if ab else []


# ---------------------------------------------------------------- Rechenbarkeit
def pruefe(verfall, tag, breite, ketten, zins):
    """
    Prüft einen Einstieg ohne SOQ. grund '' = rechenbar. art: 'daten' (Kette, Terminkurs, Kurse) oder 'strike'.
    """
    o = {'grund': '', 'art': '', 'F': None, 'K_kauf': None, 'K_verkauf': None, 'preis': None, 'mehrdeutig': ''}
    def aus(grund, art='daten'):
        o['grund'], o['art'] = grund, art
        return o
    k = ketten(tag)
    if k is None:
        return aus('keine Kette am Einstiegstag')
    if verfall not in k:
        return aus('Verfall fehlt in der Kette')
    if zins.get(tag) is None:
        return aus('kein Zins am Einstiegstag')
    s = k[verfall]
    f = V.terminkurs(s, zins[tag] / 100, (V.tag(verfall) - V.tag(tag)).days)
    if f is None:
        return aus('Terminkurs nicht berechenbar (kein Strike mit gültigem Call und Put)')
    o['F'] = f['F']
    o['mehrdeutig'] = '/'.join(f'{x:g}' for x in f['mehrdeutig'])
    puts = [x for x, q in s.items() if 'P' in q]
    if not puts:
        return aus('kein Put-Strike vorhanden', 'strike')
    K = min(puts, key=lambda x: (round(abs(x - f['F']), 9), x))      # Gleichstand: tieferer Strike
    o['K_kauf'], o['K_verkauf'] = K, K - breite
    fehler = V.kurs_fehler(s[K].get('P'))
    if fehler:
        return aus(f'gekaufter Put {K:g}: {fehler}')
    unten = s.get(K - breite, {}).get('P')
    if unten is None:
        return aus(f'Put {K - breite:g} (genau {breite} tiefer) nicht vorhanden', 'strike')
    fehler = V.kurs_fehler(unten)
    if fehler:
        return aus(f'verkaufter Put {K - breite:g}: {fehler}')
    o['preis'] = round(s[K]['P'][1] - unten[0], 4)                   # Brief gekauft − Geld verkauft
    return o


def handelstage_bis(tag, verfall, tage):
    """Handelstage ohne Einstiegstag, mit Verfallstag."""
    return sum(1 for t in tage if tag < t <= verfall)


# ---------------------------------------------------------------- Auswertung
def main(ziel):
    os.makedirs(ziel, exist_ok=True)
    cboe = V.cboe_dir()
    vix, soq = lies_vix(os.path.join(cboe, 'VIX_History.csv')), lies_soq(os.path.join(cboe, 'soq.csv'))
    zins, st = V.tagesreihe(), V.status()
    tage = sorted(zins)
    puffer = {}
    def ketten(d):
        if d not in puffer:
            puffer[d] = V.kette(d)
        return puffer[d]
    da = [d for d in tage if os.path.exists(V.pfad(d))]
    ende = da[-1]
    mv = V.monatsverfaelle()
    monats = {d for d, _ in mv}
    L = []
    out = L.append

    # --- B2: berechnete Monatsverfälle gegen die gelisteten Verfälle
    gelistet = collections.defaultdict(lambda: [None, None, 0])      # Verfall → erster/letzter Tag, Anzahl Tage
    monat = collections.defaultdict(lambda: collections.Counter())
    spanne = collections.defaultdict(list)
    for d in da:
        k, m = ketten(d), monat[d[:7]]
        m['tage'] += 1
        for x, s in k.items():
            g = gelistet[x]
            g[0], g[1], g[2] = g[0] or d, d, g[2] + 1
            if x == d:
                m['am_verfallstag'] += sum(len(q) for q in s.values())
                continue                                             # Verfallstag: Option schon abgerechnet
            for q in s.values():
                for bid, ask in q.values():
                    m['kurse'] += 1
                    if bid is None or ask is None:
                        m['leer'] += 1
                    elif bid == 0 and ask == 0:
                        m['null'] += 1
                    elif bid > ask:
                        m['gekreuzt'] += 1
                    elif bid == 0:
                        m['geld0'] += 1
            if x in monats and zins[d] is not None:
                f = V.terminkurs(s, zins[d] / 100, (V.tag(x) - V.tag(d)).days)
                if f:
                    for t in 'CP':
                        b, a = s[f['K']][t]
                        spanne[d[:7]].append((a - b, (a - b) / ((a + b) / 2) * 100))
    fehlend = [d for d, _ in mv if d not in gelistet]
    out('== B2 MONATSVERFÄLLE ==')
    out(f'Berechnet: {len(mv)} Monatsverfälle ({mv[0][0]} bis {mv[-1][0]}). In den Ketten nie gelistet: {len(fehlend)}'
        + (f' ({", ".join(fehlend)})' if fehlend else ''))
    out('Durch Feiertage verschoben: ' + '; '.join(f'{d} ({h})' for d, h in mv if h))
    nah = []
    for x, g in sorted(gelistet.items()):
        if x in monats:
            continue
        for d in monats:
            if 0 < abs((V.tag(x) - V.tag(d)).days) <= 1:
                nah.append(f'{x} (statt {d}; gelistet {g[0]} bis {g[1]}, {g[2]} Tage)')
    out(f'Zusätzlich gelistete Verfälle direkt neben einem Monatsverfall (±1 Tag): {len(nah)}')
    for x in nah:
        out('  ' + x)
    woche = [x for x in gelistet if x not in monats and not any(x + ' (' in n for n in nah)]
    out(f'Übrige Verfälle, als Wochenverfall ausgeschlossen: {len(woche)}'
        + (f', {min(woche)} bis {max(woche)}' if woche else ''))
    vxda = {d: V.vx_kurse(d) for d, _ in mv}
    if any(vxda.values()):
        ab = [f'{d}: letzter Tag {max(k) if k else "keine Datei"}' for d, k in vxda.items() if not k or max(k) != d]
        out(f'Letzter Handelstag der VX-Kontraktdatei = berechneter Verfall: {len(mv) - len(ab)} von {len(mv)}')
        for x in ab:
            out('  Abweichung ' + x)
    out('')

    # --- B3
    out('== B3 SOQ ==')
    if soq and vix:
        with open(os.path.join(cboe, 'soq.csv')) as f:
            roh = list(csv.DictReader(f))
        out('Abdeckung: ' + ', '.join(f'{z} {sum(zeitraum(d) == z and d in soq for d, _ in mv)}/{sum(zeitraum(d) == z for d, _ in mv)}'
                                      for z, _, _ in ZEITRAEUME) + '; Quellen: '
            + ', '.join(f'{q} {n}' for q, n in collections.Counter(q for _, q in soq.values()).items()))
        beide = [(z['verfall'], float(z['archiv']), float(z['kontraktdatei'])) for z in roh if z['archiv'] and z['kontraktdatei']]
        un = [f'{d}: Archiv {a:g}, Kontraktdatei {k:g}' for d, a, k in beide if abs(a - k) > 0.005]
        out(f'Archiv und Kontraktdatei beide vorhanden: {len(beide)}, ungleich: {len(un)}' + (' (' + '; '.join(un) + ')' if un else ''))
        nur = [z['verfall'] for z in roh if z['archiv'] and not z['kontraktdatei']]
        out(f'Nur im Archiv: {len(nur)}' + (f' ({", ".join(nur)})' if nur else ''))
        tab = [(d, soq[d][0], (vix.get(d) or (None,))[0], soq[d][1]) for d, _ in mv if d in soq]
        with open(os.path.join(ziel, 'H7_SOQ.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['verfall', 'soq', 'vix_eroeffnung', 'differenz', 'quelle'])
            w.writerows([d, s, '' if o is None else o, '' if o is None else round(s - o, 2), q] for d, s, o, q in tab)
        for z, _, _ in ZEITRAEUME:
            df = [(s - o, d) for d, s, o, _ in tab if o is not None and zeitraum(d) == z]
            if df:
                g = max(df, key=lambda x: abs(x[0]))
                out(f'  {z}: SOQ minus VIX-Eröffnung: Mittel {sum(x for x, _ in df) / len(df):+.2f}, mittlerer Betrag '
                    f'{sum(abs(x) for x, _ in df) / len(df):.2f}, größte {g[0]:+.2f} am {g[1]}')
        gl = sum(1 for d, q in vix.items() if q[0] == q[1])
        out(f'VIX-Tageswerte: {sum(d in vix for d in tage)}/{len(tage)} Handelstage, Eröffnung fehlt an '
            f'{sum(q[0] is None for q in vix.values())}, Eröffnung gleich Schluss an {gl} Tagen')
        for d, soll in (('2008-10-22', 63.04), ('2008-11-19', 67.22), ('2015-08-19', 14.78), ('2017-12-20', 8.75)):
            out(f'  Kontrolle {d}: {soq.get(d, ("fehlt",))[0]} (Soll {soll})')
    else:
        out('OFFEN: Cboe-Dateien fehlen')
    out('')

    # --- B6/B7
    zeilen = []
    for n in LAUFZEITEN:
        for x, hinweis in mv:
            et = einstiegstage(x, n, tage)
            r = {'verfall': x, 'laufzeit': n, 'verfall_hinweis': hinweis, 'zeitraum_einstieg': '', 'zeitraum_verfall': zeitraum(x),
                 'einstieg': '', 'einstieg_gleichstand': '', 'abstand_tage': ''}
            if not et:
                r.update({f'grund_b{b}': 'Zieltag liegt vor Datenbeginn 2008-01-02' for b in BREITEN})
                r.update({f'art_b{b}': 'vor Datenbeginn' for b in BREITEN})
                zeilen.append(r)
                continue
            e = et[0]
            r.update(einstieg=e, zeitraum_einstieg=zeitraum(e), abstand_tage=(V.tag(x) - V.tag(e)).days,
                     einstieg_gleichstand=et[1] if len(et) > 1 else '')
            r['handelstage'] = handelstage_bis(e, x, tage)
            r['nach_kettenende'] = 'ja' if e > ende else ''
            r['vix_schluss'] = vix.get(e, (None, None))[1]
            r['soq'] = soq[x][0] if x in soq else ('' if soq else 'offen')
            for b in BREITEN:
                p = pruefe(x, e, b, ketten, zins)
                if not p['grund'] and soq and x not in soq:
                    p['grund'], p['art'] = 'SOQ fehlt', 'daten'
                r['terminkurs'] = '' if p['F'] is None else round(p['F'], 4)
                r['terminkurs_mehrdeutig'] = p['mehrdeutig']
                r['put_kauf'] = p['K_kauf']
                r.update({f'grund_b{b}': p['grund'], f'art_b{b}': p['art'], f'preis_b{b}': p['preis']})
                if len(et) > 1:
                    q = pruefe(x, et[1], b, ketten, zins)
                    r[f'gleichstand_grund_b{b}'] = q['grund'] or 'rechenbar'
                    if q['F'] is not None and et[1] in vix:
                        r['gleichstand_filter'] = round((q['F'] - vix[et[1]][1]) / handelstage_bis(et[1], x, tage), 5)
            if r['vix_schluss'] is not None and r['terminkurs'] != '':
                diff = p['F'] - r['vix_schluss']
                r['filter'] = round(diff / r['handelstage'], 5)
                r['filter_ohne_verfallstag'] = round(diff / (r['handelstage'] - 1), 5)
                r['_f'] = (diff / r['handelstage'], diff / (r['handelstage'] - 1))
            zeilen.append(r)
    felder = []
    for r in zeilen:
        felder += [k for k in r if k not in felder and not k.startswith('_')]
    with open(os.path.join(ziel, 'H7_Rechenbarkeit.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, felder, extrasaction='ignore', restval='')
        w.writeheader()
        w.writerows(zeilen)

    soqtext = '' if soq else ' (SOQ noch NICHT geprüft, Cboe-Datei fehlt)'
    out(f'== B6 RECHENBARKEIT{soqtext} ==')
    out('Quote „nicht rechenbar“. A = nur Datenmängel, B = zusätzlich fehlender Strike genau 1 bzw. 2 Punkte tiefer. Grenze 15 %.')
    for schl, name in (('zeitraum_einstieg', 'nach Einstiegstag'), ('zeitraum_verfall', 'nach Verfallstag')):
        for nurende in (False, True):
            out(f'Zuordnung {name}, ' + (f'nur Einstiege bis zum letzten Kettentag {ende}' if nurende else 'alle Monatsverfälle bis 2024-12-31'))
            for z, _, _ in ZEITRAEUME:
                for n in LAUFZEITEN:
                    for b in BREITEN:
                        r = [q for q in zeilen if q['laufzeit'] == n and q[schl] == z and not (nurende and q['einstieg'] > ende)]
                        A = sum(q[f'art_b{b}'] in ('daten', 'vor Datenbeginn') for q in r)
                        B = sum(q[f'art_b{b}'] != '' for q in r)
                        if r:
                            u = lambda v: f'{v}/{len(r)} = {v / len(r) * 100:.1f} % {"OK" if v / len(r) <= 0.15 else "ÜBER 15 %"}'
                            out(f'  {z} {n} Tage Breite {b}: A {u(A)} | B {u(B)}')
    out('Gründe (Breite 1 / Breite 2):')
    for n in LAUFZEITEN:
        for b in BREITEN:
            c = collections.Counter((q['zeitraum_verfall'], ''.join('#' if ch.isdigit() else ch for ch in q[f'grund_b{b}'])
                                     .replace('#.#', '#').replace('##', '#')) for q in zeilen if q['laufzeit'] == n and q[f'grund_b{b}'])
            for (z, g), v in sorted(c.items()):
                out(f'  {z} {n} Tage Breite {b}: {v}× {g}')
    gl = [r for r in zeilen if r['einstieg_gleichstand']]
    out(f'Gleichstand beim Einstiegstag: {len(gl)}')
    for r in gl:
        out(f"  {r['verfall']} ({r['laufzeit']} Tage): {r['einstieg']} (gezählt) und {r['einstieg_gleichstand']}; "
            f"dort Breite 1: {r['gleichstand_grund_b1']}, Breite 2: {r['gleichstand_grund_b2']}; "
            f"Filterwert {r.get('filter', 'offen')} bzw. {r.get('gleichstand_filter', 'offen')}")
    out('')

    out('== B7 MÖGLICHE EINSTIEGE ==')
    if not vix:
        out('OFFEN: Der Filter braucht den VIX-Schluss von Cboe (VIX_History.csv fehlt). Nichts geschätzt.')
    else:
        for schl, name in (('zeitraum_einstieg', 'nach Einstiegstag'), ('zeitraum_verfall', 'nach Verfallstag')):
            for i, zn in enumerate(('mit Verfallstag', 'ohne Verfallstag')):
                out(f'Zuordnung {name}, Handelstage {zn}')
                out('  Var Zeit Verfälle rechenbar* Filter Strikes Preis>=Breite möglich')
                for v, (b, n) in VARIANTEN.items():
                    for z, _, _ in ZEITRAEUME:
                        r = [q for q in zeilen if q['laufzeit'] == n and q[schl] == z]
                        rb = [q for q in r if q[f'art_b{b}'] in ('', 'strike')]
                        fi = [q for q in rb if '_f' in q and round(q['_f'][i], 9) >= SCHWELLE]
                        sk = [q for q in fi if q[f'art_b{b}'] == '']
                        zu = [q for q in sk if q[f'preis_b{b}'] >= b]
                        out(f'  {v}  {z}  {len(r):>7} {len(rb):>10} {len(fi):>6} {len(sk):>7} {len(zu):>13} {len(sk) - len(zu):>7}')
        out('* rechenbar = ohne Datenmangel; fehlende Strikes werden erst in der Spalte „Strikes“ abgezogen')
    out('')

    # --- B4 Stichprobe
    out('== B4 STICHPROBE (Zufallsstartwert 1) ==')
    zufall = random.Random(1)
    probe = []
    for z, a, b in ZEITRAEUME:
        probe += sorted(zufall.sample([d for d in da if a <= d <= b], STICHPROBE[z]))
    for m in CRASH:
        probe += [zufall.choice([d for d in da if d.startswith(m)])]
    out('Verfall = nächster Monatsverfall mit mindestens 7 Kalendertagen Abstand')
    out('  Datum       Verfall     F        VX-Schluss  Abw.    VX-Settle  Abw.')
    def vergleich(d, x):
        s = ketten(d).get(x)
        f = s and zins[d] is not None and V.terminkurs(s, zins[d] / 100, (V.tag(x) - V.tag(d)).days)
        return (f['F'] if f else None, *vxda[x].get(d, (None, None)))
    def spalte(f, v):
        return f'{v:>8.3f}  {f - v:+.3f}' if f is not None and v is not None else '   offen     –  '
    def bilanz(paare):
        ab = [(abs(f - v), d) for d, f, v in paare if f is not None and v is not None]
        return (f'n {len(ab)}, Mittel {sum(a for a, _ in ab) / len(ab):.3f}, Maximum {max(ab)[0]:.3f} ({max(ab)[1]}), '
                f'über 0,30: {sum(a > 0.30 for a, _ in ab)}') if ab else 'offen'
    zl = []
    for d in probe:
        x = next(x for x, _ in mv if (V.tag(x) - V.tag(d)).days >= 7)
        f, c, st_ = vergleich(d, x)
        zl.append((d, f, c, st_))
        out(f'  {d}  {x}  ' + (f'{f:.3f}' if f is not None else 'nicht berechenbar') + f' {spalte(f, c)}  {spalte(f, st_)}')
    out('Abweichung (Betrag) zum VX-Schluss: ' + bilanz([(d, f, c) for d, f, c, _ in zl]))
    out('Abweichung (Betrag) zum VX-Settle:  ' + bilanz([(d, f, s_) for d, f, _, s_ in zl]))
    if any(vxda.values()):
        out('Zusatz, alle Einstiegstage aus B6 (je Laufzeit), gleiche Rechnung gegen VX-Settle:')
        for z, _, _ in ZEITRAEUME:
            al = [(q['einstieg'], *vergleich(q['einstieg'], q['verfall'])) for q in zeilen
                  if q['zeitraum_einstieg'] == z and q['einstieg'] in puffer and ketten(q['einstieg'])]
            out(f'  {z}: ' + bilanz([(d, f, s_) for d, f, _, s_ in al]))
    out('')

    # --- B3 / B5
    out('== B5 DATENBERICHT ==')
    leer, fehl = set(st['leer']), set(st['api_fehler'])
    x, wt = V.tag(V.VON), 0
    while x <= V.tag(V.BIS):
        wt += x.weekday() < 5 and x.isoformat() not in zins
        x += dt.timedelta(1)
    out(f'Handelstage {len(tage)}, mit Kette {len(da)}, erster {da[0]}, letzter {ende}; keine Daten (zweimal leer) {len(leer)}, '
        f'API-Fehler {len(fehl)}, Wochentage ohne Handel {wt}')
    innen = [d for d in tage if d < ende and d not in set(da)]
    out(f'Lücken vor dem letzten Kettentag: {len(innen)}' + (': ' + ', '.join(innen) if innen else ''))
    with open(os.path.join(ziel, 'H7_Datenbericht_Monate.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['monat', 'handelstage_erwartet', 'tage_mit_kette', 'erster_tag', 'letzter_tag', 'luecken', 'kurse', 'gekreuzt_%', 'leer_%', 'null_%',
                    'nur_geld_null_%', 'kurse_am_verfallstag_ausgenommen', 'spanne_am_geld_punkte', 'spanne_am_geld_%'])
        jahr = collections.defaultdict(lambda: [collections.Counter(), []])
        for m in sorted({d[:7] for d in tage}):
            soll, ist, c = [d for d in tage if d[:7] == m], [d for d in da if d[:7] == m], monat[m]
            pr = lambda k: round(c[k] / c['kurse'] * 100, 2) if c['kurse'] else ''
            sp = spanne[m]
            w.writerow([m, len(soll), len(ist), ist[0] if ist else '', ist[-1] if ist else '', ' '.join(d for d in soll if d not in ist), c['kurse'],
                        pr('gekreuzt'), pr('leer'), pr('null'), pr('geld0'), c['am_verfallstag'],
                        round(sum(a for a, _ in sp) / len(sp), 3) if sp else '', round(sum(a for _, a in sp) / len(sp), 1) if sp else ''])
            jahr[m[:4]][0].update(c)
            jahr[m[:4]][0]['soll'] += len(soll)
            jahr[m[:4]][1] += sp
    out('Jahr  Tage/erwartet  Kurse     gekreuzt  leer   null    nur Geld 0  Spanne am Geld')
    for j, (c, sp) in sorted(jahr.items()):
        if not c['kurse']:
            out(f'{j}  {c["tage"]}/{c["soll"]}  keine Kurse')
            continue
        pr = lambda k: f'{c[k] / c["kurse"] * 100:.2f} %'
        out(f'{j}  {c["tage"]}/{c["soll"]}  {c["kurse"]:>8}  {pr("gekreuzt")}  {pr("leer")}  {pr("null")}  {pr("geld0")}  '
            f'{sum(a for a, _ in sp) / len(sp):.3f} Punkte, {sum(a for _, a in sp) / len(sp):.1f} %')
    if vix:
        top = sorted(((q[1], d) for d, q in vix.items() if q[1] is not None), reverse=True)[:25]
        out('25 Tage mit dem höchsten VIX-Schluss: ' + '; '.join(f'{d} {v:g} {"Kette" if d in set(da) else "FEHLT"}' for v, d in top))
    else:
        out('25 höchste VIX-Schlusskurse: OFFEN (Cboe-Datei fehlt)')
    text = '\n'.join(L) + '\n'
    with open(os.path.join(ziel, 'H7_Auswertung.txt'), 'w') as f:
        f.write(text)
    print(text)


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit('Aufruf: python3 tools/h7_stufe0.py ZIELORDNER')
    main(sys.argv[1])
