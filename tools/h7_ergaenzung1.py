#!/usr/bin/env python3
"""
H7 · Stufe 0 · Ergänzung 1: B6 (nicht rechenbar) und B7 (handelbare Einstiege) nach fester Regel.
Berechnet KEINE Gewinne, Verluste oder Abrechnungen.  Aufruf: python3 tools/h7_ergaenzung1.py ZIELORDNER
"""
import csv, os, random, sys

import h7_stufe0 as H
import vix_data as V

GRENZE, MIN_EINSTIEGE, GEBUEHR = 0.15, 30, 0.026       # 15 %, 30 Einstiege, 2,60 $ je Spread (Multiplikator 100)
ZR = ('Z1', 'Z2', 'Z3')
NACHBARN = [('V1', 'V2'), ('V3', 'V4'), ('V1', 'V3'), ('V2', 'V4')]


def zeile(var, x, tage, ketten, zins, vix, soq):
    """Alle Rohwerte für eine Variante und einen Verfall."""
    b, n = H.VARIANTEN[var]
    z = {'variante': var, 'breite': b, 'laufzeit': n, 'verfall': x}
    et = H.einstiegstage(x, n, tage)
    if not et:
        return dict(z, zeitraum='', status='Zieltag vor Datenbeginn')
    e = et[0]                                          # bei gleichem Abstand der frühere
    z.update(einstieg=e, zeitraum=H.zeitraum(e), kalendertage=(V.tag(x) - V.tag(e)).days, handelstage=H.handelstage_bis(e, x, tage),
             vix_schluss=vix.get(e, (None, None))[1], zins=zins.get(e))
    if x in soq:
        z.update(abrechnungswert=soq[x][0], abrechnung_quelle='SOQ')
    elif vix.get(x, (None,))[0] is not None:
        z.update(abrechnungswert=vix[x][0], abrechnung_quelle='VIX-Eröffnung (Ersatz)')
    p = H.pruefe(x, e, b, ketten, zins)
    k = (ketten(e) or {}).get(x, {})
    z.update(F=p['F'], put_kauf=p['K_kauf'], put_verkauf=p['K_verkauf'], preis=p['preis'])
    if p['F'] is not None:
        f = V.terminkurs(k, zins[e] / 100, z['kalendertage'])
        z.update(K=f['K'], call_geld=k[f['K']]['C'][0], call_brief=k[f['K']]['C'][1], put_geld=k[f['K']]['P'][0], put_brief=k[f['K']]['P'][1])
    for name, K in (('kauf', p['K_kauf']), ('verkauf', p['K_verkauf'])):
        q = k.get(K, {}).get('P')
        if q:
            z.update({f'{name}_geld': q[0], f'{name}_brief': q[1]})
    grund = p['grund'] if p['art'] == 'daten' else ''
    if not grund and 'abrechnungswert' not in z:
        grund = 'kein Abrechnungswert'
    if not grund and z['vix_schluss'] is None:
        grund = 'kein VIX-Schluss'
    z['nicht_rechenbar'] = grund
    if p['F'] is not None and z['vix_schluss'] is not None:
        z['filterwert'] = (p['F'] - z['vix_schluss']) / z['handelstage']
    z['filter'] = not grund and z['filterwert'] >= H.SCHWELLE              # ungerundet
    z['strike_fehlt'] = p['art'] == 'strike'
    z['preis_zu_hoch'] = p['preis'] is not None and p['preis'] >= b
    z['nur_mit_gebuehr'] = p['preis'] is not None and p['preis'] < b <= round(p['preis'] + GEBUEHR, 6)
    z['geld0_verkauf'] = z.get('verkauf_geld') == 0
    z['status'] = ('nicht rechenbar' if grund else 'Filter nicht erfüllt' if not z['filter'] else 'Strike fehlt' if z['strike_fehlt']
                   else 'Preis >= Breite' if z['preis_zu_hoch'] else 'handelbar')
    return z


def zaehle(zeilen):
    a = len(zeilen)
    rb = [z for z in zeilen if not z['nicht_rechenbar']]
    c = [z for z in rb if z['filter']]
    d = sum(z['strike_fehlt'] for z in c)
    e = sum(z['preis_zu_hoch'] for z in c)
    return {'a': a, 'b': len(rb), 'c': len(c), 'd': d, 'e': e, 'f': len(c) - d - e, 'g': (d + e) / len(c) if c else None,
            'nr': (a - len(rb)) / a if a else None, 'gebuehr': sum(z['nur_mit_gebuehr'] for z in c)}


def urteil(tab):
    """tab[Variante][Zeitraum] = zaehle(...) → ({Variante: Gründe}, Text). Feste Regel aus Ergänzung 1."""
    gruende = {}
    for v, (_, n) in H.VARIANTEN.items():
        g = []
        for z in ('Z2', 'Z3'):
            if any(tab[w][z]['nr'] is not None and tab[w][z]['nr'] > GRENZE for w, (_, m) in H.VARIANTEN.items() if m == n):
                g.append(f'{n} Tage in {z} über 15 % nicht rechenbar')
            if tab[v][z]['f'] < MIN_EINSTIEGE:
                g.append(f"nur {tab[v][z]['f']} Einstiege in {z} (< 30)")
            if tab[v][z]['g'] is not None and tab[v][z]['g'] > GRENZE:
                g.append(f"Ausfallquote {tab[v][z]['g'] * 100:.1f} % in {z}")
        gruende[v] = g
    ok = sorted({v for p in NACHBARN if not gruende[p[0]] and not gruende[p[1]] for v in p})
    return gruende, 'Stufe 1 möglich mit Varianten ' + ', '.join(ok) if ok else 'H7 nicht entscheidbar, Ende'


def main(ziel):
    os.makedirs(ziel, exist_ok=True)
    vix, soq = H.lies_vix(os.path.join(V.cboe_dir(), 'VIX_History.csv')), H.lies_soq(os.path.join(V.cboe_dir(), 'soq.csv'))
    if not vix:
        sys.exit('Fehler: Cboe-Dateien fehlen (python3 tools/vix_data.py cboe).')
    zins, puffer = V.tagesreihe(), {}
    tage = sorted(zins)
    def ketten(d):
        if d not in puffer:
            puffer[d] = V.kette(d)
        return puffer[d]
    ende = max(d for d in tage if os.path.exists(V.pfad(d)))
    alle = [zeile(v, x, tage, ketten, zins, vix, soq) for v in H.VARIANTEN for x, _ in V.monatsverfaelle()]
    for z in alle:
        if z.get('einstieg', '') > ende:
            z.update(zeitraum='', status='Einstiegstag nach Kettenende')
    tab = {v: {q: zaehle([z for z in alle if z['variante'] == v and z['zeitraum'] == q]) for q in ZR} for v in H.VARIANTEN}
    gruende, text = urteil(tab)
    pz = lambda x: '–' if x is None else f'{x * 100:.1f} %'
    L = []
    out = L.append
    out('URTEIL NACH FESTER REGEL: ' + text)
    out('')
    out('Variante | f in Z2 | f in Z3 | g in Z2 | g in Z3 | nicht rechenbar Z2 / Z3 | bleibt | Grund')
    for v in H.VARIANTEN:
        a, b = tab[v]['Z2'], tab[v]['Z3']
        out(f"{v} | {a['f']} | {b['f']} | {pz(a['g'])} | {pz(b['g'])} | {pz(a['nr'])} / {pz(b['nr'])} | "
            f"{'nein' if gruende[v] else 'ja'} | {'; '.join(gruende[v]) or '–'}")
    out('')
    out('== B6 NEU · NICHT RECHENBAR (ohne fehlende Strikes, Grenze 15 %) ==')
    for n in H.LAUFZEITEN:
        for q in ZR:
            t = [tab[v][q] for v, (_, m) in H.VARIANTEN.items() if m == n]
            u = [x['nr'] > GRENZE for x in t]
            out(f"{n} Tage {q}: Breite 1 {t[0]['a'] - t[0]['b']}/{t[0]['a']} = {pz(t[0]['nr'])}, Breite 2 {t[1]['a'] - t[1]['b']}/{t[1]['a']} = {pz(t[1]['nr'])}"
                f" → {'über' if any(u) else 'unter'} der Grenze" + (' · URTEIL WEICHT ZWISCHEN DEN BREITEN AB' if u[0] != u[1] else ''))
    inz = [z for z in alle if z['zeitraum']]
    nr = [z for z in inz if z['nicht_rechenbar']]
    out(f'Nicht rechenbare Fälle: {len(nr)}')
    for z in nr:
        out(f"  {z['variante']} {z['einstieg']} Verfall {z['verfall']}: {z['nicht_rechenbar']}")
    er = sorted({z['verfall'] for z in inz if z.get('abrechnung_quelle', '').startswith('VIX')})
    out(f'Verfälle nur mit Ersatzwert (VIX-Eröffnung statt SOQ): {len(er)}' + (': ' + ', '.join(er) if er else ''))
    g0 = [z for z in inz if z['geld0_verkauf']]
    out(f'Geld = 0 beim verkauften Put: {len(g0)}')
    for z in g0:
        out(f"  {z['variante']} {z['einstieg']} Verfall {z['verfall']} Put {z['put_verkauf']:g}, Brief {z['verkauf_brief']:g}, {z['status']}")
    for s, titel in (('Einstiegstag nach Kettenende', f'Nicht mitgezählt, Einstiegstag nach dem letzten Kettentag {ende}'),
                     ('Zieltag vor Datenbeginn', 'Nicht mitgezählt, Zieltag vor Datenbeginn 2008-01-02 (liegt vor Z1)')):
        out(titel + ':')
        for n in H.LAUFZEITEN:
            out(f'  {n} Tage: ' + ', '.join(z['verfall'] + (f" (Einstieg {z['einstieg']})" if z.get('einstieg') else '')
                                            for z in alle if z['status'] == s and z['laufzeit'] == n and z['breite'] == 1))
    out('')
    out('== B7 NEU · HANDELBARE EINSTIEGE ==')
    out('a Monatsverfälle, b rechenbar, c Filter erfüllt, d Strike fehlt, e Preis >= Breite, f handelbar, g Ausfallquote, h nur durch 2,60 $ Gebühren >= Breite')
    out('Var Zeit    a    b    c    d    e    f        g    h')
    for v in H.VARIANTEN:
        for q in ZR:
            t = tab[v][q]
            out(f"{v}  {q}  " + ' '.join(f'{t[k]:>4}' for k in 'abcdef') + f"  {pz(t['g']):>7} {t['gebuehr']:>4}")
    de = [z for z in inz if z['status'] in ('Strike fehlt', 'Preis >= Breite')]
    out(f'Einzelfälle aus d und e: {len(de)}')
    out('  Var  Einstieg    Verfall     VIX     F        Kauf   Verkauf  Preis  Grund')
    for z in de:
        out(f"  {z['variante']}   {z['einstieg']}  {z['verfall']}  {z['vix_schluss']:.2f}  {z['F']:.4f}  {z['put_kauf']:g}  {z['put_verkauf']:g}  "
            f"{'–' if z['preis'] is None else z['preis']}  " + (f"Put {z['put_verkauf']:g} nicht vorhanden" if z['strike_fehlt'] else 'Preis >= Breite'))
    out('')
    out('== GRENZFÄLLE: FILTERWERT 0,09 BIS 0,11 ==')
    for z in sorted((z for z in inz if z['breite'] == 1 and 0.09 <= z.get('filterwert', 0) <= 0.11), key=lambda z: z['filterwert']):
        out(f"  {z['laufzeit']} Tage {z['zeitraum']} {z['einstieg']} Verfall {z['verfall']}: F {z['F']:.4f}, VIX {z['vix_schluss']:.2f}, "
            f"{z['handelstage']} Handelstage, Filterwert {z['filterwert']:.6f} → {'erfüllt' if z['filter'] else 'nicht erfüllt'}")
    out('')
    out('== 10 VERFÄLLE JE ZEITRAUM (Startwert 1, Zeitraum nach Einstiegstag bei 21 Tagen) ==')
    zufall = random.Random(1)
    ix = {(z['variante'], z['verfall']): z for z in alle}
    ku = lambda z, n: f"{z[n + '_geld']:g}/{z[n + '_brief']:g}" if n + '_geld' in z else 'fehlt'
    for q in ZR:
        for x in sorted(zufall.sample([z['verfall'] for z in alle if z['variante'] == 'V1' and z['zeitraum'] == q], 10)):
            for a, b in (('V1', 'V2'), ('V3', 'V4')):
                z, y = ix[a, x], ix[b, x]
                if 'K' not in z:
                    out(f"{q} Verfall {x}, {z['laufzeit']} Tage: {z['status']}")
                    continue
                out(f"{q} Verfall {x}, {z['laufzeit']} Tage: Einstieg {z['einstieg']}, VIX {z['vix_schluss']:.2f}, K {z['K']:g}, Call {ku(z, 'call')}, "
                    f"Put {ku(z, 'put')}, Zins {z['zins']:g} %, F {z['F']:.4f}, {z['handelstage']} Handelstage, Filterwert {z['filterwert']:.5f}")
                out(f"     Kauf Put {z['put_kauf']:g} {ku(z, 'kauf')} · {a}: Put {z['put_verkauf']:g} {ku(z, 'verkauf')}, Preis {z['preis']}, {z['status']}"
                    f" · {b}: Put {y['put_verkauf']:g} {ku(y, 'verkauf')}, Preis {y['preis']}, {y['status']}")
    with open(os.path.join(ziel, 'H7_E1_Einstiege.csv'), 'w', newline='') as f:
        felder = list(dict.fromkeys(k for z in alle for k in z))
        w = csv.DictWriter(f, felder, restval='')
        w.writeheader()
        w.writerows(alle)
    s = '\n'.join(L) + '\n'
    with open(os.path.join(ziel, 'H7_E1_Auswertung.txt'), 'w') as f:
        f.write(s)
    print(s)


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit('Aufruf: python3 tools/h7_ergaenzung1.py ZIELORDNER')
    main(sys.argv[1])
