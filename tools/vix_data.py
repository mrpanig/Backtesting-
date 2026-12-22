#!/usr/bin/env python3
"""
VIX-Optionen: Laden, Verfallskalender und Terminkurs (wiederverwendbar, kein Strategietest).

  AV_KEY=… python3 tools/vix_data.py laden [--rpm 70] [--workers 6]
  python3 tools/vix_data.py cboe      # VIX-Tageswerte, Abrechnungswerte (SOQ) und VX-Kontrakte von Cboe
  python3 tools/vix_data.py status

Quelle: Alpha Vantage HISTORICAL_OPTIONS, Symbol VIX. Ablage: av-data/vix/opt/JJJJ/JJJJ-MM-TT.json.gz
(av-data/ ist nicht in Git). Der Schlüssel kommt nur aus der Umgebungsvariable AV_KEY.

DATUMSGRENZE: Daten ab 2025-01-01 werden weder abgerufen noch gespeichert; Verfälle nach dem
2024-12-31 werden direkt nach dem Einlesen verworfen. Es gibt keinen Schalter dafür.
"""
import argparse, csv, datetime as dt, gzip, io, json, math, os, re, sys, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VON, BIS = '2008-01-02', '2024-12-31'      # einschließlich
SPERRE = '2025-01-01'
MAX_DTE = 100
COLS = ['typ', 'verfall', 'strike', 'bid', 'ask', 'last', 'volume', 'oi']
DATUM = re.compile(r'\d{4}-\d\d-\d\d$')


def av_dir():
    return os.environ.get('OPTBT_AV_DIR') or os.path.join(ROOT, 'av-data')


def pruefe_datum(d):
    """Bricht ab, wenn ein Datum in den gesperrten Bereich (ab 2025-01-01) fällt."""
    if not DATUM.match(d):
        raise ValueError(f'Kein Datum: {d!r}')
    if d >= SPERRE:
        raise ValueError(f'Gesperrt: {d} liegt ab {SPERRE}.')
    return d


def tag(s):
    return dt.date.fromisoformat(s)


def zahl(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------- Handelstage und Zins
def tagesreihe():
    """{Handelstag: Zins in % oder None} aus der Tagesdatei von SPY (dieselbe Zinsreihe wie im Tester, 3-Monats-T-Bill)."""
    out = {}
    with open(os.path.join(av_dir(), 'train', 'SPY', 'daily.csv')) as f:
        kopf = f.readline().strip().split(',')
        i, j = kopf.index('date'), kopf.index('r')
        for z in f:
            v = z.rstrip('\n').split(',')
            if VON <= v[i] <= BIS:
                out[v[i]] = zahl(v[j])
    return out


def handelstage():
    return sorted(tagesreihe())


# ---------------------------------------------------------------- Kette einlesen
def filtere(rows, d):
    """Rohzeilen eines Tages → gespeicherte Zeilen. Verfälle ab 2025, nach > MAX_DTE Tagen oder vor dem Tag fallen weg."""
    pruefe_datum(d)
    out, weg = [], {'verfall_ab_2025': 0, 'laufzeit': 0, 'falsches_datum': 0, 'unlesbar': 0}
    for x in rows:
        exp, K = x.get('expiration') or '', zahl(x.get('strike'))
        if x.get('date') not in (None, d):
            weg['falsches_datum'] += 1
        elif K is None or not DATUM.match(exp) or x.get('type') not in ('call', 'put'):
            weg['unlesbar'] += 1
        elif exp >= SPERRE:
            weg['verfall_ab_2025'] += 1
        elif not 0 <= (tag(exp) - tag(d)).days <= MAX_DTE:
            weg['laufzeit'] += 1
        else:
            out.append(['C' if x['type'] == 'call' else 'P', exp, K, zahl(x.get('bid')), zahl(x.get('ask')),
                        zahl(x.get('last')), zahl(x.get('volume')), zahl(x.get('open_interest'))])
    out.sort(key=lambda z: (z[1], z[2], z[0]))
    return out, weg


def pfad(d):
    pruefe_datum(d)
    return os.path.join(av_dir(), 'vix', 'opt', d[:4], d + '.json.gz')


def kette(d):
    """{Verfall: {Strike: {'C': (Geld, Brief), 'P': (Geld, Brief)}}} oder None, wenn keine Kette gespeichert ist."""
    p = pfad(d)
    if not os.path.exists(p):
        return None
    with gzip.open(p, 'rt') as f:
        doc = json.load(f)
    out = {}
    for z in doc['rows']:
        if z[1] < SPERRE:
            out.setdefault(z[1], {}).setdefault(z[2], {})[z[0]] = (z[3], z[4])
    return out


# ---------------------------------------------------------------- Kurse und Terminkurs
def kurs_fehler(q):
    """None, wenn das Kurspaar gültig ist (Brief > 0, Geld >= 0, Geld <= Brief), sonst der Grund."""
    if q is None:
        return 'kein Kontrakt'
    bid, ask = q
    if bid is None or ask is None:
        return 'Kurs leer'
    if ask <= 0:
        return 'Brief 0' if ask == 0 else 'Brief negativ'
    if bid < 0:
        return 'Geld negativ'
    if bid > ask:
        return 'Geld über Brief'
    return None


def gueltig(q):
    return kurs_fehler(q) is None


def terminkurs(strikes, r, tage):
    """
    Terminkurs aus der Put-Call-Parität: K mit der kleinsten Differenz |Call-Mitte − Put-Mitte|,
    F = K + e^(r·T) · (Call-Mitte − Put-Mitte), r dezimal, T = Kalendertage/365.
    Nur Strikes mit gültigem Call UND Put. Liefert {F, K, diff, paare} oder None.
    Haben mehrere Strikes dieselbe kleinste Differenz, gilt der tiefere; 'mehrdeutig' enthält dann alle.
    """
    paare = []
    for K, q in strikes.items():
        if gueltig(q.get('C')) and gueltig(q.get('P')):
            d = (q['C'][0] + q['C'][1]) / 2 - (q['P'][0] + q['P'][1]) / 2
            paare.append((round(abs(d), 9), K, d))
    if not paare:
        return None
    paare.sort()
    best = paare[0]
    return {'F': best[1] + math.exp(r * tage / 365) * best[2], 'K': best[1], 'diff': best[2], 'paare': len(paare),
            'mehrdeutig': [p[1] for p in paare if p[0] == best[0]] if len(paare) > 1 and paare[1][0] == best[0] else []}


# ---------------------------------------------------------------- Verfallskalender
def _dritter_freitag(j, m):
    e = dt.date(j, m, 1)
    return e + dt.timedelta(days=(4 - e.weekday()) % 7 + 14)


def _ostern(j):
    a, b, c = j % 19, j // 100, j % 100
    d, e = b // 4, b % 4
    g = (8 * b + 13) // 25
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    n = h + l - 7 * m + 114
    return dt.date(j, n // 31, n % 31 + 1)


def feiertage(j):
    """Planmäßige Feiertage der US-Börse im Jahr j (ohne Sonderschließungen wie Hurrikan Sandy)."""
    def n_ter(m, wt, n):
        e = dt.date(j, m, 1)
        return e + dt.timedelta(days=(wt - e.weekday()) % 7 + 7 * (n - 1))
    def fest(m, t):
        d = dt.date(j, m, t)
        return d - dt.timedelta(1) if d.weekday() == 5 else d + dt.timedelta(1) if d.weekday() == 6 else d
    mai = dt.date(j, 5, 31)
    out = {n_ter(1, 0, 3), n_ter(2, 0, 3), _ostern(j) - dt.timedelta(2), mai - dt.timedelta(mai.weekday()),
           fest(7, 4), n_ter(9, 0, 1), n_ter(11, 3, 4), fest(12, 25)}
    if dt.date(j, 1, 1).weekday() != 5:      # Neujahr am Samstag wird nicht vorgeholt
        out.add(fest(1, 1))
    if j >= 2022:
        out.add(fest(6, 19))
    return out


def monatsverfall(j, m):
    """
    Monatsverfall der VIX-Optionen: Mittwoch 30 Tage vor dem dritten Freitag des Folgemonats. Ist dieser Freitag
    ein Feiertag, zählt der Handelstag davor; ist der so bestimmte Verfallstag ein Feiertag, der Handelstag davor.
    Liefert (Datum, Hinweis).
    """
    jn, mn = (j + 1, 1) if m == 12 else (j, m + 1)
    fr = _dritter_freitag(jn, mn)
    basis, hinweis = fr, ''
    if fr in feiertage(jn):
        basis -= dt.timedelta(1)
        hinweis = f'dritter Freitag {fr} ist Feiertag'
    d = basis - dt.timedelta(30)
    while d.weekday() > 4 or d in feiertage(d.year):
        hinweis = (hinweis + '; ' if hinweis else '') + f'{d} ist Feiertag'
        d -= dt.timedelta(1)
    return d.isoformat(), hinweis


def monatsverfaelle(von=VON, bis=BIS):
    pruefe_datum(bis)
    out = []
    for j in range(int(von[:4]), int(bis[:4]) + 1):
        for m in range(1, 13):
            d, h = monatsverfall(j, m)
            if von <= d <= bis:
                out.append((d, h))
    return out


# ---------------------------------------------------------------- Laden
def _status_pfad():
    return os.path.join(av_dir(), 'vix', 'status.json')


def status():
    """{'ok': {...}, 'leer': {...}, 'api_fehler': {...}} je abgefragtem Handelstag."""
    try:
        with open(_status_pfad()) as f:
            return json.load(f)
    except FileNotFoundError:
        return {'ok': {}, 'leer': {}, 'api_fehler': {}}


def _schreibe(p, data):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + '.tmp', 'wb') as f:
        f.write(data)
    os.replace(p + '.tmp', p)


def laden(rpm, workers):
    import av_fetch as A
    A.LIM = A.Limiter(rpm)
    st, lock = status(), threading.Lock()
    todo = [d for d in handelstage() if d not in st['ok'] and d not in st['leer']]
    print(f'{len(todo)} Handelstage offen', flush=True)

    def job(d):
        pruefe_datum(d)
        for versuch in (1, 2):          # leere Antwort einmal wiederholen
            rows = A.options_day('VIX', d)
            if rows:
                return rows
            if versuch == 1:
                time.sleep(5)
        return []

    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(job, d): d for d in todo}
        for n, f in enumerate(as_completed(futs), 1):
            d = futs[f]
            try:
                rows = f.result()
            except Exception as e:
                st['api_fehler'][d] = A.clean(e)[:200]
            else:
                st['api_fehler'].pop(d, None)
                if rows:
                    keep, weg = filtere(rows, d)
                    doc = {'format': 'optbt-vix-1', 'symbol': 'VIX', 'd': d, 'roh': len(rows), 'verworfen': weg,
                           'cols': COLS, 'rows': keep}
                    _schreibe(pfad(d), gzip.compress(json.dumps(doc, separators=(',', ':')).encode(), 6))
                    st['ok'][d] = len(keep)
                else:
                    st['leer'][d] = 'zweimal leer'
            if n % 100 == 0 or n == len(todo):
                with lock:
                    _schreibe(_status_pfad(), json.dumps(st).encode())
                print(f'{n}/{len(todo)} · {n / (time.time() - t0) * 60:.0f}/min · leer {len(st["leer"])} · '
                      f'Fehler {len(st["api_fehler"])}', flush=True)


# ---------------------------------------------------------------- Cboe
CBOE_VIX = 'https://cdn-api.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv'
CBOE_SOQ = 'https://cdn.cboe.com/resources/futures/archive/volume-and-price/CFE_FinalSettlement_Archive.csv'
CBOE_VX_ALT = 'https://cdn.cboe.com/resources/futures/archive/volume-and-price/CFE_{}{}_VX.csv'
CBOE_VX_NEU = 'https://cdn.cboe.com/data/us/futures/market_statistics/historical_data/VX/VX_{}.csv'
MONATSCODE = 'FGHJKMNQUVXZ'


def iso(s):
    """'10/22/2008' oder '2008-10-22' → '2008-10-22', sonst None."""
    m = re.match(r'(\d{1,2})/(\d{1,2})/(\d{4})$', s.strip())
    return f'{m[3]}-{int(m[1]):02d}-{int(m[2]):02d}' if m else s.strip() if DATUM.match(s.strip()) else None


def bis_2024(text):
    """CSV-Zeilen mit Datum in der ersten Spalte (als JJJJ-MM-TT); alles ab 2025-01-01 fällt weg."""
    out = []
    for z in csv.reader(io.StringIO(text)):
        d = iso(z[0]) if z else None
        if d and d < SPERRE:
            out.append([d] + z[1:])
    return out


def _hole(url):
    """Text oder None, wenn Cboe die Datei nicht hat (403/404)."""
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'}), timeout=60) as r:
            return r.read().decode('utf-8-sig')
    except urllib.error.HTTPError as e:
        if e.code in (403, 404):
            return None
        raise


def _csv(p, kopf, zeilen):
    f = io.StringIO()
    csv.writer(f, lineterminator='\n').writerows([kopf] + zeilen)
    _schreibe(p, f.getvalue().encode())


def vx_kontrakt(neu, alt):
    """Zwei Fassungen eines VX-Kontrakts zusammenführen: {Tag: (Close, Settle)}; 0 und leer = kein Wert, neue Datei zuerst."""
    out = {}
    for zeilen in (alt, neu):
        for z in zeilen:
            c, s = (v if v and v > 0 else None for v in (zahl(z[5]), zahl(z[6])))
            a = out.get(z[0], (None, None))
            out[z[0]] = (c or a[0], s or a[1])
    return out


def cboe_dir():
    return os.path.join(av_dir(), 'vix', 'cboe')


def cboe():
    ziel = cboe_dir()
    t = _hole(CBOE_VIX)
    _csv(os.path.join(ziel, 'VIX_History.csv'), next(csv.reader(io.StringIO(t))), bis_2024(t))
    archiv = {(int(z['SettlementYear']), int(z['SettlementMonth'])): zahl(z['SettlementPrice'])
              for z in csv.DictReader(io.StringIO(_hole(CBOE_SOQ)))
              if z['Symbol'] == 'VX' and int(z['SettlementYear']) < int(SPERRE[:4])}

    def job(d):
        neu, alt = _hole(CBOE_VX_NEU.format(d)), _hole(CBOE_VX_ALT.format(MONATSCODE[int(d[5:7]) - 1], d[2:4]))
        k = vx_kontrakt(bis_2024(neu or ''), bis_2024(alt or ''))
        _csv(os.path.join(ziel, 'vx', d + '.csv'), ['tag', 'close', 'settle'],
             [[x, *('' if v is None else v for v in k[x])] for x in sorted(k)])
        return d, k

    zeilen = []
    with ThreadPoolExecutor(6) as ex:
        for d, k in ex.map(job, [x for x, _ in monatsverfaelle()]):
            a, letzter = archiv.get((int(d[:4]), int(d[5:7]))), max(k, default='')
            v = k[d][1] if d in k else None                 # nur die Zeile am Verfallstag selbst ist die Abrechnung
            if d <= '2013-04-30':
                soq, q = a, 'CFE_FinalSettlement_Archive.csv'
            else:
                soq, q = v, 'VX-Kontraktdatei, letzte Zeile, Settle'
            zeilen.append([d, '' if soq is None else soq, q if soq is not None else '', '' if a is None else a,
                           '' if v is None else v, letzter])
    _csv(os.path.join(ziel, 'soq.csv'), ['verfall', 'soq', 'quelle', 'archiv', 'kontraktdatei', 'letzter_tag_kontrakt'], zeilen)
    print(f'VIX-Tageswerte, {len(zeilen)} VX-Kontrakte, SOQ für {sum(z[1] != "" for z in zeilen)} Verfälle gespeichert')


def vx_kurse(verfall):
    """{Tag: (Close, Settle)} des VX-Kontrakts mit diesem Verfall oder {}."""
    p = os.path.join(cboe_dir(), 'vx', pruefe_datum(verfall) + '.csv')
    if not os.path.exists(p):
        return {}
    with open(p) as f:
        return {z['tag']: (zahl(z['close']), zahl(z['settle'])) for z in csv.DictReader(f) if z['tag'] < SPERRE}


def main():
    ap = argparse.ArgumentParser(description='VIX-Optionsketten laden (bis 2024-12-31).')
    ap.add_argument('befehl', choices=['laden', 'cboe', 'status'])
    ap.add_argument('--rpm', type=float, default=70)
    ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args()
    if a.befehl == 'laden':
        laden(a.rpm, a.workers)
    if a.befehl == 'cboe':
        return cboe()
    st = status()
    print({k: len(v) for k, v in st.items()}, 'letzter Tag mit Kette:', max(st['ok'], default='–'))


if __name__ == '__main__':
    main()
