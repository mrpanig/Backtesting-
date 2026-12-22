#!/usr/bin/env python3
"""
Lädt historische Optionsketten, unbereinigte Tageskurse, Splits, Dividenden und
Quartalszahlen-Termine von Alpha Vantage (Premium) und speichert sie gefiltert und
komprimiert außerhalb von Git (Standard: ./av-data/, steht in .gitignore).

Aufruf:
  AV_KEY=… python3 tools/av_fetch.py SPY QQQ [--out av-data] [--rpm 70] [--bis 2026-12-16]
  python3 tools/av_fetch.py --nur-start XSP        # nur frühestes/letztes Datum ermitteln
  python3 tools/av_fetch.py --status               # Fortschritt und Speicherbedarf

Der Schlüssel wird nur aus der Umgebungsvariable AV_KEY gelesen und nie ausgegeben oder
gespeichert (Fehlermeldungen werden davon bereinigt).

Speichern je Handelstag (nur Verfälle bis 90 Tage, Strikes ±25 % um den Schlusskurs):
  Spalten siehe OPT_COLS. iv/delta sind SELBST berechnet (Bjerksund-Stensland 2002 für
  amerikanische Optionen, Black-Scholes für europäische Indexoptionen wie XSP) aus der
  Bid/Ask-Mitte, mit 3-Monats-T-Bill-Zins (TREASURY_YIELD) und Dividendenrendite der
  letzten 12 Monate (nur Ex-Tage bis zum Handelstag, kein Vorgriff). av_iv/av_delta sind
  die Alpha-Vantage-Werte, nur zum Vergleich.

Daten ab 2025-01-01 (HOLDOUT_AB) liegen getrennt in <out>/holdout/ (Datei GESPERRT,
Dateien schreibgeschützt). Lesen nur über tools/av_load.js mit ausdrücklichem Holdout-Schalter.

Fortsetzbar: jeder fertige Tag ist eine Datei; leere Tage stehen in <out>/state/SYM.json.
Ein Abbruch (Strg+C, Container-Ende) verliert höchstens die gerade laufenden Tage.
"""
import argparse, datetime as dt, gzip, json, math, os, re, sys, threading, time
import urllib.parse, urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

import numpy as np

API = 'https://www.alphavantage.co/query'
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOLDOUT_AB = '2025-01-01'
AV_START = '2008-01-01'          # Alpha Vantage: davor „Date parameter out of range“
MAX_DTE = 90
STRIKE_BAND = 0.25
EUROPEAN = {'XSP', 'SPX'}         # europäisch, Barausgleich
DIV_PROXY = {'XSP': 'SPY'}        # Dividendenrendite vom ETF übernehmen
# Alte Ticker bei Alpha Vantage: (alter Ticker, gilt bis ausschließlich Datum)
ALIAS = {'QQQ': [('QQQQ', '2011-03-23')]}


def ticker(sym, d):
    for alt, bis in ALIAS.get(sym, []):
        if d < bis:
            return alt
    return sym
OPT_COLS = ['typ', 'verfall', 'strike', 'bid', 'ask', 'last', 'volume', 'oi',
            'iv', 'delta', 'av_iv', 'av_delta', 'std']
# typ: 'C'/'P'; std: 1 = Standardkontrakt (contractID-Wurzel = Symbol), 0 = angepasst (z. B. nach Split)

KEY = os.environ.get('AV_KEY', '')


def clean(s):
    s = str(s)
    return s.replace(KEY, '***') if KEY else s


# ---------------------------------------------------------------- Netz
class Limiter:
    """Gleichmäßige Abrufrate; halbiert sich bei Rate-Limit-Hinweisen von Alpha Vantage."""
    def __init__(self, rpm):
        self.gap = 60.0 / rpm
        self.next = time.monotonic()
        self.lock = threading.Lock()

    def wait(self):
        with self.lock:
            now = time.monotonic()
            t = max(now, self.next)
            self.next = t + self.gap
        if t > now:
            time.sleep(t - now)

    def slower(self):
        with self.lock:
            self.gap = min(self.gap * 2, 60.0)
            self.next = time.monotonic() + 30
        return 60.0 / self.gap


LIM = None
LOG = None


def log(msg):
    line = time.strftime('%Y-%m-%d %H:%M:%S ') + clean(msg)
    print(line, flush=True)
    if LOG:
        with open(LOG, 'a') as f:
            f.write(line + '\n')


def av(tries=6, raw=False, **params):
    """Ein Abruf. Liefert dict (JSON) oder str (CSV); raw=True: Bytes großer Antworten ungeparst."""
    if not KEY:
        sys.exit('Fehler: Umgebungsvariable AV_KEY fehlt.')
    params['apikey'] = KEY
    url = API + '?' + urllib.parse.urlencode(params)
    err = None
    for k in range(tries):
        LIM.wait()
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'optbt-fetch'})
            with urllib.request.urlopen(req, timeout=180) as r:
                body = r.read()
            if params.get('datatype') == 'csv' and not body.lstrip().startswith(b'{'):
                return body.decode()
            if raw and len(body) > 4096:
                return body
            d = json.loads(body)
            info = d.get('Information') or d.get('Note')
            if info and ('rate limit' in info.lower() or 'frequency' in info.lower()
                         or 'per minute' in info.lower()):
                rpm = LIM.slower()
                log(f'Rate-Limit-Hinweis, Rate jetzt {rpm:.0f}/min: {info[:120]}')
                continue
            if info:
                raise RuntimeError(info[:200])
            if 'Error Message' in d:
                raise RuntimeError(d['Error Message'][:200])
            return d
        except RuntimeError:
            raise
        except Exception as e:  # Netzwerk, abgeschnittene Antwort
            err = e
            time.sleep(3 * (k + 1))
    raise RuntimeError(clean(f'{params.get("function")} {params.get("symbol")} '
                             f'{params.get("date", "")}: {err}'))


def options_day(sym, date, raw=False):
    d = av(raw=raw, function='HISTORICAL_OPTIONS', symbol=ticker(sym, date), date=date)
    if isinstance(d, bytes):
        return d
    return d.get('data') or []


def process_raw(sym, day, body, european):
    """Im Rechenprozess: JSON einlesen und verarbeiten (entlastet das GIL der Abruf-Threads)."""
    rows = json.loads(body).get('data') or [] if isinstance(body, bytes) else body
    if not rows:
        return None, 0, 0
    data, n = process(sym, day, rows, european)
    return data, n, len(rows)


# ---------------------------------------------------------------- Bewertung
def ncdf(x):
    # Normalverteilung über erfc (Numerical Recipes erfcc, rel. Fehler < 1.2e-7)
    z = np.abs(x) / math.sqrt(2)
    t = 1.0 / (1.0 + 0.5 * z)
    r = t * np.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 +
        t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 +
        t * (-0.82215223 + t * 0.17087277)))))))))
    return np.where(x >= 0, 1 - 0.5 * r, 0.5 * r)


def bs_euro(call, S, K, T, r, q, v):
    sq = v * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * v * v) * T) / sq
    d2 = d1 - sq
    c = S * np.exp(-q * T) * ncdf(d1) - K * np.exp(-r * T) * ncdf(d2)
    p = K * np.exp(-r * T) * ncdf(-d2) - S * np.exp(-q * T) * ncdf(-d1)
    return np.where(call, c, p)


# Gauss-Legendre (10 Punkte, halbe Knoten) für die bivariate Normalverteilung nach Genz (|rho| < 0,925)
_GX = np.array([-0.9739065285171717, -0.8650633666889845, -0.6794095682990244,
                -0.4333953941292472, -0.1488743389816312])
_GW = np.array([0.0666713443086881, 0.1494513491505806, 0.2190863625159820,
                0.2692667193099963, 0.2955242247147529])


def bvn(a, b, rho):
    """P(X < a, Y < b) bei Korrelation rho (konstant, |rho| < 0,925)."""
    h, k = -a, -b
    hk = h * k
    hs = 0.5 * (h * h + k * k)
    asr = math.asin(rho)
    s = 0.0
    for x, w in zip(_GX, _GW):
        for sgn in (-1, 1):
            sn = math.sin(asr * (sgn * x + 1) / 2)
            s = s + w * np.exp((sn * hk - hs) / (1 - sn * sn))
    return s * asr / (4 * math.pi) + ncdf(-h) * ncdf(-k)


def _phi2(S, T, g, H, I, r, b, v):
    sq = v * np.sqrt(T)
    m = (b + (g - 0.5) * v * v) * T
    lam = (-r + g * b + 0.5 * g * (g - 1) * v * v) * T
    kap = 2 * b / (v * v) + (2 * g - 1)
    d1 = (np.log(S / H) + m) / sq
    d2 = (np.log(I * I / (S * H)) + m) / sq
    return np.exp(lam) * S ** g * (ncdf(-d1) - (I / S) ** kap * ncdf(-d2))


def _psi(S, T, g, H, I2, I1, t1, r, b, v):
    s1, sT = v * np.sqrt(t1), v * np.sqrt(T)
    m1 = (b + (g - 0.5) * v * v) * t1
    mT = (b + (g - 0.5) * v * v) * T
    e1 = (np.log(S / I1) + m1) / s1
    e2 = (np.log(I2 * I2 / (S * I1)) + m1) / s1
    e3 = (np.log(S / I1) - m1) / s1
    e4 = (np.log(I2 * I2 / (S * I1)) - m1) / s1
    f1 = (np.log(S / H) + mT) / sT
    f2 = (np.log(I2 * I2 / (S * H)) + mT) / sT
    f3 = (np.log(I1 * I1 / (S * H)) + mT) / sT
    f4 = (np.log(S * I1 * I1 / (H * I2 * I2)) + mT) / sT
    rho = math.sqrt(0.5 * (math.sqrt(5) - 1))
    lam = (-r + g * b + 0.5 * g * (g - 1) * v * v) * T
    kap = 2 * b / (v * v) + (2 * g - 1)
    return np.exp(lam) * S ** g * (bvn(-e1, -f1, rho) - (I2 / S) ** kap * bvn(-e2, -f2, rho)
                                   - (I1 / S) ** kap * bvn(-e3, -f3, -rho)
                                   + (I1 / I2) ** kap * bvn(-e4, -f4, -rho))


def bjs_call(S, K, T, r, b, v):
    """Bjerksund-Stensland (2002), amerikanischer Call, Cost of Carry b (vektorisiert)."""
    sqT = np.sqrt(T)
    euro = S * np.exp((b - r) * T) * ncdf((np.log(S / K) + (b + 0.5 * v * v) * T) / (v * sqT)) \
        - K * np.exp(-r * T) * ncdf((np.log(S / K) + (b - 0.5 * v * v) * T) / (v * sqT))
    early = b < r - 1e-12
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        v2 = v * v
        beta = (0.5 - b / v2) + np.sqrt(np.maximum((b / v2 - 0.5) ** 2 + 2 * r / v2, 0))
        beta = np.where(early, np.maximum(beta, 1 + 1e-9), 2.0)
        Binf = beta / (beta - 1) * K
        B0 = np.maximum(K, r / np.where(early, r - b, 1.0) * K)
        den = np.maximum((Binf - B0) * B0, 1e-12)
        t1 = 0.5 * (math.sqrt(5) - 1) * T
        h1 = -(b * t1 + 2 * v * np.sqrt(t1)) * K * K / den
        h2 = -(b * T + 2 * v * sqT) * K * K / den
        I1 = B0 + (Binf - B0) * (1 - np.exp(h1))
        I2 = B0 + (Binf - B0) * (1 - np.exp(h2))
        a1 = (I1 - K) * I1 ** (-beta)
        a2 = (I2 - K) * I2 ** (-beta)
        P = lambda *x: _phi2(*x, r, b, v)
        Q = lambda *x: _psi(*x, r, b, v)
        am = (a2 * S ** beta - a2 * P(S, t1, beta, I2, I2) + P(S, t1, 1, I2, I2) - P(S, t1, 1, I1, I2)
              - K * P(S, t1, 0, I2, I2) + K * P(S, t1, 0, I1, I2) + a1 * P(S, t1, beta, I1, I2)
              - a1 * Q(S, T, beta, I1, I2, I1, t1) + Q(S, T, 1, I1, I2, I1, t1) - Q(S, T, 1, K, I2, I1, t1)
              - K * Q(S, T, 0, I1, I2, I1, t1) + K * Q(S, T, 0, K, I2, I1, t1))
        am = np.where(S >= I2, S - K, am)
        am = np.where(np.isfinite(am), am, euro)       # numerische Ausreißer (sehr kleine Vola)
        am = np.maximum(am, np.maximum(euro, S - K))
    return np.where(early & (Binf > B0), am, np.maximum(euro, np.where(early, S - K, euro)))


def price(call, S, K, T, r, q, v, european):
    """Preis je Kontrakt; call ist ein bool-Array, K/T/v Arrays gleicher Länge."""
    if european:
        return bs_euro(call, S, K, T, r, q, v)
    r = max(r, 1e-6)
    b = r - q
    out = np.empty_like(v)
    c, p = call, ~call
    if c.any():
        out[c] = bjs_call(S, K[c], T[c], r, b, v[c])
    if p.any():
        out[p] = bjs_call(K[p], S, T[p], r - b, -b, v[p])     # Put-Call-Transformation
    return out


def _bisect(call, S, K, T, r, q, target, european, lo, hi, it):
    plo = price(call, S, K, T, r, q, lo, european)
    phi = price(call, S, K, T, r, q, hi, european)
    ok = (target > plo + 1e-9) & (target < phi)
    for _ in range(it):
        mid = 0.5 * (lo + hi)
        up = price(call, S, K, T, r, q, mid, european) < target
        lo = np.where(up, mid, lo)
        hi = np.where(up, hi, mid)
    return 0.5 * (lo + hi), ok


def _sub(x, m):
    return x[m] if np.ndim(x) else x


def implied(call, S, K, T, r, q, target, european, it=38):
    """IV per Bisektion. Amerikanisch: erst europäische IV (billig), dann enger Bereich
    [0,5·IV_eu, IV_eu] (amerikanischer Preis ≥ europäischer ⇒ IV_am ≤ IV_eu); Rest mit vollem Bereich."""
    n = len(target)
    lo0, hi0 = np.full(n, 0.005), np.full(n, 5.0)
    ivE, okE = _bisect(call, S, K, T, r, q, target, True, lo0, hi0, it)
    if european:
        iv, ok = ivE, okE
    else:
        iv, ok = np.full(n, np.nan), np.zeros(n, bool)
        lo = np.where(okE, np.maximum(0.005, 0.5 * ivE), 0.005)
        hi = np.where(okE, np.minimum(5.0, ivE * 1.0001 + 1e-6), 5.0)
        a, oka = _bisect(call, S, K, T, r, q, target, False, lo, hi, 24)
        iv[oka], ok[oka] = a[oka], True
        rest = ~oka
        if rest.any():
            b, okb = _bisect(call[rest], _sub(S, rest), K[rest], T[rest], r, q, target[rest], False,
                             lo0[rest], hi0[rest], it)
            iv[rest], ok[rest] = b, okb
    v = np.where(ok, iv, 0.2)
    h = 1e-3
    d = (price(call, S * (1 + h), K, T, r, q, v, european)
         - price(call, S * (1 - h), K, T, r, q, v, european)) / (2 * S * h)
    return np.where(ok, iv, np.nan), np.where(ok, d, np.nan)


# ---------------------------------------------------------------- Stammdaten
def fnum(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def load_rates(out, force=False):
    path = os.path.join(out, 'cache', 'treasury_3m.json')
    if os.path.exists(path) and not force and time.time() - os.path.getmtime(path) < 86400:
        with open(path) as f:
            return json.load(f)
    d = av(function='TREASURY_YIELD', interval='daily', maturity='3month')
    rates = {x['date']: float(x['value']) for x in d.get('data', []) if fnum(x.get('value')) is not None}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(rates, f)
    return rates


def load_meta(sym, out):
    """Unbereinigte Tageskurse, Splits, Dividenden, Quartalszahlen (gepuffert pro Tag)."""
    path = os.path.join(out, 'cache', sym + '.meta.json')
    if os.path.exists(path) and time.time() - os.path.getmtime(path) < 86400:
        with open(path) as f:
            return json.load(f)
    csv = av(function='TIME_SERIES_DAILY', symbol=sym, outputsize='full', datatype='csv')
    rows = [l.split(',') for l in csv.strip().splitlines()[1:]]
    daily = sorted([[r[0]] + [float(x) for x in r[1:6]] for r in rows if len(r) >= 6])
    sp = av(function='SPLITS', symbol=sym).get('data') or []
    splits = sorted([[s['effective_date'], float(s['split_factor'])] for s in sp
                     if fnum(s.get('split_factor'))])
    dv = av(function='DIVIDENDS', symbol=sym).get('data') or []
    divs = sorted([[x['ex_dividend_date'], float(x['amount'])] for x in dv
                   if fnum(x.get('amount')) and re.match(r'\d{4}-\d\d-\d\d', x.get('ex_dividend_date') or '')])
    earn = []
    try:
        e = av(function='EARNINGS', symbol=sym)
        for q in e.get('quarterlyEarnings') or []:
            if re.match(r'\d{4}-\d\d-\d\d', q.get('reportedDate') or ''):
                earn.append([q['reportedDate'], q.get('reportTime') or ''])
    except RuntimeError:
        pass   # ETFs haben keine Quartalszahlen
    meta = {'daily': daily, 'splits': splits, 'divs': divs, 'earn': sorted(earn)}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(meta, f)
    return meta


def build_days(meta, rates, divmeta):
    """Je Handelstag: Schlusskurs, Zins, Dividendenrendite (12 Monate), Dividende, Split, Quartalszahlen."""
    daily = meta['daily']
    dates = [r[0] for r in daily]
    div_at = {}
    for d, a in meta['divs']:
        div_at[d] = div_at.get(d, 0) + a
    split_at = {d: f for d, f in meta['splits']}
    # Quartalszahlen: erster Handelstag, dessen Schlusskurs die Zahlen enthält
    earn_at = set()
    import bisect
    for d, when in meta['earn']:
        i = bisect.bisect_left(dates, d)
        if i < len(dates) and dates[i] == d and 'post' in when.lower():
            i += 1
        if i < len(dates):
            earn_at.add(dates[i])
    # Dividendenrendite: Summe der Ex-Dividenden der letzten 365 Tage / Schlusskurs (Quelle ggf. Proxy-ETF)
    pdaily = divmeta['daily']
    pclose = {r[0]: r[4] for r in pdaily}
    pdivs = divmeta['divs']
    # Splits zwischen Ex-Tag und Stichtag: Dividende umrechnen, damit sie zum unbereinigten Kurs passt
    psplits = divmeta['splits']
    rd = sorted(rates)
    days = []
    lastr, ri = None, 0
    pc_last = None
    for row in daily:
        d = row[0]
        while ri < len(rd) and rd[ri] <= d:
            lastr = rates[rd[ri]]
            ri += 1
        t0 = (dt.date.fromisoformat(d) - dt.timedelta(days=365)).isoformat()
        s = 0.0
        for x, a in pdivs:
            if t0 < x <= d:
                f = 1.0
                for sd, sf in psplits:
                    if x < sd <= d:
                        f *= sf
                s += a / f
        pc = pclose.get(d, pc_last)
        pc_last = pc
        q = s / pc if pc else 0.0
        days.append({'d': d, 'open': row[1], 'high': row[2], 'low': row[3], 'close': row[4],
                     'volume': row[5], 'r': lastr, 'q': round(q, 6),
                     'div': div_at.get(d, ''), 'split': split_at.get(d, ''),
                     'earn': 1 if d in earn_at else ''})
    return days


# ---------------------------------------------------------------- Speichern
def part(d):
    return 'holdout' if d >= HOLDOUT_AB else 'train'


def day_path(out, sym, d):
    return os.path.join(out, part(d), sym, 'opt', d[:4], d + '.json.gz')


def write_file(path, data, holdout):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        os.chmod(path, 0o644)
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f:
        f.write(data)
    os.replace(tmp, path)
    if holdout:
        os.chmod(path, 0o444)


def ensure_lock(out):
    h = os.path.join(out, 'holdout')
    os.makedirs(h, exist_ok=True)
    p = os.path.join(h, 'GESPERRT')
    if not os.path.exists(p):
        with open(p, 'w') as f:
            f.write(f'Daten ab {HOLDOUT_AB}. Nicht für Entwicklung/Optimierung verwenden.\n'
                    'Laden nur über tools/av_load.js mit ausdrücklichem Holdout-Schalter.\n')


def write_daily(out, sym, days, meta):
    cols = ['date', 'open', 'high', 'low', 'close', 'volume', 'split', 'div', 'earn', 'r', 'q']
    for prt in ('train', 'holdout'):
        sel = [x for x in days if part(x['d']) == prt]
        if not sel:
            continue
        lines = [','.join(cols)]
        for x in sel:
            lines.append(','.join(str(x['d'] if c == 'date' else ('' if x[c] is None else x[c])) for c in cols))
        write_file(os.path.join(out, prt, sym, 'daily.csv'), ('\n'.join(lines) + '\n').encode(), prt == 'holdout')
        ev = {'splits': [s for s in meta['splits'] if part(s[0]) == prt],
              'dividends': [s for s in meta['divs'] if part(s[0]) == prt],
              'earnings': [s for s in meta['earn'] if part(s[0]) == prt]}
        write_file(os.path.join(out, prt, sym, 'events.json'), json.dumps(ev).encode(), prt == 'holdout')


def parity_forwards(rows, d0, r):
    """Europäische Optionen: Forward je Verfall aus C - P = e^(-rT) (F - K), Median der 5 Strikes mit |C-P| minimal."""
    q = {}
    for x in rows:
        K, exp = fnum(x.get('strike')), x.get('expiration') or ''
        bid, ask = fnum(x.get('bid')) or 0, fnum(x.get('ask')) or 0
        if K is None or bid <= 0 or ask < bid or not re.match(r'\d{4}-\d\d-\d\d', exp):
            continue
        q.setdefault(exp, {}).setdefault(K, {})[x.get('type')] = 0.5 * (bid + ask)
    F = {}
    for exp, ks in q.items():
        T = (dt.date.fromisoformat(exp) - d0).days / 365.0
        if T <= 0:
            continue
        pairs = sorted((abs(v['call'] - v['put']), K + math.exp(r * T) * (v['call'] - v['put']))
                       for K, v in ks.items() if 'call' in v and 'put' in v)[:5]
        if pairs:
            F[exp] = float(np.median([f for _, f in pairs]))
    return F


def process(sym, day, rows, european):
    d, S, r, q = day['d'], day['close'], (day['r'] or 0) / 100, day['q']
    d0 = dt.date.fromisoformat(d)
    fwd = {}
    if european:
        # Indexstand aus dem Forward des nächsten Verfalls mit mind. 5 Tagen (sonst des nächsten überhaupt)
        fwd = parity_forwards(rows, d0, r)
        if fwd:
            ex = sorted(fwd, key=lambda e: ((dt.date.fromisoformat(e) - d0).days < 5,
                                             (dt.date.fromisoformat(e) - d0).days))[0]
            T = (dt.date.fromisoformat(ex) - d0).days / 365.0
            S = round(fwd[ex] * math.exp(-(r - q) * T), 4)
    keep = []
    for x in rows:
        K = fnum(x.get('strike'))
        exp = x.get('expiration') or ''
        if K is None or not re.match(r'\d{4}-\d\d-\d\d', exp):
            continue
        dte = (dt.date.fromisoformat(exp) - d0).days
        if dte < 0 or dte > MAX_DTE or abs(K / S - 1) > STRIKE_BAND:
            continue
        cid = x.get('contractID') or ''
        std = 1 if cid[:-15] == ticker(sym, d) else 0
        keep.append((x, K, exp, dte, std))
    n = len(keep)
    out_rows = []
    if n:
        call = np.array([k[0].get('type') == 'call' for k in keep])
        Kv = np.array([k[1] for k in keep])
        T = np.array([k[3] for k in keep], float) / 365.0
        bid = np.array([fnum(k[0].get('bid')) or 0.0 for k in keep])
        ask = np.array([fnum(k[0].get('ask')) or 0.0 for k in keep])
        mid = 0.5 * (bid + ask)
        valid = (bid > 0) & (ask >= bid) & (T > 0)
        iv = np.full(n, np.nan)
        de = np.full(n, np.nan)
        if valid.any():
            ix = np.where(valid)[0]
            with np.errstate(all='ignore'):
                if european:
                    # Black-76 auf den Forward des Verfalls (bs_euro mit S=F, q=r); Delta auf den Indexstand
                    Fv = np.array([fwd.get(keep[j][2], S * math.exp((r - q) * T[j])) for j in ix])
                    a, b = implied(call[ix], Fv, Kv[ix], T[ix], r, r, mid[ix], True)
                    b = b * Fv / S
                else:
                    a, b = implied(call[ix], S, Kv[ix], T[ix], r, q, mid[ix], False)
            iv[ix], de[ix] = a, b
        for j, (x, K, exp, dte, std) in enumerate(keep):
            out_rows.append(['C' if call[j] else 'P', exp, K, fnum(x.get('bid')), fnum(x.get('ask')),
                             fnum(x.get('last')), int(fnum(x.get('volume')) or 0),
                             int(fnum(x.get('open_interest')) or 0),
                             None if math.isnan(iv[j]) else round(float(iv[j]), 5),
                             None if math.isnan(de[j]) else round(float(de[j]), 5),
                             fnum(x.get('implied_volatility')), fnum(x.get('delta')), std])
        out_rows.sort(key=lambda z: (z[1], z[2], z[0]))
    doc = {'format': 'optbt-av-1', 'symbol': sym, 'd': d, 'S': S, 'r': day['r'], 'q': q,
           'roh': len(rows), 'cols': OPT_COLS, 'rows': out_rows}
    if european:
        doc['S_quelle'] = 'Put-Call-Paritaet' if fwd else 'Ersatz (Proxy-Schlusskurs)'
        doc['F'] = {e: round(f, 4) for e, f in sorted(fwd.items())
                    if 0 <= (dt.date.fromisoformat(e) - d0).days <= MAX_DTE}
    return gzip.compress(json.dumps(doc, separators=(',', ':')).encode(), 6), n


# ---------------------------------------------------------------- Ablauf
def state_path(out, sym):
    return os.path.join(out, 'state', sym + '.json')


def load_state(out, sym):
    try:
        with open(state_path(out, sym)) as f:
            return json.load(f)
    except FileNotFoundError:
        return {'symbol': sym, 'leer': [], 'fehler': {}}


def save_state(out, sym, st):
    os.makedirs(os.path.join(out, 'state'), exist_ok=True)
    tmp = state_path(out, sym) + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(st, f, indent=1)
    os.replace(tmp, state_path(out, sym))


def has(sym, d):
    return len(options_day(sym, d)) > 0


def find_range(sym, dates):
    """Frühestes und letztes Datum mit Optionsdaten (binäre Suche über Handelstage)."""
    ds = [d for d in dates if d >= AV_START]
    if not ds:
        return None, None
    lo, hi = 0, len(ds) - 1
    if not has(sym, ds[hi]):
        # Ende suchen: letzter Tag mit Daten (falls Reihe vorher endet, z. B. XSP)
        a, b = 0, hi
        while a < b:
            m = (a + b + 1) // 2
            if has(sym, ds[m]):
                a = m
            else:
                b = m - 1
        # Nachbarn prüfen (einzelne Lücken), sonst a als Ende
        hi = a
        if not has(sym, ds[hi]):
            return None, None
    if has(sym, ds[0]):
        return ds[0], ds[hi]
    a, b = 0, hi
    while a < b:
        m = (a + b) // 2
        if has(sym, ds[m]):
            b = m
        else:
            a = m + 1
    return ds[a], ds[hi]


def run_symbol(sym, out, rates, bis, workers, nur_start=False, leer_neu=False):
    european = sym in EUROPEAN
    if european:
        # AV kennt den Index nicht als Tageskurs (TIME_SERIES_DAILY XSP ist ein anderes Papier):
        # Handelskalender, Zins und Dividendenrendite vom Proxy-ETF, Indexstand aus der Parität.
        meta = load_meta(DIV_PROXY[sym], out)
        meta = dict(meta, splits=[], divs=[], earn=[])
        divmeta = load_meta(DIV_PROXY[sym], out)
    else:
        meta = load_meta(sym, out)
        divmeta = load_meta(DIV_PROXY[sym], out) if sym in DIV_PROXY else meta
    if not meta['daily']:
        log(f'{sym}: keine Tageskurse – übersprungen')
        return
    days = [x for x in build_days(meta, rates, divmeta) if x['d'] <= bis]
    st = load_state(out, sym)
    if 'start' not in st or nur_start or st.get('ende_geprueft') != bis:
        a, e = find_range(sym, [x['d'] for x in days])
        st.update(start=a, ende=e, ende_geprueft=bis)
        save_state(out, sym, st)
    log(f'{sym}: Optionsdaten von {st["start"]} bis {st["ende"]} '
        f'(Kurse {days[0]["d"]} … {days[-1]["d"]}, {len(meta["splits"])} Splits, '
        f'{len(meta["divs"])} Dividenden, {len(meta["earn"])} Quartalszahlen)')
    if nur_start or not st['start']:
        return
    ensure_lock(out)
    if not european:
        write_daily(out, sym, days, meta)
    if leer_neu:
        st['leer'] = []
    leer = set(st['leer'])
    todo = [x for x in days if st['start'] <= x['d'] <= st['ende']
            and x['d'] not in leer and not os.path.exists(day_path(out, sym, x['d']))]
    log(f'{sym}: {len(todo)} Tage offen')
    t0, done, byt = time.time(), 0, 0

    # Abruf in Threads, Rechnung (IV) in Prozessen – sonst bremst das GIL auf ~1,5 Kerne
    pool = ProcessPoolExecutor(max(1, os.cpu_count() or 1))

    def job(day):
        body = options_day(sym, day['d'], raw=True)
        if not body:                       # Leerantworten sind manchmal vorübergehend: einmal nachfragen
            time.sleep(5)
            body = options_day(sym, day['d'], raw=True)
        if not body:
            return day['d'], None, 0, 0
        data, n, raw = pool.submit(process_raw, sym, day, body, european).result()
        return day['d'], data, n, raw

    with pool, ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(job, x): x for x in todo}
        for f in as_completed(futs):
            d = futs[f]['d']
            try:
                d, data, n, raw = f.result()
            except Exception as e:
                st['fehler'][d] = clean(e)[:200]
                log(f'{sym} {d}: Fehler {clean(e)[:200]}')
                continue
            if data is None:
                st['leer'].append(d)
            else:
                write_file(day_path(out, sym, d), data, part(d) == 'holdout')
                st['fehler'].pop(d, None)
                byt += len(data)
            done += 1
            if done % 50 == 0 or done == len(todo):
                save_state(out, sym, st)
                el = time.time() - t0
                log(f'{sym}: {done}/{len(todo)} Tage, {byt / 1e6:.1f} MB, '
                    f'{done / el * 60:.0f} Tage/min, Rest ~{(len(todo) - done) / max(done / el, 1e-9) / 60:.0f} min')
    save_state(out, sym, st)
    if european:
        write_daily_euro(out, sym, days)


def write_daily_euro(out, sym, days):
    """Tagesdatei für Indexoptionen: Indexstand aus den gespeicherten Tagen (Parität)."""
    for prt in ('train', 'holdout'):
        lines = ['date,close,r,q,quelle']
        for x in days:
            p = day_path(out, sym, x['d'])
            if part(x['d']) != prt or not os.path.exists(p):
                continue
            with gzip.open(p) as f:
                doc = json.load(f)
            lines.append(f"{x['d']},{doc['S']},{x['r']},{x['q']},{doc.get('S_quelle', '')}")
        if len(lines) > 1:
            write_file(os.path.join(out, prt, sym, 'daily.csv'), ('\n'.join(lines) + '\n').encode(),
                       prt == 'holdout')


def status(out):
    for prt in ('train', 'holdout'):
        base = os.path.join(out, prt)
        if not os.path.isdir(base):
            continue
        for sym in sorted(os.listdir(base)):
            p = os.path.join(base, sym)
            if not os.path.isdir(p):
                continue
            n, b = 0, 0
            for dp, _, fs in os.walk(p):
                for f in fs:
                    n += f.endswith('.json.gz')
                    b += os.path.getsize(os.path.join(dp, f))
            print(f'{prt:8} {sym:6} {n:5} Tage {b / 1e6:9.1f} MB')


def main():
    global LIM, LOG
    ap = argparse.ArgumentParser(description='Alpha-Vantage-Optionsdaten laden (fortsetzbar).')
    ap.add_argument('symbols', nargs='*')
    ap.add_argument('--out', default=os.path.join(ROOT, 'av-data'))
    ap.add_argument('--rpm', type=float, default=70, help='Abrufe pro Minute (Premium-Stufe beachten)')
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--bis', default=dt.date.today().isoformat())
    ap.add_argument('--nur-start', action='store_true', help='nur Datenbereich ermitteln')
    ap.add_argument('--status', action='store_true')
    ap.add_argument('--leer-neu', action='store_true', help='als leer gemerkte Tage erneut abfragen')
    a = ap.parse_args()
    if a.status:
        return status(a.out)
    os.makedirs(os.path.join(a.out, 'log'), exist_ok=True)
    LOG = os.path.join(a.out, 'log', 'fetch.log')
    LIM = Limiter(a.rpm)
    rates = load_rates(a.out)
    for sym in a.symbols:
        try:
            run_symbol(sym.upper(), a.out, rates, a.bis, a.workers, a.nur_start, a.leer_neu)
        except Exception as e:
            log(f'{sym}: Abbruch – {clean(e)}')


if __name__ == '__main__':
    main()
