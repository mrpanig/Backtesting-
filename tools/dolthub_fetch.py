#!/usr/bin/env python3
"""
Lädt Kurse, implizite Volatilität und Optionsketten von DoltHub
(Datenbanken post-no-preference/stocks und post-no-preference/options)
und schreibt sie kompakt nach docs/data/ für den Optionen-Backtest.

Aufruf:  python3 tools/dolthub_fetch.py SPY DIA AAPL [--from 2019-01-01] [--to 2026-12-31]

Die DoltHub-API ist nur bei Abfragen für einzelne Tage schnell (Zeiträume laufen
in Timeouts, max. 1000 Zeilen je Abfrage). Deshalb wird Tag für Tag parallel geladen.
Bereits geladene Tage werden in tools/.cache/ zwischengespeichert, ein Abbruch ist also harmlos.

Aktiensplits (Tabelle stocks.split) werden rückwirkend bereinigt: Kurse, Strikes und
Optionspreise vor dem Split werden durch den Split-Faktor geteilt (IV und Delta bleiben).
"""
import argparse, datetime as dt, json, os, sys, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

API = 'https://www.dolthub.com/api/v1alpha1/post-no-preference/{db}/master?q={q}'
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, 'tools', '.cache')
OUT = os.path.join(ROOT, 'docs', 'data')


def query(db, sql, tries=5):
    url = API.format(db=db, q=urllib.parse.quote(sql))
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'optbt-fetch'})
            with urllib.request.urlopen(req, timeout=90) as r:
                d = json.load(r)
            if d.get('query_execution_status') in ('Success', 'RowLimit'):
                if d['query_execution_status'] == 'RowLimit':
                    raise RuntimeError('Zeilenlimit erreicht: ' + sql)
                return d.get('rows') or []
            raise RuntimeError(d.get('query_execution_message', 'Fehler'))
        except RuntimeError as e:
            if 'Zeilenlimit' in str(e):
                raise
            err = e
        except Exception as e:  # Netzwerk
            err = e
        time.sleep(2 * (k + 1))
    raise RuntimeError(f'{db}: {sql[:80]} … {err}')


def cached(name, fn):
    path = os.path.join(CACHE, name + '.json')
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    rows = fn()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(rows, f)
    return rows


def day_job(day, syms):
    ins = ','.join(f"'{s}'" for s in syms)
    prices = cached(f'px/{day}', lambda: query('stocks', f"SELECT act_symbol, close FROM ohlcv WHERE date='{day}' AND act_symbol IN ({ins})"))
    vols = cached(f'vol/{day}', lambda: query('options', f"SELECT act_symbol, iv_current, hv_current FROM volatility_history WHERE date='{day}' AND act_symbol IN ({ins})"))
    chains = {}
    for s in syms:
        if any(v['act_symbol'] == s for v in vols):
            chains[s] = cached(f'chain/{s}/{day}', lambda s=s: query('options',
                f"SELECT expiration, strike, call_put, bid, ask, vol, delta FROM option_chain WHERE date='{day}' AND act_symbol='{s}'"))
    return day, prices, vols, chains


def f2(x, f=1.0):
    return None if x is None else round(float(x) / f, 2 if f == 1 else 4)


def split_factor(splits, day):
    """Faktor, durch den ein Wert vom Tag `day` geteilt wird (alle Splits nach diesem Tag)."""
    f = 1.0
    for ex, to_f, for_f in splits:
        if day < ex:
            f *= to_f / for_f
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('symbols', nargs='+')
    ap.add_argument('--from', dest='start', default='2019-01-01')
    ap.add_argument('--to', dest='end', default=dt.date.today().isoformat())
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    syms = [s.upper() for s in a.symbols]

    d0, d1 = dt.date.fromisoformat(a.start), dt.date.fromisoformat(a.end)
    days = [(d0 + dt.timedelta(n)).isoformat() for n in range((d1 - d0).days + 1)]
    res = {}
    done = 0
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(day_job, d, syms) for d in days]
        for fu in as_completed(futs):
            day, p, v, c = fu.result()
            res[day] = (p, v, c)
            done += 1
            if done % 100 == 0 or done == len(days):
                print(f'{done}/{len(days)} Tage', flush=True)

    os.makedirs(OUT, exist_ok=True)
    index_path = os.path.join(OUT, 'index.json')
    index = json.load(open(index_path)) if os.path.exists(index_path) else []
    index = [e for e in index if e['symbol'] not in syms]

    for s in syms:
        rows, snaps = [], []
        splits = [(r['ex_date'], float(r['to_factor']), float(r['for_factor']))
                  for r in cached(f'split/{s}', lambda: query('stocks', f"SELECT ex_date, to_factor, for_factor FROM split WHERE act_symbol='{s}'"))
                  if a.start <= r['ex_date'] <= a.end and float(r['for_factor']) > 0]
        for ex, to_f, for_f in splits:
            print(f'{s}: Split {to_f:g}:{for_f:g} am {ex} – Werte davor werden bereinigt')
        # Volatilität gehört zum letzten Handelstag am oder vor dem Datum (Samstags-/Feiertagswerte = Schluss des Vortags)
        prices = [(day, next((float(r['close']) for r in res[day][0] if r['act_symbol'] == s), None)) for day in days]
        trading = [(d, px) for d, px in prices if px is not None]
        vol_at = {}
        k = -1
        for day in days:
            while k + 1 < len(trading) and trading[k + 1][0] <= day:
                k += 1
            vo = next((r for r in res[day][1] if r['act_symbol'] == s), None)
            if vo and k >= 0 and (dt.date.fromisoformat(day) - dt.date.fromisoformat(trading[k][0])).days <= 4:
                vol_at[trading[k][0]] = vo
        for day, px in trading:
            vo = vol_at.get(day)
            iv = float(vo['iv_current']) if vo and vo['iv_current'] else None
            hv = float(vo['hv_current']) if vo and vo['hv_current'] else None
            sf = split_factor(splits, day)
            pxs = f'{px:.2f}' if sf == 1 else f'{px / sf:.4f}'
            rows.append(f"{day},{pxs},{'' if iv is None else f'{iv:.4f}'},{'' if hv is None else f'{hv:.4f}'}")
        for day in days:
            p, v, c = res[day]
            px = next((float(r['close']) for r in p if r['act_symbol'] == s), None)
            ch = c.get(s) or []
            if ch:
                sf = split_factor(splits, day)
                if px is not None and sf != 1:
                    px = round(px / sf, 4)
                # je Verfall: [Strike, Call-Bid, Call-Ask, Call-IV, Call-Delta, Put-Bid, Put-Ask, Put-IV, Put-Delta]
                byexp = {}
                for r in ch:
                    k = round(float(r['strike']) / sf, 4)
                    e = byexp.setdefault(r['expiration'], {})
                    row = e.setdefault(k, [k, None, None, None, None, None, None, None, None])
                    o = 1 if r['call_put'] == 'Call' else 5
                    row[o:o + 4] = [f2(r['bid'], sf), f2(r['ask'], sf),
                                    None if r['vol'] is None else round(float(r['vol']), 4),
                                    None if r['delta'] is None else round(float(r['delta']), 4)]
                snaps.append({'d': day, 'S': px, 'e': [[x, sorted(byexp[x].values())] for x in sorted(byexp)]})
        if not rows:
            print(f'{s}: keine Kurse gefunden', file=sys.stderr)
            continue
        with open(os.path.join(OUT, f'{s}.csv'), 'w') as f:
            f.write('date,close,iv,hv\n' + '\n'.join(rows) + '\n')
        with open(os.path.join(OUT, f'{s}.chain.json'), 'w') as f:
            f.write('[\n' + ',\n'.join(json.dumps(x, separators=(',', ':')) for x in snaps) + '\n]\n')
        index.append({'symbol': s, 'from': rows[0][:10], 'to': rows[-1][:10], 'days': len(rows),
                      'snapshots': len(snaps), 'source': 'DoltHub post-no-preference/stocks + options'})
        print(f'{s}: {len(rows)} Kurstage, {len(snaps)} Ketten-Schnappschüsse')

    index.sort(key=lambda e: e['symbol'])
    with open(index_path, 'w') as f:
        json.dump(index, f, indent=1)


if __name__ == '__main__':
    main()
