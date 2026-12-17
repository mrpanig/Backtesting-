#!/usr/bin/env python3
"""
Sichert av-data/ in einem privaten Cloudflare-R2-Bucket (S3-API, nur Standardbibliothek)
und stellt es wieder her.

Zwei Zugangswege (nie Schlüssel ausgeben oder speichern):
  S3-API:          R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, R2_BUCKET (Umgebungsvariablen)
  Cloudflare-API:  --api [--konto ID] [--bucket NAME]; das Bearer-Token für api.cloudflare.com
                   setzt der Netzwerk-Proxy der Cloud-Umgebung ein (oder CF_API_TOKEN, falls gesetzt).
                   Ohne S3-Schlüssel wird automatisch dieser Weg genommen.

Aufruf:
  python3 tools/r2_sync.py hoch                 # alles Neue/Geänderte hochladen (Training + Holdout)
  python3 tools/r2_sync.py runter               # nur Training wiederherstellen
  python3 tools/r2_sync.py runter --holdout     # zusätzlich Holdout (ausdrücklich)
  python3 tools/r2_sync.py liste                # Objekte und Größen im Bucket

Ablage im Bucket (Präfix optbt-av/):
  train/SYM/opt-JJJJ.tar, train/SYM/daily.csv, train/SYM/events.json
  holdout/SYM/…  (dasselbe ab 2025-01-01; GESPERRT-Datei liegt mit)
  meta/state/*.json, meta/cache/*.json, meta/log/fetch.log
Die Jahres-Tars sind deterministisch (feste Zeiten/Rechte, sortiert); ein Objekt wird nur
hochgeladen, wenn sich sein MD5 gegenüber dem Bucket (ETag) geändert hat.
"""
import argparse, datetime as dt, hashlib, hmac, io, os, sys, tarfile, time
import urllib.parse, urllib.request, urllib.error
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PREFIX = 'optbt-av/'
ENV = ('R2_ACCOUNT_ID', 'R2_ACCESS_KEY_ID', 'R2_SECRET_ACCESS_KEY', 'R2_BUCKET')


def creds():
    miss = [k for k in ENV if not os.environ.get(k)]
    if miss:
        sys.exit('Fehler: Umgebungsvariablen fehlen: ' + ', '.join(miss))
    return {k: os.environ[k] for k in ENV}


def clean(s):
    s = str(s)
    for k in ('R2_ACCESS_KEY_ID', 'R2_SECRET_ACCESS_KEY'):
        v = os.environ.get(k)
        if v:
            s = s.replace(v, '***')
    return s


# ---------------------------------------------------------------- SigV4
def _uri(path):
    return urllib.parse.quote(path, safe='/-_.~')


def _canon_query(q):
    return '&'.join(f'{urllib.parse.quote(k, safe="-_.~")}={urllib.parse.quote(str(v), safe="-_.~")}'
                    for k, v in sorted(q.items()))


def sign(method, host, path, query, headers, payload_hash, key_id, secret, region, now, service='s3'):
    """Gibt die Header inkl. Authorization zurück (AWS Signature Version 4)."""
    amz = now.strftime('%Y%m%dT%H%M%SZ')
    day = now.strftime('%Y%m%d')
    h = {k.lower(): str(v).strip() for k, v in headers.items()}
    h['host'] = host
    h['x-amz-date'] = amz
    h['x-amz-content-sha256'] = payload_hash
    names = sorted(h)
    canon = '\n'.join([method, _uri(path), _canon_query(query),
                       ''.join(f'{n}:{h[n]}\n' for n in names), ';'.join(names), payload_hash])
    scope = f'{day}/{region}/{service}/aws4_request'
    sts = '\n'.join(['AWS4-HMAC-SHA256', amz, scope, hashlib.sha256(canon.encode()).hexdigest()])
    k = ('AWS4' + secret).encode()
    for part in (day, region, service, 'aws4_request'):
        k = hmac.new(k, part.encode(), hashlib.sha256).digest()
    sig = hmac.new(k, sts.encode(), hashlib.sha256).hexdigest()
    h['authorization'] = (f'AWS4-HMAC-SHA256 Credential={key_id}/{scope}, '
                          f'SignedHeaders={";".join(names)}, Signature={sig}')
    return h


class R2:
    def __init__(self, c):
        self.c = c
        self.host = f'{c["R2_ACCOUNT_ID"]}.r2.cloudflarestorage.com'

    def req(self, method, key='', query=None, body=b'', tries=5):
        query = query or {}
        path = f'/{self.c["R2_BUCKET"]}' + (f'/{key}' if key else '')
        err = None
        for n in range(tries):
            h = sign(method, self.host, path, query, {}, hashlib.sha256(body).hexdigest(),
                     self.c['R2_ACCESS_KEY_ID'], self.c['R2_SECRET_ACCESS_KEY'], 'auto',
                     dt.datetime.now(dt.timezone.utc))
            url = f'https://{self.host}{_uri(path)}' + (f'?{_canon_query(query)}' if query else '')
            r = urllib.request.Request(url, data=body if method == 'PUT' else None, method=method, headers=h)
            try:
                with urllib.request.urlopen(r, timeout=300) as resp:
                    return resp.status, dict(resp.headers), resp.read()
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    return 404, dict(e.headers), b''
                err = f'HTTP {e.code}: {e.read()[:300]!r}'
                if e.code < 500:
                    break
            except Exception as e:
                err = e
            time.sleep(2 * (n + 1))
        raise RuntimeError(clean(f'R2 {method} {key}: {err}'))

    def etag(self, key):
        st, h, _ = self.req('HEAD', key)
        return None if st == 404 else (h.get('ETag') or h.get('etag') or '').strip('"')

    def put(self, key, data):
        st, h, _ = self.req('PUT', key, body=data)
        et = (h.get('ETag') or h.get('etag') or '').strip('"')
        if et and et != hashlib.md5(data).hexdigest():
            raise RuntimeError(f'R2 PUT {key}: Prüfsumme stimmt nicht')

    def get(self, key):
        st, _, b = self.req('GET', key)
        if st == 404:
            raise RuntimeError(f'R2 GET {key}: nicht gefunden')
        return b

    def list(self, prefix):
        out, token = [], None
        while True:
            q = {'list-type': '2', 'prefix': prefix}
            if token:
                q['continuation-token'] = token
            _, _, b = self.req('GET', '', q)
            root = ET.fromstring(b)
            ns = root.tag.split('}')[0] + '}' if root.tag.startswith('{') else ''
            for c in root.findall(f'{ns}Contents'):
                out.append((c.find(f'{ns}Key').text, int(c.find(f'{ns}Size').text),
                            (c.find(f'{ns}ETag').text or '').strip('"')))
            if (root.findtext(f'{ns}IsTruncated') or '').lower() != 'true':
                return out
            token = root.findtext(f'{ns}NextContinuationToken')


class CFApi:
    """Gleiche Schnittstelle wie R2, aber über api.cloudflare.com (Bearer-Token)."""
    def __init__(self, konto, bucket):
        self.base = f'https://api.cloudflare.com/client/v4/accounts/{konto}/r2/buckets/{bucket}/objects'
        tok = os.environ.get('CF_API_TOKEN')
        self.h = {'Authorization': f'Bearer {tok}'} if tok else {}

    def req(self, method, key='', query=None, body=None, tries=5):
        url = self.base + (f'/{urllib.parse.quote(key, safe="/-_.~")}' if key else '')
        if query:
            url += '?' + urllib.parse.urlencode(query)
        err = None
        for n in range(tries):
            h = dict(self.h)
            if body is not None:
                h['Content-Type'] = 'application/octet-stream'
            r = urllib.request.Request(url, data=body, method=method, headers=h)
            try:
                with urllib.request.urlopen(r, timeout=600) as resp:
                    return resp.status, resp.read()
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    return 404, b''
                err = f'HTTP {e.code}: {e.read()[:300]!r}'
                if e.code < 500 and e.code != 429:
                    break
            except Exception as e:
                err = e
            time.sleep(3 * (n + 1))
        raise RuntimeError(clean(f'Cloudflare-API {method} {key}: {err}'))

    def put(self, key, data):
        _, b = self.req('PUT', key, body=data)
        import json
        et = (json.loads(b).get('result') or {}).get('etag', '')
        if et and et != hashlib.md5(data).hexdigest():
            raise RuntimeError(f'PUT {key}: Prüfsumme stimmt nicht')

    def get(self, key):
        st, b = self.req('GET', key)
        if st == 404:
            raise RuntimeError(f'GET {key}: nicht gefunden')
        return b

    def delete(self, key):
        self.req('DELETE', key)

    def list(self, prefix):
        import json
        out, cursor = [], None
        while True:
            q = {'prefix': prefix, 'per_page': 1000}
            if cursor:
                q['cursor'] = cursor
            _, b = self.req('GET', '', q)
            d = json.loads(b)
            for o in d.get('result') or []:
                out.append((o['key'], int(o['size']), o.get('etag', '')))
            info = d.get('result_info') or {}
            cursor = info.get('cursor')
            if not info.get('is_truncated') or not cursor:
                return out


# ---------------------------------------------------------------- Inhalte
def tar_dir(base, files):
    """Deterministisches Tar (gleiche Dateien ⇒ gleiche Bytes ⇒ gleicher MD5)."""
    bio = io.BytesIO()
    with tarfile.open(fileobj=bio, mode='w', format=tarfile.USTAR_FORMAT) as t:
        for f in sorted(files):
            p = os.path.join(base, f)
            ti = tarfile.TarInfo(f)
            ti.size = os.path.getsize(p)
            ti.mtime, ti.mode, ti.uid, ti.gid = 0, 0o644, 0, 0
            with open(p, 'rb') as fh:
                t.addfile(ti, fh)
    return bio.getvalue()


def local_objects(av):
    """(Schlüssel, Bytes-Erzeuger) für alles Hochzuladende."""
    for prt in ('train', 'holdout'):
        pd = os.path.join(av, prt)
        if not os.path.isdir(pd):
            continue
        if os.path.exists(os.path.join(pd, 'GESPERRT')):
            yield f'{prt}/GESPERRT', lambda p=os.path.join(pd, 'GESPERRT'): open(p, 'rb').read()
        for sym in sorted(os.listdir(pd)):
            sd = os.path.join(pd, sym)
            if not os.path.isdir(sd):
                continue
            for f in ('daily.csv', 'events.json'):
                if os.path.exists(os.path.join(sd, f)):
                    yield f'{prt}/{sym}/{f}', lambda p=os.path.join(sd, f): open(p, 'rb').read()
            od = os.path.join(sd, 'opt')
            for y in sorted(os.listdir(od)) if os.path.isdir(od) else []:
                yd = os.path.join(od, y)
                fs = [f for f in os.listdir(yd) if f.endswith('.json.gz')]
                if fs:
                    yield f'{prt}/{sym}/opt-{y}.tar', lambda yd=yd, fs=fs: tar_dir(yd, fs)
    for sub in ('state', 'cache', 'log'):
        d = os.path.join(av, sub)
        for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            if not f.endswith('.tmp'):
                yield f'meta/{sub}/{f}', lambda p=os.path.join(d, f): open(p, 'rb').read()


def hoch(r2, av):
    remote = {k[len(PREFIX):]: e for k, _, e in r2.list(PREFIX)}
    n = up = byt = 0
    for key, make in local_objects(av):
        data = make()
        n += 1
        if remote.get(key) == hashlib.md5(data).hexdigest():
            continue
        r2.put(PREFIX + key, data)
        up += 1
        byt += len(data)
        print(f'hoch {key} {len(data) / 1e6:.1f} MB', flush=True)
    print(f'Fertig: {up} von {n} Objekten hochgeladen ({byt / 1e6:.1f} MB), Rest unverändert.')


def runter(r2, av, holdout):
    objs = r2.list(PREFIX)
    n = 0
    for key, size, _ in objs:
        rel = key[len(PREFIX):]
        if rel.startswith('holdout/') and not holdout:
            continue
        data = r2.get(key)
        if rel.startswith('meta/'):
            dst = os.path.join(av, rel[len('meta/'):])
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            open(dst, 'wb').write(data)
        elif rel.endswith('.tar'):
            prt, sym, name = rel.split('/')
            yd = os.path.join(av, prt, sym, 'opt', name[4:8])
            os.makedirs(yd, exist_ok=True)
            with tarfile.open(fileobj=io.BytesIO(data)) as t:
                for m in t.getmembers():
                    if m.isfile() and '/' not in m.name and m.name.endswith('.json.gz'):
                        dst = os.path.join(yd, m.name)
                        open(dst, 'wb').write(t.extractfile(m).read())
                        if prt == 'holdout':
                            os.chmod(dst, 0o444)
        else:
            dst = os.path.join(av, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if os.path.exists(dst):
                os.chmod(dst, 0o644)
            open(dst, 'wb').write(data)
            if rel.startswith('holdout/') and not rel.endswith('GESPERRT'):
                os.chmod(dst, 0o444)
        n += 1
        print(f'runter {rel} {size / 1e6:.1f} MB', flush=True)
    print(f'Fertig: {n} Objekte' + ('' if holdout else ' (Holdout ausgelassen; mit --holdout laden)'))


def main():
    ap = argparse.ArgumentParser(description='av-data mit Cloudflare R2 abgleichen.')
    ap.add_argument('befehl', choices=['hoch', 'runter', 'liste'])
    ap.add_argument('--out', default=os.path.join(ROOT, 'av-data'))
    ap.add_argument('--holdout', action='store_true')
    ap.add_argument('--api', action='store_true', help='über api.cloudflare.com statt S3')
    ap.add_argument('--konto', default=os.environ.get('R2_ACCOUNT_ID'))
    ap.add_argument('--bucket', default=os.environ.get('R2_BUCKET', 'optbt-av'))
    a = ap.parse_args()
    s3 = all(os.environ.get(k) for k in ENV)
    if a.api or not s3:
        if not a.konto:
            sys.exit('Fehler: Konto-ID fehlt (--konto oder R2_ACCOUNT_ID).')
        r2 = CFApi(a.konto, a.bucket)
        print(f'Weg: Cloudflare-API, Bucket {a.bucket}')
    else:
        r2 = R2(creds())
        print('Weg: S3-API')
    try:
        if a.befehl == 'hoch':
            hoch(r2, a.out)
        elif a.befehl == 'runter':
            runter(r2, a.out, a.holdout)
        else:
            tot = 0
            for k, s, _ in r2.list(PREFIX):
                tot += s
                print(f'{s / 1e6:9.1f} MB  {k}')
            print(f'{tot / 1e9:.2f} GB gesamt')
    except RuntimeError as e:
        sys.exit('Fehler: ' + clean(e))


if __name__ == '__main__':
    main()
