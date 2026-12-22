/*
 * Optionen-Backtest-Engine
 * Bewertet Optionen mit Black-Scholes. Die implizite Volatilität wird aus der
 * historischen Volatilität des Basiswerts geschätzt (oder fest vorgegeben),
 * da echte historische Optionsketten meist nur kostenpflichtig erhältlich sind.
 * Läuft im Browser (window.OptEngine) und in Node (module.exports).
 */
(function (root) {
  'use strict';

  const DAY_MS = 86400000;
  const YEAR_DAYS = 365;
  const YEAR_MS = 365.25 * DAY_MS;
  const SQRT2PI = Math.sqrt(2 * Math.PI);

  // ---------- Mathematik ----------
  function normPdf(x) { return Math.exp(-0.5 * x * x) / SQRT2PI; }

  // Normalverteilung, Fehler < 1e-14 (Hart / West 2009)
  function normCdf(x) {
    const z = Math.abs(x);
    let c;
    if (z > 37) {
      c = 0;
    } else {
      const e = Math.exp(-z * z / 2);
      if (z < 7.07106781186547) {
        let n = 3.52624965998911e-2 * z + 0.700383064443688;
        n = n * z + 6.37396220353165; n = n * z + 33.912866078383;
        n = n * z + 112.079291497871; n = n * z + 221.213596169931;
        n = n * z + 220.206867912376;
        let d = 8.83883476483184e-2 * z + 1.75566716318264;
        d = d * z + 16.064177579207; d = d * z + 86.7807322029461;
        d = d * z + 296.564248779674; d = d * z + 637.333633378831;
        d = d * z + 793.826512519948; d = d * z + 440.413735824752;
        c = e * n / d;
      } else {
        let f = z + 0.65; f = z + 4 / f; f = z + 3 / f; f = z + 2 / f; f = z + 1 / f;
        c = e / f / 2.506628274631;
      }
    }
    return x <= 0 ? c : 1 - c;
  }

  // Inverse Normalverteilung (Acklam), verfeinert mit einem Newton-Schritt
  function normInv(p) {
    if (p <= 0) return -Infinity;
    if (p >= 1) return Infinity;
    const a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00];
    const b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01];
    const c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00];
    const d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00];
    const pl = 0.02425;
    let x;
    if (p < pl) {
      const q = Math.sqrt(-2 * Math.log(p));
      x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
    } else if (p <= 1 - pl) {
      const q = p - 0.5, r = q * q;
      x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
    } else {
      const q = Math.sqrt(-2 * Math.log(1 - p));
      x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
    }
    const e = normCdf(x) - p;
    const u = e * SQRT2PI * Math.exp(x * x / 2);
    return x - u / (1 + x * u / 2);
  }

  // ---------- Black-Scholes ----------
  // type: 'C' oder 'P'; T in Jahren; r, q, sigma als Dezimalzahl
  function bs(type, S, K, T, r, q, sigma) {
    if (!(T > 0) || !(sigma > 0)) {
      if (type === 'C') return { price: Math.max(S - K, 0), delta: S > K ? 1 : 0 };
      return { price: Math.max(K - S, 0), delta: S < K ? -1 : 0 };
    }
    const sq = sigma * Math.sqrt(T);
    const d1 = (Math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / sq;
    const d2 = d1 - sq;
    const dq = Math.exp(-q * T), dr = Math.exp(-r * T);
    if (type === 'C') {
      return { price: S * dq * normCdf(d1) - K * dr * normCdf(d2), delta: dq * normCdf(d1) };
    }
    return { price: K * dr * normCdf(-d2) - S * dq * normCdf(-d1), delta: -dq * normCdf(-d1) };
  }

  // Strike, bei dem die Option das gewünschte |Delta| hat
  function strikeForDelta(type, S, T, r, q, sigma, absDelta) {
    const x = Math.min(0.999, Math.max(0.001, absDelta * Math.exp(q * T)));
    const d1 = type === 'C' ? normInv(x) : -normInv(x);
    return S * Math.exp(-(d1 * sigma * Math.sqrt(T) - (r - q + 0.5 * sigma * sigma) * T));
  }

  function autoStrikeStep(S) {
    if (S < 25) return 0.5;
    if (S < 200) return 1;
    return 5;
  }

  // ---------- Volatilität ----------
  // Annualisierte historische Volatilität aus den letzten n Log-Renditen bis einschließlich i
  function rollingHV(close, n) {
    const out = new Array(close.length).fill(NaN);
    if (n < 2) return out;
    const lr = new Array(close.length).fill(0);
    for (let i = 1; i < close.length; i++) lr[i] = Math.log(close[i] / close[i - 1]);
    let sum = 0, sum2 = 0;
    for (let i = 1; i < close.length; i++) {
      sum += lr[i]; sum2 += lr[i] * lr[i];
      if (i > n) { sum -= lr[i - n]; sum2 -= lr[i - n] * lr[i - n]; }
      if (i >= n) {
        const mean = sum / n;
        const v = Math.max(0, (sum2 - n * mean * mean) / (n - 1));
        out[i] = Math.sqrt(v * 252);
      }
    }
    return out;
  }

  // ---------- Hilfen ----------
  function nextFriday(ms) {
    const d = new Date(ms);
    const add = (5 - d.getUTCDay() + 7) % 7;
    return ms + add * DAY_MS;
  }
  function fmtDate(ms) { return new Date(ms).toISOString().slice(0, 10); }

  // Testdaten: geometrische Brownsche Bewegung mit Volatilitäts-Regimen, reproduzierbar per Seed
  function demoData(opts) {
    const o = Object.assign({ years: 8, start: 400, drift: 0.08, vol: 0.18, seed: 42 }, opts || {});
    let s = (o.seed >>> 0) || 1;
    const rnd = () => { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return s / 4294967296; };
    const gauss = () => { let u = 0; while (u === 0) u = rnd(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rnd()); };
    const dates = [], close = [];
    const today = o.end ? new Date(parseDate(String(o.end))) : new Date(); today.setUTCHours(0, 0, 0, 0); // o.end: festes Enddatum (Tests)
    let t = today.getTime() - Math.round(o.years * 365.25) * DAY_MS;
    let S = o.start, vol = o.vol;
    const dt = 1 / 252;
    while (t <= today.getTime()) {
      const wd = new Date(t).getUTCDay();
      if (wd !== 0 && wd !== 6) {
        // Volatilität kehrt zum Mittel zurück und springt gelegentlich (Krisen)
        vol += 3 * (o.vol - vol) * dt + 0.5 * vol * Math.sqrt(dt) * gauss();
        if (rnd() < 0.002) vol *= 1.8;
        vol = Math.min(1.5, Math.max(0.05, vol));
        S *= Math.exp((o.drift - 0.5 * vol * vol) * dt + vol * Math.sqrt(dt) * gauss());
        dates.push(t); close.push(Math.round(S * 100) / 100);
      }
      t += DAY_MS;
    }
    return { symbol: 'DEMO', dates, close };
  }

  // ---------- Backtest ----------
  const DEFAULTS = {
    capital: 100000, units: 1,
    legs: [{ kind: 'P', side: -1, qty: 1, mode: 'delta', value: 0.3, ref: 1 }],
    dte: 45, expiryFriday: true, closeDte: 0, pt: 50, sl: 0,
    waitDays: 0, entryWeekday: -1, maxPos: 1, entryGap: 0,
    ivrMin: 0, ivrMax: 100, ivrLookback: 252,
    ivMode: 'hv', hvLookback: 20, ivMult: 1.1, ivAdd: 2, ivFixed: 20, skew: 0,
    r: 3, q: 0, commission: 0.65, slippage: 0.02, strikeStep: 0,
    sizing: 'fixed', sizePct: 10, marginCheck: true,
    pricing: 'model', // 'model' = Black-Scholes, 'chain' = echte Optionskurse aus data.chain
    fill: 'bidask',   // bei echten Kursen: 'bidask' = zum Bid/Ask, 'mid' = zur Mitte ± Slippage
    startDate: '', endDate: '', cashInterest: true,
    rData: true,       // echte Tageszinsen aus data.rate (falls vorhanden) statt fester r
    divs: true,        // Dividenden aus data.div: Kaufen & Halten mit Dividenden, Aktien-Beine erhalten/zahlen sie, Modell-q aus 12 Monaten
    earnAvoid: false,  // keine Position über Quartalszahlen halten (data.earn)
    widthTol: -1,      // Breiten-Beine: erreichte Breite muss bis auf widthTol Punkte stimmen (-1 = beliebig, nächster Strike)
    maxLossPerTrade: 0, // max. Verlust je Trade in $ (Breite/Auszahlung zu Bid/Ask-Preisen + Gebühren); 0 = aus
    trendSma: 0        // Trendfilter: 0 = aus; N > 0 nur einsteigen, wenn Schluss > SMA(N); N < 0 nur, wenn Schluss < SMA(|N|)
  };

  function legIV(cfg, sigmaAtm, S, K) {
    if (!cfg.skew) return sigmaAtm;
    return Math.max(0.01, sigmaAtm * (1 + cfg.skew * Math.log(S / K)));
  }
  function intrinsic(kind, x, K) { return kind === 'C' ? Math.max(x - K, 0) : Math.max(K - x, 0); }

  // Ergebnis je Einheit (100 Aktien) bei Verfall, wenn der Kurs bei x steht; L.entry = Einstiegspreis
  function payoffAt(legs, x, S) {
    let v = 0;
    for (const L of legs) v += L.side * L.qty * (L.kind === 'S' ? x - S : intrinsic(L.kind, x, L.K) - L.entry);
    return v * 100;
  }
  // Wertgrenzen der Optionsbeine einer Position je Aktie: ihr Wert liegt immer zwischen der schlechtesten und
  // der besten Auszahlung bei Verfall (z. B. Put-Spread: zwischen −Breite und 0). Gilt auch für amerikanische
  // Optionen, weil das Long-Bein jederzeit ausgeübt werden kann. null = keine Optionsbeine.
  function optBounds(legs) {
    const opts = legs.filter(L => L.kind !== 'S' && L.K != null);
    if (!opts.length) return null;
    const Ks = opts.map(L => L.K);
    const xs = [0, ...Ks, Math.max(...Ks) * 2 + 1];
    const vals = xs.map(x => opts.reduce((a, L) => a + L.side * L.qty * intrinsic(L.kind, x, L.K), 0));
    const slope = opts.reduce((a, L) => a + (L.kind === 'C' ? L.side * L.qty : 0), 0);
    return { lo: slope < 0 ? -Infinity : Math.min(...vals), hi: slope > 0 ? Infinity : Math.max(...vals) };
  }
  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

  // Netto-Anzahl Calls + Aktien: < 0 heißt unbegrenztes Risiko nach oben
  function upsideNet(legs) { return legs.reduce((a, L) => a + (L.kind !== 'P' ? L.side * L.qty : 0), 0); }

  // Geschätzter Kapitalbedarf je Einheit: maximaler Verlust bei Verfall.
  // Short Puts gelten als voll gedeckt (Cash-Secured); bei ungedeckten Calls wird ein Kursanstieg von 25 % angenommen (mind. 10 % des Kurses).
  function marginPerUnit(legs, S) {
    const up = upsideNet(legs);
    const top = up < 0 ? S * 1.25 : S * 3;
    const pts = [0, S, top];
    for (const L of legs) if (L.K != null && L.K < top) pts.push(L.K);
    let min = Infinity;
    for (const x of pts) min = Math.min(min, payoffAt(legs, x, S));
    let m = Math.max(0, -min);
    if (up < 0) m = Math.max(m, 0.1 * S * 100 * -up);
    return m;
  }

  function makeContext(data, userCfg) {
    const cfg = Object.assign({}, DEFAULTS, userCfg || {});
    const { dates, close } = data;
    if (!dates || dates.length < 2) throw new Error('Zu wenige Kursdaten.');
    if (!cfg.legs || !cfg.legs.length) throw new Error('Die Strategie hat keine Beine.');
    const r = cfg.r / 100, q = cfg.q / 100;
    let sig;
    if (cfg.ivMode === 'data') {
      if (!data.iv) throw new Error('Diese Kursdaten enthalten keine implizite Volatilität – IV-Modus „aus hist. Vola“ oder „fest“ wählen.');
      let last = NaN;
      sig = data.iv.map(v => (last = v > 0 ? v : last));
    } else {
      const hv = rollingHV(close, cfg.hvLookback);
      sig = close.map((_, i) => {
        if (cfg.ivMode === 'fixed') return cfg.ivFixed / 100;
        return hv[i] > 0 ? Math.max(0.01, hv[i] * cfg.ivMult + cfg.ivAdd / 100) : NaN;
      });
    }
    // Zins je Tag (dezimal): echte Zinsen, falls vorhanden, sonst fester Wert
    let lastR = r;
    const rr = dates.map((_, i) => {
      const v = cfg.rData && data.rate ? data.rate[i] : NaN;
      if (v >= 0) lastR = v / 100;
      return cfg.rData && data.rate ? lastR : r;
    });
    // Dividenden je Tag und Dividendenrendite (Summe der letzten 12 Monate / Kurs) für das Modell
    const div = cfg.divs && data.div ? data.div.map(v => v > 0 ? v : 0) : null;
    let qq;
    if (div) {
      qq = new Array(dates.length);
      let lo = 0, sum = 0;
      for (let i = 0; i < dates.length; i++) {
        sum += div[i];
        while (dates[lo] <= dates[i] - YEAR_MS) sum -= div[lo++];
        qq[i] = sum / close[i];
      }
      // erstes Jahr: Dividenden der ersten 12 Monate verwenden
      let k = 0; while (k < dates.length && dates[k] < dates[0] + YEAR_MS) k++;
      for (let i = 0; i < k; i++) qq[i] = qq[Math.min(k, dates.length - 1)] * close[Math.min(k, dates.length - 1)] / close[i];
    } else qq = dates.map(() => q);
    const earn = data.earn || null;
    const ctx = { cfg, dates, close, r, q, rr, qq, div, earn, sig, snapAt: null };
    if (cfg.pricing === 'chain') {
      if (!data.chain || !data.chain.length) throw new Error('Für echte Optionspreise werden Optionsketten benötigt (Datenquelle „DoltHub“).');
      ctx.snapAt = alignChain(dates, data.chain);
    }
    return ctx;
  }

  // Ketten-Schnappschüsse dem Handelstag zuordnen (letzter Handelstag am oder vor dem Schnappschuss-Datum)
  // Format eines Schnappschusses: { d: 'JJJJ-MM-TT', e: [[Verfall, [[K, cBid, cAsk, cIV, cDelta, pBid, pAsk, pIV, pDelta], …]], …] }
  function alignChain(dates, chain) {
    if (chain._aligned && chain._aligned.dates === dates) return chain._aligned.map;
    const map = new Array(dates.length).fill(null);
    let j = 0;
    const sorted = chain.slice().sort((a, b) => a.d < b.d ? -1 : 1);
    for (const sn of sorted) {
      const t = parseDate(sn.d);
      while (j + 1 < dates.length && dates[j + 1] <= t) j++;
      if (dates[j] > t || t - dates[j] > 4 * DAY_MS) continue;
      const exps = sn.e.map(([x, rows]) => ({ ms: parseDate(x), rows }));
      const q = new Map();
      for (const ex of exps) for (const row of ex.rows) q.set(ex.ms + '|' + row[0], row);
      map[j] = { d: sn.d, exps, q };
    }
    Object.defineProperty(chain, '_aligned', { value: { dates, map }, configurable: true });
    return map;
  }
  // IV für (Art, Strike, Verfall) aus der IV-Fläche eines Schnappschusses:
  // je Verfall linear im Strike (OTM-Seite bevorzugt, flach außerhalb), zwischen Verfällen linear in der Gesamtvarianz.
  // Liefert { iv, spread } oder null. spread = Bid/Ask-Spanne des nächstgelegenen Kurses.
  function surfaceQuote(snap, S, kind, K, expMs, t) {
    const T = (expMs - t) / DAY_MS / YEAR_DAYS;
    if (!(T > 0)) return null;
    const pts = [];
    let spread = null, bestDist = Infinity;
    for (const ex of snap.exps) {
      const Te = (ex.ms - t) / DAY_MS / YEAR_DAYS;
      if (!(Te > 0)) continue;
      const pref = K < S ? 7 : 3, alt = K < S ? 3 : 7; // Spalte der Put- bzw. Call-IV
      let xs = ex.rows.filter(r => r[pref] > 0).map(r => [r[0], r[pref]]);
      if (xs.length < 2) xs = ex.rows.filter(r => r[alt] > 0).map(r => [r[0], r[alt]]);
      if (!xs.length) continue;
      let iv;
      if (K <= xs[0][0]) iv = xs[0][1];
      else if (K >= xs[xs.length - 1][0]) iv = xs[xs.length - 1][1];
      else {
        let k = 1; while (xs[k][0] < K) k++;
        const [k0, v0] = xs[k - 1], [k1, v1] = xs[k];
        iv = v0 + (v1 - v0) * (K - k0) / (k1 - k0);
      }
      pts.push({ T: Te, w: iv * iv * Te });
      // Spread vom nächstgelegenen Kurs gleicher Art
      const o = kind === 'C' ? 1 : 5;
      for (const r of ex.rows) {
        if (r[o] == null || !(r[o + 1] > 0)) continue;
        const dist = Math.abs(Math.log(r[0] / K)) + Math.abs(Math.log(Te / T));
        if (dist < bestDist) { bestDist = dist; spread = r[o + 1] - r[o]; }
      }
    }
    if (!pts.length) return null;
    pts.sort((a, b) => a.T - b.T);
    let iv;
    if (T <= pts[0].T) iv = Math.sqrt(pts[0].w / pts[0].T);
    else if (T >= pts[pts.length - 1].T) { const l = pts[pts.length - 1]; iv = Math.sqrt(l.w / l.T); }
    else {
      let k = 1; while (pts[k].T < T) k++;
      const a = pts[k - 1], b = pts[k];
      iv = Math.sqrt(Math.max(1e-8, a.w + (b.w - a.w) * (T - a.T) / (b.T - a.T)) / T);
    }
    return { iv, spread: spread || 0 };
  }

  // Kurs einer Option aus einem Schnappschuss: { bid, ask, mid, iv, delta } oder null
  function quoteOf(row, kind) {
    if (!row) return null;
    const o = kind === 'C' ? 1 : 5;
    const bid = row[o], ask = row[o + 1];
    if (bid == null || ask == null || !(ask > 0) || ask < bid) return null;
    return { bid, ask, mid: (bid + ask) / 2, iv: row[o + 2], delta: row[o + 3] };
  }

  // Beine aus der echten Optionskette des Tages i wählen
  function buildLegsChain(ctx, i) {
    const { cfg, dates, close, sig } = ctx;
    const snap = ctx.snapAt[i];
    if (!snap) return null;
    const S = close[i], t = dates[i];
    // Verfall am nächsten an der Laufzeit (je Bein eigene Laufzeit möglich: Calendar/Diagonal)
    const pickExp = (target) => {
      let best = null;
      for (const ex of snap.exps) {
        const dte = (ex.ms - t) / DAY_MS;
        if (dte < 1) continue;
        const diff = Math.abs(dte - target);
        if (!best || diff < best.diff) best = { ex, diff };
      }
      return best && best.ex;
    };
    const ex0 = pickExp(cfg.dte);
    if (!ex0) return null;
    const legs = [];
    for (let k = 0; k < cfg.legs.length; k++) {
      const d = cfg.legs[k];
      const L = { kind: d.kind, side: d.side, qty: d.qty, K: null };
      if (d.kind === 'S') { L.entry = S; legs.push(L); continue; }
      const ex = d.dte > 0 ? pickExp(d.dte) : ex0;
      if (!ex) return null;
      L.exp = ex.ms;
      const cand = ex.rows.map(row => ({ K: row[0], qt: quoteOf(row, d.kind) })).filter(c => c.qt);
      if (!cand.length) return null;
      let pick;
      const nearest = (target, list) => list.reduce((a, c) => Math.abs(c.K - target) < Math.abs(a.K - target) ? c : a);
      if (d.mode === 'delta') {
        const wd = cand.filter(c => c.qt.delta != null);
        if (!wd.length) return null;
        pick = wd.reduce((a, c) => Math.abs(Math.abs(c.qt.delta) - Math.abs(d.value)) < Math.abs(Math.abs(a.qt.delta) - Math.abs(d.value)) ? c : a);
      } else if (d.mode === 'pct') {
        pick = nearest(S * (1 + d.value / 100), cand);
      } else {
        const ref = legs[(d.ref || 1) - 1];
        if (!ref || ref.K == null) throw new Error(`Bein ${k + 1}: Referenz-Bein ${d.ref} hat keinen Strike (muss eine Option weiter oben sein).`);
        pick = nearest(ref.K + d.value, cand);
        if (d.value !== 0 && pick.K === ref.K) {
          const beyond = cand.filter(c => d.value > 0 ? c.K > ref.K : c.K < ref.K);
          if (!beyond.length) return null;
          pick = nearest(ref.K + d.value, beyond);
        }
      }
      Object.assign(L, { K: pick.K, entry: pick.qt.mid, bid: pick.qt.bid, ask: pick.qt.ask, ivLast: pick.qt.iv > 0 ? pick.qt.iv : sig[i], spread: pick.qt.ask - pick.qt.bid });
      legs.push(L);
    }
    const ivs = legs.filter(L => L.ivLast > 0).map(L => L.ivLast);
    const sigma = sig[i] > 0 ? sig[i] : (ivs.length ? ivs.reduce((a, b) => a + b, 0) / ivs.length : NaN);
    const exps = legs.filter(L => L.exp != null).map(L => L.exp);
    const exp = exps.length ? Math.min(...exps) : ex0.ms; // Position endet mit dem kürzesten Bein
    return { legs, exp, T: (exp - t) / DAY_MS / YEAR_DAYS, S, sigma };
  }

  // Beine für einen Einstieg am Tag i bestimmen und bewerten (je Einheit)
  function buildLegs(ctx, i) {
    if (ctx.snapAt) return buildLegsChain(ctx, i);
    const { cfg, dates, close, sig } = ctx;
    const r = ctx.rr[i], q = ctx.qq[i];
    const S = close[i], t = dates[i], sigma = sig[i];
    if (!(sigma > 0)) return null;
    const expFor = (dte) => {
      let e = t + dte * DAY_MS;
      if (cfg.expiryFriday) e = nextFriday(e);
      if (e <= t) e = cfg.expiryFriday ? nextFriday(t + DAY_MS) : t + DAY_MS;
      return e;
    };
    const exp0 = expFor(cfg.dte);
    const step = cfg.strikeStep > 0 ? cfg.strikeStep : autoStrikeStep(S);
    const legs = [];
    for (let k = 0; k < cfg.legs.length; k++) {
      const d = cfg.legs[k];
      const L = { kind: d.kind, side: d.side, qty: d.qty, K: null };
      if (d.kind !== 'S') {
        L.exp = d.dte > 0 ? expFor(d.dte) : exp0;
        const T = (L.exp - t) / DAY_MS / YEAR_DAYS;
        let K;
        if (d.mode === 'delta') K = strikeForDelta(d.kind, S, T, r, q, sigma, Math.abs(d.value));
        else if (d.mode === 'pct') K = S * (1 + d.value / 100);
        else {
          const ref = legs[(d.ref || 1) - 1];
          if (!ref || ref.K == null) throw new Error(`Bein ${k + 1}: Referenz-Bein ${d.ref} hat keinen Strike (muss eine Option weiter oben sein).`);
          K = ref.K + d.value;
        }
        L.K = Math.max(step, Math.round(K / step) * step);
        L.entry = bs(d.kind, S, L.K, T, r, q, legIV(cfg, sigma, S, L.K)).price;
      } else {
        L.entry = S;
      }
      legs.push(L);
    }
    const exps = legs.filter(L => L.exp != null).map(L => L.exp);
    const exp = exps.length ? Math.min(...exps) : exp0;
    return { legs, exp, T: (exp - t) / DAY_MS / YEAR_DAYS, S, sigma };
  }

  // Auszahlungsprofil der Strategie am Tag i (Standard: letzter Kurstag)
  function preview(data, userCfg, idx) {
    const ctx = makeContext(data, userCfg);
    let i = idx == null ? ctx.close.length - 1 : idx;
    if (ctx.snapAt) while (i > 0 && !ctx.snapAt[i]) i--;
    else while (i > 0 && !(ctx.sig[i] > 0)) i--;
    const b = buildLegs(ctx, i);
    if (!b) throw new Error('Keine Volatilität verfügbar.');
    const { legs, S, T, sigma } = b;
    const { cfg } = ctx;
    const r = ctx.rr[i], q = ctx.qq[i];
    // Calendar/Diagonal: Auszahlung zum Verfall des kürzesten Beins, längere Beine mit ihrem Restwert (Black-Scholes)
    const later = legs.some(L => L.exp != null && L.exp > b.exp);
    const atExpiry = (x) => {
      if (!later) return payoffAt(legs, x, S);
      let v = 0;
      for (const L of legs) {
        if (L.kind === 'S') { v += L.side * L.qty * (x - S); continue; }
        const Tl = L.exp > b.exp ? (L.exp - b.exp) / DAY_MS / YEAR_DAYS : 0;
        v += L.side * L.qty * (bs(L.kind, x, L.K, Tl, r, q, L.ivLast || legIV(cfg, sigma, x, L.K)).price - L.entry);
      }
      return v * 100;
    };
    const Ks = legs.filter(L => L.K != null).map(L => L.K);
    const move = Math.max(0.1, 2.5 * sigma * Math.sqrt(T));
    const lo = Math.max(0, Math.min(S * (1 - move), ...Ks.map(k => k * 0.95)));
    const hi = Math.max(S * (1 + move), ...Ks.map(k => k * 1.05));
    const curve = [];
    const N = 120;
    let cost0 = 0;
    for (const L of legs) cost0 += L.side * L.qty * L.entry * 100;
    for (let k = 0; k <= N; k++) {
      const x = lo + (hi - lo) * k / N;
      let now = 0;
      for (const L of legs) {
        const Tl = L.exp != null ? (L.exp - ctx.dates[i]) / DAY_MS / YEAR_DAYS - T / 2 : T / 2;
        now += L.side * L.qty * (L.kind === 'S' ? x : bs(L.kind, x, L.K, Tl, r, q, L.ivLast || legIV(cfg, sigma, x, L.K)).price) * 100;
      }
      curve.push({ x, expiry: atExpiry(x), mid: now - cost0 });
    }
    // Breakevens auf feinem Raster
    const be = [];
    for (let k = 1; k < curve.length; k++) {
      const a = curve[k - 1], c = curve[k];
      if ((a.expiry < 0) !== (c.expiry < 0) && a.expiry !== c.expiry) be.push(a.x + (c.x - a.x) * (-a.expiry) / (c.expiry - a.expiry));
    }
    const up = upsideNet(legs);
    let maxP = -Infinity, maxL = Infinity;
    for (const x of [0, S * 10, ...Ks]) { const v = atExpiry(x); maxP = Math.max(maxP, v); maxL = Math.min(maxL, v); }
    if (later) for (const c of curve) { maxP = Math.max(maxP, c.expiry); maxL = Math.min(maxL, c.expiry); }
    const optPrem = legs.reduce((a, L) => a + (L.kind === 'S' ? 0 : L.side * L.qty * L.entry * 100), 0);
    return {
      date: fmtDate(ctx.dates[i]), S, T, real: !!ctx.snapAt, dte: Math.round(T * YEAR_DAYS), sigma, legs, curve, breakevens: be,
      premium: -optPrem, margin: marginPerUnit(legs, S),
      maxProfit: up > 0 ? Infinity : maxP, maxLoss: up < 0 ? -Infinity : maxL
    };
  }

  function backtest(data, userCfg) {
    const ctx = makeContext(data, userCfg);
    const { cfg, dates, close, rr, qq, div, sig } = ctx;
    const earn = cfg.earnAvoid ? ctx.earn : null;

    const startMs = cfg.startDate ? Date.parse(cfg.startDate + 'T00:00:00Z') : -Infinity;
    const endMs = cfg.endDate ? Date.parse(cfg.endDate + 'T00:00:00Z') : Infinity;
    let i0 = 0; while (i0 < dates.length && dates[i0] < startMs) i0++;
    let i1 = dates.length - 1; while (i1 >= 0 && dates[i1] > endMs) i1--;
    if (cfg.ivMode === 'hv') i0 = Math.max(i0, cfg.hvLookback);
    while (i0 < i1 && !(sig[i0] > 0)) i0++;
    if (ctx.snapAt) { let k = i0; while (k <= i1 && !ctx.snapAt[k]) k++; if (k > i1) throw new Error('Im gewählten Zeitraum gibt es keine Optionsketten.'); }
    if (i1 - i0 < 2) throw new Error('Zeitraum zu kurz (nach Abzug der Volatilitäts-Vorlaufzeit).');

    const chain = !!ctx.snapAt, bidask = chain && cfg.fill === 'bidask';
    const useIvr = cfg.ivMode !== 'fixed' && (cfg.ivrMin > 0 || cfg.ivrMax < 100);
    // IV-Rang: Lage der heutigen IV zwischen Minimum (0) und Maximum (100) der letzten ivrLookback Tage
    const ivRank = (i) => {
      const n = cfg.ivrLookback;
      let lo = Infinity, hi = -Infinity, c = 0;
      for (let j = Math.max(0, i - n + 1); j <= i; j++) if (sig[j] > 0) { lo = Math.min(lo, sig[j]); hi = Math.max(hi, sig[j]); c++; }
      if (c < Math.min(n, 60)) return NaN;
      return hi > lo ? (sig[i] - lo) / (hi - lo) * 100 : 50;
    };

    let cash = cfg.capital;
    const open = [];
    let nextEntry = i0, lastEntryT = -Infinity;
    let totalFees = 0, skippedMargin = 0, skippedIvr = 0, maxMarginPct = 0, posDays = 0;
    const equity = [], bench = [], eqDates = [], trades = [], ivr = [];
    const S0 = close[i0];
    let benchShares = cfg.capital / S0; // Kaufen & Halten, Dividenden werden zum Schlusskurs wieder angelegt

    // Bewertung zur Mitte: echte Kurse, wenn an diesem Tag ein Schnappschuss mit dem Strike existiert,
    // sonst Black-Scholes mit der zuletzt bekannten IV des Beins
    // T = Restlaufzeit der Position (kürzestes Bein); jedes Options-Bein wird mit seiner eigenen Restlaufzeit bewertet,
    // T = 0 heißt: Position wird bei Verfall abgerechnet (Beine, deren Verfall erreicht ist, zum inneren Wert)
    function mark(p, i, S, T, sigma) {
      let v = 0, vs = 0;
      for (const L of p.legs) {
        const exp = L.exp != null ? L.exp : p.expiry;
        const TL = Math.max(0, (exp - dates[i]) / DAY_MS / YEAR_DAYS);
        const snap = chain && TL > 0 ? ctx.snapAt[i] : null;
        if (L.kind === 'S') L.last = S;
        else if (chain) {
          const qt = snap ? quoteOf(snap.q.get(exp + '|' + L.K), L.kind) : null;
          L.q = qt; L.src = null;
          if (qt) { L.last = qt.mid; if (qt.iv > 0) L.ivLast = qt.iv; L.spread = qt.ask - qt.bid; L.src = 'quote'; }
          else {
            const sf = snap ? surfaceQuote(snap, S, L.kind, L.K, exp, dates[i]) : null;
            if (sf) { L.ivLast = sf.iv; L.spread = sf.spread; L.src = 'surface'; }
            L.last = bs(L.kind, S, L.K, TL, rr[i], qq[i], L.ivLast || sigma).price;
          }
        } else L.last = bs(L.kind, S, L.K, TL, rr[i], qq[i], legIV(cfg, sigma, S, L.K)).price;
        if (L.kind === 'S') vs += L.side * L.qty * L.last * 100 * p.units;
        else v += L.side * L.qty * L.last * 100 * p.units;
      }
      // Einzeln bewertete Beine (eigene IV/Spanne je Bein) dürfen zusammen nicht außerhalb der möglichen Werte liegen
      if (p.bounds) v = clamp(v, p.bounds.lo * 100 * p.units, p.bounds.hi * 100 * p.units);
      return vs + v;
    }
    const openFill = (L) => bidask ? (L.side > 0 ? L.ask : L.bid) : Math.max(0, L.entry + L.side * cfg.slippage);
    const closeFill = (L) => bidask
      ? (L.q ? (L.side > 0 ? L.q.bid : L.q.ask) : Math.max(0, L.last - L.side * (L.spread || 0) / 2))
      : Math.max(0, L.last - L.side * cfg.slippage);
    let quotedExits = 0, surfaceExits = 0, expiredExits = 0;
    const sigmaFor = (i, p) => sig[i] > 0 ? sig[i] : p.iv;
    const yearsLeft = (p, t) => Math.max(0, (p.expiry - t) / DAY_MS / YEAR_DAYS);

    // Nächster Quartalszahlen-Tag nach i (Index) oder Infinity
    const nextEarn = new Array(dates.length).fill(Infinity);
    if (earn) for (let i = dates.length - 2; i >= 0; i--) nextEarn[i] = earn[i + 1] ? i + 1 : nextEarn[i + 1];
    let skippedEarn = 0, divIncome = 0;
    let capitalOut = null; // { date, equity }: ab diesem Tag reichte das Kapital für keinen weiteren Einstieg
    let expiredLate = 0; // Verfall trotz closeDte > 0, weil erst am letzten Handelstag vor dem Verfall eingestiegen wurde

    let skippedWidth = 0, skippedQuote = 0, skippedMaxLoss = 0, skippedLegs = 0, skippedTrend = 0;
    // Trendfilter: gleitender Durchschnitt der Schlusskurse über |trendSma| Tage (NaN, solange zu wenige Tage)
    let trendSma = null;
    if (cfg.trendSma) {
      const n = Math.max(1, Math.round(Math.abs(cfg.trendSma)));
      trendSma = new Array(close.length).fill(NaN);
      let sum = 0;
      for (let k = 0; k < close.length; k++) {
        sum += close[k];
        if (k >= n) sum -= close[k - n];
        if (k >= n - 1) trendSma[k] = sum / n;
      }
    }
    function tryOpen(i, equityNow, marginUsed) {
      // Kapital reicht selbst ohne andere offene Positionen nicht: Beginn merken (ein späterer Einstieg hebt das auf)
      const noCapital = () => { if (!capitalOut) capitalOut = { date: fmtDate(dates[i]), equity: equityNow }; };
      if (equityNow <= 0) { skippedMargin++; noCapital(); return null; } // Kapital aufgebraucht: kein neuer Trade
      const b = buildLegs(ctx, i);
      if (!b) { if (!chain || ctx.snapAt[i]) skippedLegs++; return null; }
      // Breiten-Beine: erreichte Breite muss zum Ziel passen
      if (cfg.widthTol >= 0) {
        for (let k = 0; k < cfg.legs.length; k++) {
          const d = cfg.legs[k];
          if (d.kind === 'S' || d.mode !== 'width') continue;
          const ref = b.legs[(d.ref || 1) - 1];
          if (Math.abs(Math.abs(b.legs[k].K - ref.K) - Math.abs(d.value)) > cfg.widthTol + 1e-9) { skippedWidth++; return null; }
        }
      }
      if (earn && nextEarn[i] < Infinity) {
        // geplanter Ausstieg spätestens am Verfall bzw. bei closeDte – liegen Quartalszahlen davor, nicht einsteigen
        const plannedExit = b.exp - (cfg.closeDte > 0 ? cfg.closeDte * DAY_MS : 0);
        if (dates[nextEarn[i]] <= Math.max(plannedExit, dates[i] + DAY_MS)) { skippedEarn++; return null; }
      }
      // Ausführungspreise je Einheit prüfen
      // Grenzen aus der Verfallsauszahlung gelten nur, wenn alle Optionsbeine gleichzeitig verfallen
      const sameExp = new Set(b.legs.filter(L => L.exp != null).map(L => L.exp)).size <= 1;
      const bounds = sameExp ? optBounds(b.legs) : null;
      let fillCost = 0, midCost = 0, feesPerUnit = 0;
      const fillLegs = b.legs.map(L => {
        if (L.kind === 'S') return L;
        const fill = openFill(L);
        fillCost += L.side * L.qty * fill; midCost += L.side * L.qty * L.entry;
        feesPerUnit += Math.abs(L.qty) * cfg.commission;
        return Object.assign({}, L, { entry: fill });
      });
      if (bounds) {
        // Preis außerhalb der möglichen Werte (z. B. Credit-Spread nur gegen Zahlung) oder Credit zur Mitte, aber keiner zu Bid/Ask
        if (fillCost < bounds.lo - 1e-9 || fillCost > bounds.hi + 1e-9 || (midCost < 0 && fillCost >= 0)) { skippedQuote++; return null; }
      }
      // Echter max. Verlust je Einheit: Auszahlung bei Verfall zu Ausführungspreisen + Gebühren für Öffnen und Schließen
      const mpu = marginPerUnit(fillLegs, b.S) + 2 * feesPerUnit;
      let units = cfg.units;
      if (cfg.sizing === 'pct') {
        units = mpu > 0 ? Math.floor(equityNow * cfg.sizePct / 100 / mpu) : cfg.units;
        if (units < 1) { skippedMargin++; noCapital(); return null; }
      }
      const margin = mpu * units;
      if (cfg.maxLossPerTrade > 0 && margin > cfg.maxLossPerTrade + 1e-9) { skippedMaxLoss++; return null; }
      if (cfg.marginCheck && marginUsed + margin > equityNow) {
        skippedMargin++;
        if (margin > equityNow) noCapital(); else capitalOut = null;
        return null;
      }
      capitalOut = null;
      const p = { legs: b.legs, entryIdx: i, expiry: b.exp, units, margin, S: b.S, iv: b.sigma, bounds };
      let cost = 0, fees = 0, optPrem = 0, optFill = 0;
      for (const L of p.legs) {
        if (L.kind === 'S') cost += L.side * L.qty * L.entry * 100 * units;
        else {
          const f = openFill(L);
          cost += L.side * L.qty * f * 100 * units;
          optFill += L.side * L.qty * f * 100 * units;
          optPrem += L.side * L.qty * L.entry * 100 * units;
          fees += Math.abs(L.qty) * units * cfg.commission;
        }
      }
      p.entryValue = mark(p, i, b.S, b.T, b.sigma);
      p.entryCost = cost; p.entryFees = fees;
      p.basis = Math.abs(optPrem);
      p.netPremium = -optPrem; // >0 = Einnahme (Credit), <0 = Ausgabe (Debit), zur Mitte
      p.fillPremium = -optFill; // dasselbe zu Ausführungspreisen
      return p;
    }

    function closePos(p, i, reason) {
      const S = close[i], t = dates[i];
      const expired = reason === 'Verfall';
      mark(p, i, S, expired ? 0 : yearsLeft(p, t), sigmaFor(i, p));
      let proceeds = 0, optProceeds = 0, fees = 0;
      for (const L of p.legs) {
        if (L.kind === 'S') proceeds += L.side * L.qty * L.last * 100 * p.units;
        else if (expired && (L.exp == null || L.exp <= t)) optProceeds += L.side * L.qty * L.last * 100 * p.units;
        else { // vor Verfall oder längeres Bein eines Calendars: zum Marktpreis schließen
          optProceeds += L.side * L.qty * closeFill(L) * 100 * p.units;
          fees += Math.abs(L.qty) * p.units * cfg.commission;
        }
      }
      // Schließen kostet nie mehr (bringt nie mehr), als die Position wert sein kann – z. B. Put-Spread höchstens die Breite
      if (p.bounds) optProceeds = clamp(optProceeds, p.bounds.lo * 100 * p.units, p.bounds.hi * 100 * p.units);
      proceeds += optProceeds;
      cash += proceeds - fees;
      totalFees += fees;
      const pnl = proceeds - fees - p.entryCost - p.entryFees + (p.divs || 0);
      const opts = p.legs.filter(L => L.kind !== 'S');
      let real = false;
      const legDone = (L) => expired && (L.exp == null || L.exp <= t);
      if (chain) real = opts.every(L => legDone(L) || L.src === 'quote') ? 'quote' : opts.every(L => legDone(L) || L.src) ? 'surface' : false;
      if (real === 'quote') quotedExits++; else if (real === 'surface') surfaceExits++;
      if (expired) expiredExits++;
      if (expired && cfg.closeDte > 0 && dates[p.entryIdx + 1] >= p.expiry) expiredLate++;
      trades.push({
        entry: fmtDate(dates[p.entryIdx]), exit: fmtDate(t), expiry: fmtDate(p.expiry),
        days: Math.round((t - dates[p.entryIdx]) / DAY_MS),
        Sentry: p.S, Sexit: S, iv: p.iv, units: p.units, margin: p.margin,
        legs: p.legs.map(L => ({ kind: L.kind, side: L.side, qty: L.qty, K: L.K, entry: L.entry, exit: L.last, ...(L.exp != null && L.exp !== p.expiry ? { expiry: fmtDate(L.exp) } : {}) })),
        premium: p.netPremium, fillPremium: p.fillPremium, fees: p.entryFees + fees, maxLoss: p.margin, pnl, reason, real,
        ret: p.basis > 0 ? pnl / p.basis : NaN
      });
      if (cfg.waitDays > 0) {
        const until = t + cfg.waitDays * DAY_MS;
        let j = i; while (j <= i1 && dates[j] < until) j++;
        nextEntry = Math.max(nextEntry, j);
      }
    }

    for (let i = i0; i <= i1; i++) {
      const S = close[i], t = dates[i];
      const isLast = i === i1;
      if (cfg.cashInterest && i > i0 && cash > 0) cash *= Math.exp(rr[i - 1] * (t - dates[i - 1]) / DAY_MS / YEAR_DAYS);
      // Dividende am Ex-Tag: Aktien-Beine von Positionen, die vor heute eröffnet wurden
      if (div && div[i] > 0) {
        for (const p of open) {
          if (p.entryIdx >= i) continue;
          let d = 0;
          for (const L of p.legs) if (L.kind === 'S') d += L.side * L.qty * 100 * p.units * div[i];
          if (d) { cash += d; p.divs = (p.divs || 0) + d; divIncome += d; }
        }
      }
      const earnTomorrow = earn && i + 1 <= i1 && earn[i + 1];

      // Ausstiege prüfen
      for (let k = open.length - 1; k >= 0; k--) {
        const p = open[k];
        let reason = null;
        // closeDte zählt Kalendertage; liegt der Verfall hinter einem Wochenende oder Feiertag, wird trotzdem spätestens
        // am letzten Handelstag davor geschlossen (Montagsverfall → Freitag), notfalls ohne Kette zum geschätzten Preis
        const lastBefore = cfg.closeDte > 0 && i + 1 < dates.length && dates[i + 1] >= p.expiry;
        if (p.expiry <= t) reason = 'Verfall';
        else if (earnTomorrow) reason = 'Quartalszahlen';
        else if (chain && !ctx.snapAt[i] && !isLast && !lastBefore) continue; // echte Kurse: Ausstiege nur an Tagen mit Optionskette
        else {
          const pnl = mark(p, i, S, yearsLeft(p, t), sigmaFor(i, p)) - p.entryValue;
          const dte = Math.round((p.expiry - t) / DAY_MS);
          if (cfg.pt > 0 && p.basis > 0 && pnl >= cfg.pt / 100 * p.basis) reason = 'Gewinnziel';
          else if (cfg.sl > 0 && p.basis > 0 && pnl <= -cfg.sl / 100 * p.basis) reason = 'Stop-Loss';
          else if (cfg.closeDte > 0 && (dte <= cfg.closeDte || lastBefore)) reason = 'DTE-Ausstieg';
          else if (isLast) reason = 'Testende';
        }
        if (reason) { closePos(p, i, reason); open.splice(k, 1); }
      }

      // Einstieg prüfen (höchstens einer pro Tag)
      const rank = useIvr ? ivRank(i) : NaN;
      ivr.push(rank);
      if (!isLast && open.length < cfg.maxPos && i >= nextEntry &&
          (cfg.entryGap <= 0 || t >= lastEntryT + cfg.entryGap * DAY_MS) &&
          (cfg.entryWeekday < 0 || new Date(t).getUTCDay() === cfg.entryWeekday)) {
        if (useIvr && !(rank >= cfg.ivrMin && rank <= cfg.ivrMax)) skippedIvr++;
        else if (trendSma && !(cfg.trendSma > 0 ? S > trendSma[i] : S < trendSma[i])) skippedTrend++;
        else {
          let val = 0, mUsed = 0;
          for (const p of open) { val += mark(p, i, S, yearsLeft(p, t), sigmaFor(i, p)); mUsed += p.margin; }
          const p = tryOpen(i, cash + val, mUsed);
          if (p) {
            open.push(p);
            cash -= p.entryCost + p.entryFees;
            totalFees += p.entryFees;
            lastEntryT = t;
          }
        }
      }

      let val = 0, mUsed = 0;
      for (const p of open) { val += mark(p, i, S, yearsLeft(p, t), sigmaFor(i, p)); mUsed += p.margin; }
      const eq = cash + val;
      if (eq > 0) maxMarginPct = Math.max(maxMarginPct, mUsed / eq);
      posDays += open.length;
      equity.push(eq);
      if (div && div[i] > 0 && i > i0) benchShares += benchShares * div[i] / S;
      bench.push(benchShares * S);
      eqDates.push(t);
    }

    // risikoloser Tagesertrag für die Sharpe-Kennzahl (echter bzw. fester Zins)
    const rf = eqDates.map((t, k) => k ? Math.exp(rr[i0 + k - 1] * (t - eqDates[k - 1]) / DAY_MS / YEAR_DAYS) - 1 : 0);
    const stats = computeStats(cfg.capital, eqDates, equity, bench, trades, totalFees, rf);
    Object.assign(stats, {
      skippedWidth, skippedQuote, skippedMaxLoss, skippedLegs, skippedTrend, expiredExits, expiredLate, capitalOut,
      avgFillPremium: trades.length ? trades.reduce((a, t) => a + t.fillPremium, 0) / trades.length : NaN,
      avgFees: trades.length ? trades.reduce((a, t) => a + t.fees, 0) / trades.length : NaN
    });
    Object.assign(stats, { skippedMargin, skippedIvr, skippedEarn, divIncome, benchDivs: !!div, ratesReal: !!(cfg.rData && data.rate), maxMarginPct, avgOpen: posDays / equity.length, chain, quotedExits, surfaceExits });
    return { cfg, dates: eqDates, equity, bench, trades, ivr, stats };
  }

  // rf[i] = risikoloser Ertrag von Tag i-1 bis i (dezimal); Sharpe = Überrendite über diesem Zins
  function seriesStats(capital, dates, eq, rf) {
    const final = eq[eq.length - 1];
    const days = (dates[dates.length - 1] - dates[0]) / DAY_MS;
    const totalReturn = final / capital - 1;
    const cagr = final > 0 && days > 0 ? Math.pow(final / capital, 365.25 / days) - 1 : NaN;
    let peak = -Infinity, maxDD = 0;
    for (const v of eq) { if (v > peak) peak = v; if (peak > 0) maxDD = Math.max(maxDD, Math.min(1, (peak - v) / peak)); } // max. 100 % (Totalverlust)
    const rets = [];
    for (let i = 1; i < eq.length; i++) if (eq[i - 1] > 0) rets.push(eq[i] / eq[i - 1] - 1 - (rf ? rf[i] : 0));
    const m = rets.reduce((a, b) => a + b, 0) / (rets.length || 1);
    const sd = Math.sqrt(rets.reduce((a, b) => a + (b - m) * (b - m), 0) / Math.max(1, rets.length - 1));
    const sharpe = sd > 0 ? m / sd * Math.sqrt(252) : NaN;
    const calmar = maxDD > 0 && isFinite(cagr) ? cagr / maxDD : NaN;
    // Jahresrenditen
    const years = [];
    let prev = capital;
    for (let i = 0; i < eq.length; i++) {
      const y = new Date(dates[i]).getUTCFullYear();
      const lastOfYear = i === eq.length - 1 || new Date(dates[i + 1]).getUTCFullYear() !== y;
      if (lastOfYear) { years.push({ year: y, ret: prev > 0 ? eq[i] / prev - 1 : NaN }); prev = eq[i]; }
    }
    return { final, totalReturn, cagr, maxDD, sharpe, calmar, years };
  }

  function computeStats(capital, dates, eq, bench, trades, fees, rf) {
    const s = seriesStats(capital, dates, eq, rf);
    const b = seriesStats(capital, dates, bench, rf);
    const wins = trades.filter(t => t.pnl > 0), losses = trades.filter(t => t.pnl <= 0);
    const gw = wins.reduce((a, t) => a + t.pnl, 0), gl = -losses.reduce((a, t) => a + t.pnl, 0);
    let streak = 0, maxStreak = 0;
    for (const t of trades) { streak = t.pnl <= 0 ? streak + 1 : 0; maxStreak = Math.max(maxStreak, streak); }
    const reasons = {};
    for (const t of trades) reasons[t.reason] = (reasons[t.reason] || 0) + 1;
    return Object.assign(s, {
      trades: trades.length,
      winRate: trades.length ? wins.length / trades.length : NaN,
      avgWin: wins.length ? gw / wins.length : NaN,
      avgLoss: losses.length ? -gl / losses.length : NaN,
      profitFactor: gl > 0 ? gw / gl : (gw > 0 ? Infinity : NaN),
      worstTrade: trades.length ? Math.min(...trades.map(t => t.pnl)) : NaN,
      bestTrade: trades.length ? Math.max(...trades.map(t => t.pnl)) : NaN,
      avgDays: trades.length ? trades.reduce((a, t) => a + t.days, 0) / trades.length : NaN,
      lossStreak: maxStreak, reasons,
      fees,
      bench: b
    });
  }

  // ---------- CSV ----------
  function parseDate(s) {
    s = s.trim().replace(/^"|"$/g, '');
    let m = s.match(/^(\d{4})-(\d{1,2})-(\d{1,2})/);
    if (m) return Date.UTC(+m[1], +m[2] - 1, +m[3]);
    m = s.match(/^(\d{1,2})\.(\d{1,2})\.(\d{4})/);
    if (m) return Date.UTC(+m[3], +m[2] - 1, +m[1]);
    m = s.match(/^(\d{1,2})\/(\d{1,2})\/(\d{4})/);
    if (m) return Date.UTC(+m[3], +m[1] - 1, +m[2]); // US-Format MM/DD/YYYY
    m = s.match(/^(\d{4})(\d{2})(\d{2})$/);
    if (m) return Date.UTC(+m[1], +m[2] - 1, +m[3]);
    return NaN;
  }
  function parseNum(s, decComma) {
    s = s.trim().replace(/^"|"$/g, '').replace(/\s/g, '');
    if (decComma) s = s.replace(/\./g, '').replace(',', '.');
    else s = s.replace(/,/g, '');
    return parseFloat(s);
  }

  // Erkennt Spalten "Date/Datum" und "Adj Close/Close/Schluss"
  function parseCSV(text) {
    const lines = text.replace(/\r/g, '').split('\n').filter(l => l.trim());
    if (lines.length < 3) throw new Error('CSV enthält zu wenige Zeilen.');
    const head = lines[0];
    const sep = (head.match(/;/g) || []).length > (head.match(/,/g) || []).length ? ';' : (head.includes('\t') ? '\t' : ',');
    const decComma = sep === ';';
    const cols = head.split(sep).map(c => c.trim().replace(/^"|"$/g, '').toLowerCase());
    const find = (names) => { for (const n of names) { const i = cols.indexOf(n); if (i >= 0) return i; } return -1; };
    let di = find(['date', 'datum', 'time', 'timestamp', 'day']);
    let ci = find(['adj close', 'adj_close', 'adjclose', 'adjusted close', 'close', 'schluss', 'schlusskurs', 'zuletzt', 'price', 'kurs']);
    const vi = find(['iv', 'implied volatility', 'impl. vola', 'iv_current']);
    const dvi = find(['div', 'dividend', 'dividende', 'dividends']);
    const ei = find(['earn', 'earnings', 'quartalszahlen']);
    if (di < 0) di = 0;
    if (ci < 0) ci = cols.length > 4 ? 4 : cols.length - 1;
    const rows = [];
    for (let k = 1; k < lines.length; k++) {
      const p = lines[k].split(sep);
      const t = parseDate(p[di] || '');
      const c = parseNum(p[ci] || '', decComma);
      let v = vi >= 0 ? parseNum(p[vi] || '', decComma) : NaN;
      if (v > 3) v /= 100; // Prozentangabe
      const dv = dvi >= 0 ? parseNum(p[dvi] || '', decComma) : NaN;
      const er = ei >= 0 && /^\s*(1|true|x|ja)\s*$/i.test(p[ei] || '');
      if (isFinite(t) && c > 0) rows.push([t, c, v > 0 ? v : NaN, dv > 0 ? dv : 0, er]);
    }
    if (rows.length < 3) throw new Error('Keine gültigen Datum/Kurs-Zeilen gefunden.');
    rows.sort((a, b) => a[0] - b[0]);
    const dates = [], close = [], iv = [], div = [], earn = [];
    for (const [t, c, v, dv, er] of rows) {
      if (dates.length && dates[dates.length - 1] === t) { close[close.length - 1] = c; iv[iv.length - 1] = v; div[div.length - 1] = dv; earn[earn.length - 1] = er; continue; }
      dates.push(t); close.push(c); iv.push(v); div.push(dv); earn.push(er);
    }
    const out = { dates, close };
    if (iv.some(v => v > 0)) out.iv = iv;
    if (dvi >= 0 && div.some(v => v > 0)) out.div = div;
    if (ei >= 0 && earn.some(Boolean)) out.earn = earn;
    return out;
  }

  // Zinsreihe (CSV mit date,r in % p.a.) den Handelstagen von data zuordnen: data.rate[i] = letzter bekannter Zins
  function attachRates(data, text) {
    const rows = text.replace(/\r/g, '').split('\n').slice(1).map(l => l.split(','))
      .map(([d, v]) => [parseDate(d || ''), parseFloat(v)]).filter(([t, v]) => isFinite(t) && isFinite(v)).sort((a, b) => a[0] - b[0]);
    if (!rows.length) return data;
    let k = -1;
    data.rate = data.dates.map(t => { while (k + 1 < rows.length && rows[k + 1][0] <= t) k++; return k >= 0 ? rows[k][1] : rows[0][1]; });
    return data;
  }

  // ---------- Strategie-Vorlagen (gemeinsam für App und tools/bt.js) ----------
  const legP = (side, mode, value, ref) => ({ kind: 'P', side, qty: 1, mode, value, ref: ref || 1 });
  const legC = (side, mode, value, ref) => ({ kind: 'C', side, qty: 1, mode, value, ref: ref || 1 });
  const credit = { pt: 50, sl: 200, closeDte: 21 };
  const PRESETS = {
    csp: { name: 'Cash-Secured Put', legs: [legP(-1, 'delta', 0.3)], exit: credit },
    cc: { name: 'Covered Call', legs: [{ kind: 'S', side: 1, qty: 1 }, legC(-1, 'delta', 0.3)], exit: { pt: 0, sl: 0, closeDte: 0 } },
    bps: { name: 'Bull-Put-Spread', legs: [legP(-1, 'delta', 0.3), legP(1, 'width', -10, 1)], exit: credit },
    bcs: { name: 'Bear-Call-Spread', legs: [legC(-1, 'delta', 0.3), legC(1, 'width', 10, 1)], exit: credit },
    ic: { name: 'Iron Condor', legs: [legP(-1, 'delta', 0.16), legP(1, 'width', -10, 1), legC(-1, 'delta', 0.16), legC(1, 'width', 10, 3)], exit: credit },
    ss: { name: 'Short Strangle', legs: [legP(-1, 'delta', 0.16), legC(-1, 'delta', 0.16)], exit: credit },
    lstr: { name: 'Long Straddle', legs: [legC(1, 'pct', 0), legP(1, 'width', 0, 1)], exit: { pt: 50, sl: 40, closeDte: 14 } },
    lc: { name: 'Long Call', legs: [legC(1, 'delta', 0.5)], exit: { pt: 100, sl: 50, closeDte: 14 } },
    lp: { name: 'Long Put', legs: [legP(1, 'delta', 0.5)], exit: { pt: 100, sl: 50, closeDte: 14 } }
  };
  // Kurzbeschreibung der Beine, z. B. "−P +P"
  function describeLegs(legs) {
    return legs.map(L => (L.side > 0 ? '+' : '−') + (L.qty > 1 ? L.qty : '') + (L.kind === 'S' ? 'Aktie' : L.kind)).join(' ');
  }

  // Übersprungene Einstiege nach Grund (Anzahl Tage), für Ergebnistexte in App und tools/bt.js
  function skipReasons(s) {
    return [['Kapital', s.skippedMargin], ['IV-Rang', s.skippedIvr], ['Quartalszahlen', s.skippedEarn], ['Breite', s.skippedWidth],
      ['Kurs ungültig', s.skippedQuote], ['max. Verlust', s.skippedMaxLoss], ['keine passenden Strikes', s.skippedLegs], ['Trend', s.skippedTrend || 0]];
  }
  // Hinweise zu aufgebrauchtem Kapital und zu Verfällen trotz closeDte, für App und tools/bt.js (leer = nichts zu melden)
  function runNotes(s, cfg) {
    const out = [];
    if (s.capitalOut) out.push(`Kapital reicht ab ${s.capitalOut.date} nicht mehr für einen Einstieg (Stand ${s.capitalOut.equity.toFixed(2)})`);
    if (cfg.closeDte > 0 && s.expiredExits) {
      const other = s.expiredExits - s.expiredLate;
      out.push(`Verfall trotz closeDte ${cfg.closeDte}: ${s.expiredExits} Trades – Einstieg erst am letzten Handelstag vor dem Verfall ${s.expiredLate}` + (other ? `, Lücke in den Kursdaten ${other}` : ''));
    }
    return out;
  }
  // Ausstiege nach Bewertung: exakt notiert, Verfall, IV-Fläche, Modell
  function exitKinds(s) {
    return { exakt: s.quotedExits - s.expiredExits, Verfall: s.expiredExits, 'IV-Fläche': s.surfaceExits, Modell: s.trades - s.quotedExits - s.surfaceExits };
  }

  const api = { runNotes, skipReasons, exitKinds, bs, normCdf, normInv, strikeForDelta, rollingHV, autoStrikeStep, backtest, preview, marginPerUnit, optBounds, payoffAt, demoData, parseCSV, attachRates, parseDate, fmtDate, DEFAULTS, DAY_MS, PRESETS, describeLegs };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.OptEngine = api;
})(typeof window !== 'undefined' ? window : this);
