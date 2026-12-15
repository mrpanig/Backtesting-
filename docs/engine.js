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
    const today = new Date(); today.setUTCHours(0, 0, 0, 0);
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
    capital: 10000, units: 1,
    legs: [{ kind: 'P', side: -1, qty: 1, mode: 'delta', value: 0.3, ref: 1 }],
    dte: 45, expiryFriday: true, closeDte: 0, pt: 50, sl: 0,
    waitDays: 0, entryWeekday: -1,
    ivMode: 'hv', hvLookback: 20, ivMult: 1.1, ivAdd: 2, ivFixed: 20, skew: 0,
    r: 3, q: 0, commission: 0.65, slippage: 0.02, strikeStep: 0,
    startDate: '', endDate: '', cashInterest: true
  };

  function legIV(cfg, sigmaAtm, S, K) {
    if (!cfg.skew) return sigmaAtm;
    return Math.max(0.01, sigmaAtm * (1 + cfg.skew * Math.log(S / K)));
  }

  function backtest(data, userCfg) {
    const cfg = Object.assign({}, DEFAULTS, userCfg || {});
    const { dates, close } = data;
    if (!dates || dates.length < 2) throw new Error('Zu wenige Kursdaten.');
    if (!cfg.legs || !cfg.legs.length) throw new Error('Die Strategie hat keine Beine.');
    const r = cfg.r / 100, q = cfg.q / 100;
    const mult = 100 * cfg.units;

    const hv = rollingHV(close, cfg.hvLookback);
    const sigmaAt = (i) => {
      if (cfg.ivMode === 'fixed') return cfg.ivFixed / 100;
      const h = hv[i];
      if (!(h > 0)) return NaN;
      return Math.max(0.01, h * cfg.ivMult + cfg.ivAdd / 100);
    };

    const startMs = cfg.startDate ? Date.parse(cfg.startDate + 'T00:00:00Z') : -Infinity;
    const endMs = cfg.endDate ? Date.parse(cfg.endDate + 'T00:00:00Z') : Infinity;
    let i0 = 0; while (i0 < dates.length && dates[i0] < startMs) i0++;
    let i1 = dates.length - 1; while (i1 >= 0 && dates[i1] > endMs) i1--;
    if (cfg.ivMode !== 'fixed') i0 = Math.max(i0, cfg.hvLookback);
    if (i1 - i0 < 2) throw new Error('Zeitraum zu kurz (nach Abzug der Volatilitäts-Vorlaufzeit).');

    let cash = cfg.capital;
    let pos = null;
    let nextEntry = i0;
    let totalFees = 0;
    const equity = [], bench = [], eqDates = [], trades = [];
    const S0 = close[i0];

    function markLegs(p, S, T, sigma) {
      let v = 0;
      for (const L of p.legs) {
        const px = L.kind === 'S' ? S : bs(L.kind, S, L.K, T, r, q, legIV(cfg, sigma, S, L.K)).price;
        L.last = px;
        v += L.side * L.qty * px * mult;
      }
      return v;
    }

    function openPosition(i) {
      const S = close[i], t = dates[i], sigma = sigmaAt(i);
      if (!(sigma > 0)) return null;
      let exp = t + cfg.dte * DAY_MS;
      if (cfg.expiryFriday) exp = nextFriday(exp);
      if (exp <= t) exp = cfg.expiryFriday ? nextFriday(t + DAY_MS) : t + DAY_MS;
      const T = (exp - t) / DAY_MS / YEAR_DAYS;
      const step = cfg.strikeStep > 0 ? cfg.strikeStep : autoStrikeStep(S);
      const legs = [];
      for (let k = 0; k < cfg.legs.length; k++) {
        const d = cfg.legs[k];
        const L = { kind: d.kind, side: d.side, qty: d.qty, K: null };
        if (d.kind !== 'S') {
          let K;
          if (d.mode === 'delta') K = strikeForDelta(d.kind, S, T, r, q, sigma, Math.abs(d.value));
          else if (d.mode === 'pct') K = S * (1 + d.value / 100);
          else {
            const ref = legs[(d.ref || 1) - 1];
            if (!ref || ref.K == null) throw new Error(`Bein ${k + 1}: Referenz-Bein ${d.ref} hat keinen Strike (muss eine Option weiter oben sein).`);
            K = ref.K + d.value;
          }
          K = Math.max(step, Math.round(K / step) * step);
          L.K = K;
        }
        legs.push(L);
      }
      const p = { legs, entryIdx: i, expiry: exp };
      markLegs(p, S, T, sigma);
      let cost = 0, fees = 0, optPrem = 0;
      for (const L of p.legs) {
        L.entry = L.last;
        if (L.kind === 'S') {
          cost += L.side * L.qty * L.last * mult;
        } else {
          const fill = Math.max(0, L.last + L.side * cfg.slippage);
          L.fill = fill;
          cost += L.side * L.qty * fill * mult;
          optPrem += L.side * L.qty * L.last * mult;
          fees += Math.abs(L.qty) * cfg.units * cfg.commission;
        }
      }
      p.entryValue = markLegs(p, S, T, sigma);
      p.entryCost = cost;
      p.entryFees = fees;
      p.basis = Math.abs(optPrem);
      p.netPremium = -optPrem; // >0 = Einnahme (Credit), <0 = Ausgabe (Debit)
      p.S = S;
      p.iv = sigma;
      return p;
    }

    function closePosition(i, reason) {
      const S = close[i], t = dates[i];
      const expired = reason === 'Verfall';
      const T = Math.max(0, (pos.expiry - t) / DAY_MS / YEAR_DAYS);
      markLegs(pos, S, expired ? 0 : T, sigmaAt(i) || pos.iv);
      let proceeds = 0, fees = 0;
      for (const L of pos.legs) {
        if (L.kind === 'S' || expired) {
          proceeds += L.side * L.qty * L.last * mult;
        } else {
          const fill = Math.max(0, L.last - L.side * cfg.slippage);
          proceeds += L.side * L.qty * fill * mult;
          fees += Math.abs(L.qty) * cfg.units * cfg.commission;
        }
      }
      cash += proceeds - fees;
      totalFees += fees;
      const pnl = proceeds - fees - pos.entryCost - pos.entryFees;
      trades.push({
        entry: fmtDate(dates[pos.entryIdx]), exit: fmtDate(t), expiry: fmtDate(pos.expiry),
        days: Math.round((t - dates[pos.entryIdx]) / DAY_MS),
        Sentry: pos.S, Sexit: S, iv: pos.iv,
        legs: pos.legs.map(L => ({ kind: L.kind, side: L.side, qty: L.qty, K: L.K, entry: L.entry, exit: L.last })),
        premium: pos.netPremium, pnl, reason,
        ret: pos.basis > 0 ? pnl / pos.basis : NaN
      });
      pos = null;
      if (cfg.waitDays > 0) {
        const until = t + cfg.waitDays * DAY_MS;
        let j = i; while (j <= i1 && dates[j] < until) j++;
        nextEntry = j;
      } else {
        nextEntry = i; // am selben Tag neu eröffnen erlaubt (Rollen)
      }
    }

    for (let i = i0; i <= i1; i++) {
      const S = close[i], t = dates[i];
      const isLast = i === i1;
      // Zins auf das Barguthaben seit dem letzten Handelstag
      if (cfg.cashInterest && i > i0 && cash > 0) cash *= Math.exp(r * (t - dates[i - 1]) / DAY_MS / YEAR_DAYS);

      if (pos) {
        const T = (pos.expiry - t) / DAY_MS / YEAR_DAYS;
        let reason = null;
        if (T <= 0) {
          reason = 'Verfall';
        } else {
          const val = markLegs(pos, S, T, sigmaAt(i) || pos.iv);
          const pnl = val - pos.entryValue;
          const dte = Math.round((pos.expiry - t) / DAY_MS);
          if (cfg.pt > 0 && pos.basis > 0 && pnl >= cfg.pt / 100 * pos.basis) reason = 'Gewinnziel';
          else if (cfg.sl > 0 && pos.basis > 0 && pnl <= -cfg.sl / 100 * pos.basis) reason = 'Stop-Loss';
          else if (cfg.closeDte > 0 && dte <= cfg.closeDte) reason = 'DTE-Ausstieg';
          else if (isLast) reason = 'Testende';
        }
        if (reason) closePosition(i, reason);
      }

      if (!pos && !isLast && i >= nextEntry) {
        const wd = new Date(t).getUTCDay();
        if (cfg.entryWeekday < 0 || wd === cfg.entryWeekday) {
          const p = openPosition(i);
          if (p) {
            pos = p;
            cash -= p.entryCost + p.entryFees;
            totalFees += p.entryFees;
          }
        }
      }

      let val = 0;
      if (pos) {
        const T = Math.max(0, (pos.expiry - t) / DAY_MS / YEAR_DAYS);
        val = markLegs(pos, S, T, sigmaAt(i) || pos.iv);
      }
      equity.push(cash + val);
      bench.push(cfg.capital * S / S0);
      eqDates.push(t);
    }

    return { cfg, dates: eqDates, equity, bench, trades, stats: computeStats(cfg.capital, eqDates, equity, bench, trades, totalFees) };
  }

  function seriesStats(capital, dates, eq) {
    const final = eq[eq.length - 1];
    const days = (dates[dates.length - 1] - dates[0]) / DAY_MS;
    const totalReturn = final / capital - 1;
    const cagr = final > 0 && days > 0 ? Math.pow(final / capital, 365.25 / days) - 1 : NaN;
    let peak = -Infinity, maxDD = 0;
    for (const v of eq) { if (v > peak) peak = v; if (peak > 0) maxDD = Math.max(maxDD, (peak - v) / peak); }
    const rets = [];
    for (let i = 1; i < eq.length; i++) if (eq[i - 1] > 0) rets.push(eq[i] / eq[i - 1] - 1);
    const m = rets.reduce((a, b) => a + b, 0) / (rets.length || 1);
    const sd = Math.sqrt(rets.reduce((a, b) => a + (b - m) * (b - m), 0) / Math.max(1, rets.length - 1));
    const sharpe = sd > 0 ? m / sd * Math.sqrt(252) : NaN;
    return { final, totalReturn, cagr, maxDD, sharpe };
  }

  function computeStats(capital, dates, eq, bench, trades, fees) {
    const s = seriesStats(capital, dates, eq);
    const b = seriesStats(capital, dates, bench);
    const wins = trades.filter(t => t.pnl > 0), losses = trades.filter(t => t.pnl <= 0);
    const gw = wins.reduce((a, t) => a + t.pnl, 0), gl = -losses.reduce((a, t) => a + t.pnl, 0);
    return Object.assign(s, {
      trades: trades.length,
      winRate: trades.length ? wins.length / trades.length : NaN,
      avgWin: wins.length ? gw / wins.length : NaN,
      avgLoss: losses.length ? -gl / losses.length : NaN,
      profitFactor: gl > 0 ? gw / gl : (gw > 0 ? Infinity : NaN),
      worstTrade: trades.length ? Math.min(...trades.map(t => t.pnl)) : NaN,
      avgDays: trades.length ? trades.reduce((a, t) => a + t.days, 0) / trades.length : NaN,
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
    if (di < 0) di = 0;
    if (ci < 0) ci = cols.length > 4 ? 4 : cols.length - 1;
    const rows = [];
    for (let k = 1; k < lines.length; k++) {
      const p = lines[k].split(sep);
      const t = parseDate(p[di] || '');
      const c = parseNum(p[ci] || '', decComma);
      if (isFinite(t) && c > 0) rows.push([t, c]);
    }
    if (rows.length < 3) throw new Error('Keine gültigen Datum/Kurs-Zeilen gefunden.');
    rows.sort((a, b) => a[0] - b[0]);
    const dates = [], close = [];
    for (const [t, c] of rows) {
      if (dates.length && dates[dates.length - 1] === t) { close[close.length - 1] = c; continue; }
      dates.push(t); close.push(c);
    }
    return { dates, close };
  }

  const api = { bs, normCdf, normInv, strikeForDelta, rollingHV, autoStrikeStep, backtest, demoData, parseCSV, parseDate, fmtDate, DEFAULTS, DAY_MS };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.OptEngine = api;
})(typeof window !== 'undefined' ? window : this);
