# Backtesting

## Optionen-Backtest für das iPhone (`docs/`)

Web-App (PWA) zum Backtesten von Optionsstrategien. Sie läuft in Safari auf dem iPhone, lässt sich zum Home-Bildschirm hinzufügen und funktioniert danach auch offline. Es braucht weder Xcode noch den App Store.

**Funktionen**
- Kursdaten: Demo-Simulation, CSV-Import (z. B. Yahoo-Finance-Export, auch deutsches Format mit `;`) oder online über Twelve Data / Alpha Vantage (eigener API-Schlüssel)
- Vorlagen: Cash-Secured Put, Covered Call, Bull-Put-/Bear-Call-Spread, Iron Condor, Short Strangle, Long Straddle, Long Call/Put sowie eigene Strategien mit beliebig vielen Beinen
- Strike-Wahl per Delta, % zum Kurs oder Abstand zu einem anderen Bein
- Ausstiegsregeln: Gewinnziel, Stop-Loss (jeweils in % der Prämie), Schließen bei DTE, Verfall
- Kosten: Gebühr je Kontrakt, Slippage, Strike-Raster, Zins auf freies Kapital
- Ergebnis: Kapitalkurve gegen Kaufen & Halten, Drawdown, CAGR, Sharpe, Trefferquote, Profit-Faktor und Trade-Liste (als CSV kopierbar)

**Modell:** Optionspreise werden mit Black-Scholes berechnet. Die implizite Volatilität wird aus der historischen Volatilität geschätzt (`IV = HV × Faktor + Aufschlag`, optional mit Skew) oder fest vorgegeben. Echte historische Optionspreise werden nicht verwendet. Margin, vorzeitige Ausübung und Dividendensprünge werden nicht abgebildet.

### Auf das iPhone bringen
1. Auf GitHub unter *Settings → Pages* als Quelle den Branch und den Ordner `/docs` wählen.
2. Die angezeigte Adresse (`https://<user>.github.io/<repo>/`) in Safari öffnen.
3. Teilen → „Zum Home-Bildschirm“.

Lokal testen: `cd docs && python3 -m http.server`, dann `http://localhost:8000` öffnen.

Weiterentwickeln per Chat: siehe [CHAT-ANLEITUNG.md](CHAT-ANLEITUNG.md).

### Tests
```
node --test tests/*.test.js
```

## RSL-Strategie (`main.py`)
Älterer Python-Backtest einer RSL-Momentum-Strategie auf dem Nasdaq-100 (Alpha-Vantage-Daten).
