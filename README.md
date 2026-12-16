# Backtesting

## Optionen-Backtest für das iPhone (`docs/`)

Web-App (PWA) zum Backtesten von Optionsstrategien. Sie läuft in Safari auf dem iPhone, lässt sich zum Home-Bildschirm hinzufügen und funktioniert danach auch offline. Es braucht weder Xcode noch den App Store.

**Funktionen**
- Echte Daten von DoltHub ab 2019 für SPY, DIA, XLK, XLF, XLE, AAPL, NVDA und KO: Tageskurse, implizite Volatilität, Optionsketten mit Bid/Ask, Dividenden, Termine der Quartalszahlen und echte US-Zinsen. Wahlweise Backtest zu echten Optionskursen; Kaufen & Halten inkl. Dividenden; Filter „keine Position über Quartalszahlen“. Aktiensplits sind bereinigt. Aktualisieren/erweitern: `python3 tools/dolthub_fetch.py SPY DIA AAPL`
- Kursdaten außerdem: Demo-Simulation, CSV-Import (z. B. Yahoo-Finance-Export, auch deutsches Format mit `;`) oder online über Twelve Data / Alpha Vantage (eigener API-Schlüssel)
- Vorlagen: Cash-Secured Put, Covered Call, Bull-Put-/Bear-Call-Spread, Iron Condor, Short Strangle, Long Straddle, Long Call/Put sowie eigene Strategien mit beliebig vielen Beinen
- Strike-Wahl per Delta, % zum Kurs oder Abstand zu einem anderen Bein
- Auszahlungsprofil mit Prämie, max. Gewinn/Verlust, Breakeven und Kapitalbedarf
- Ausstiegsregeln: Gewinnziel, Stop-Loss (jeweils in % der Prämie), Schließen bei DTE, Verfall
- Mehrere gleichzeitige Positionen, Mindestabstand zwischen Einstiegen, IV-Rang-Filter
- Positionsgröße fest oder in % vom Kapital, Einstieg nur bei ausreichendem Kapital
- Kosten: Gebühr je Kontrakt, Slippage, Strike-Raster, Zins auf freies Kapital
- Ergebnis: Kapitalkurve gegen Kaufen & Halten, Drawdown, CAGR, Sharpe, Calmar, Trefferquote, Profit-Faktor, Jahresrenditen, Trade-Liste
- Vergleich: ein Ergebnis merken und gegen die nächste Variante stellen
- Austausch mit einem Strategie-Chat: Einstellungen als JSON kopieren/einfügen, Ergebnis als Text kopieren

**Modell:** Mit echten Daten können Ein- und Ausstiege zu echten Bid/Ask-Kursen erfolgen (an Tagen mit Optionskette). Sonst werden Optionspreise mit Black-Scholes berechnet. Die implizite Volatilität wird aus der historischen Volatilität geschätzt (`IV = HV × Faktor + Aufschlag`, optional mit Skew) oder fest vorgegeben. Echte historische Optionspreise werden nicht verwendet. Margin, vorzeitige Ausübung und Dividendensprünge werden nicht abgebildet.

### Auf das iPhone bringen
1. Auf GitHub unter *Settings → Pages* als Quelle den Branch und den Ordner `/docs` wählen.
2. Die angezeigte Adresse (`https://<user>.github.io/<repo>/`) in Safari öffnen.
3. Teilen → „Zum Home-Bildschirm“.

Lokal testen: `cd docs && python3 -m http.server`, dann `http://localhost:8000` öffnen.

Strategien mit einem Chat entwickeln: siehe [CHAT-ANLEITUNG.md](CHAT-ANLEITUNG.md).

### Viele Varianten auf einmal (Kommandozeile)
`tools/bt.js` rechnet Testaufträge aus dem Strategie-Chat mit den echten Daten durch: ein Raster von Varianten über mehrere Symbole, dazu Teilzeiträume, Bid/Ask gegen Mitte, Nachbarn im Raster und Warnungen.
```
node tools/bt.js auftrag.json              # Testauftrag  → OPTBT-REPORT
node tools/bt.js --sym DIA einstellung.json # Einzellauf   → OPTBT-ERGEBNIS (wie in der App)
```
In Claude Code reicht es, „Testauftrag:“ und den JSON-Block einzufügen (siehe `CLAUDE.md`).

### Tests
```
node --test tests/*.test.js
```
