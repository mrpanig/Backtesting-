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

### Tests und Diagnose
```
node --test tests/*.test.js
node tools/diag.js KO XLF        # Bull-Put-Spread: erste 20 Trades mit Bid/Ask, Strike-Abstände
node tools/diag2.js KO XLF       # erreichte Breiten, Ausstiegsarten, Ausreißer
node tools/regression.js         # Regressionstest Bull-Put-Spread (KO, XLF, Daten bis 2024)
```
Daten nur bis zu einem Stichtag splitbereinigt laden (z. B. XLE ohne den Split vom Dezember 2025):
`python3 tools/dolthub_fetch.py XLE --to 2024-12-31 --splits-bis 2024-12-31 --suffix=-U` → `XLE-U`.

### Alpha-Vantage-Rohdaten (außerhalb von Git)
```
AV_KEY=… python3 tools/av_fetch.py SPY QQQ --rpm 70   # fortsetzbar, Log in av-data/log/fetch.log
python3 tools/av_fetch.py --nur-start XSP              # nur Datenbereich ermitteln
python3 tools/av_fetch.py --status                     # Tage und Speicher je Symbol
node tools/av_load.js SPY 2020-03-16                   # Tag lesen; ab 2025 nur mit --holdout
node tools/bt.js --quelle av auftrag.json              # Testauftrag mit diesen Daten (bis 2024-12-31)
python3 tools/r2_sync.py hoch                          # av-data nach Cloudflare R2 sichern (nur Neues)
python3 tools/r2_sync.py runter [--holdout]            # wiederherstellen; Holdout nur ausdrücklich
```
R2-Zugang über die S3-Umgebungsvariablen `R2_ACCOUNT_ID`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`, `R2_BUCKET`;
fehlen die Schlüssel, geht `r2_sync.py` über `api.cloudflare.com` (`--api --konto ID`, Token setzt der Proxy der Cloud-Umgebung ein oder `CF_API_TOKEN`).
Optionsketten je Handelstag (Verfälle ≤ 90 Tage, Strikes ±25 %), unbereinigte Tageskurse mit Split-Spalte,
Dividenden, Quartalszahlen, 3-Monats-Zins. IV und Delta selbst berechnet (Bjerksund-Stensland 2002 aus der
Bid/Ask-Mitte; XSP europäisch mit Black-76 auf den Forward aus der Put-Call-Parität); die Alpha-Vantage-Werte
stehen nur als `av_iv`/`av_delta` daneben. Daten ab 2025-01-01 liegen getrennt in `av-data/holdout/`.

## Änderungsprotokoll

### 2026-12-22 – Schließen vor dem Verfall, ehrliche Stressfenster
- `closeDte` zählt weiter Kalendertage. Neu: Bei `closeDte` > 0 wird spätestens am letzten Handelstag vor dem Verfall geschlossen (Montagsverfall → Freitag, Feiertage beachtet; bei Calendars zählt das kürzeste Bein). Gibt es an diesem Tag keine Optionskette, wird zum geschätzten Preis geschlossen. `closeDte` 0 hält unverändert bis zum Verfall. Wird erst am letzten Handelstag vor dem Verfall eingestiegen, bleibt es beim Verfall.
- `tools/bt.js`: Stressfenster und Teilzeiträume ohne offene Position heißen „keine Trades“ statt 0,0 %. Neuer Abschnitt „Kapital aufgebraucht und Verfall trotz closeDte“: Datum, ab dem das Kapital für keinen Einstieg mehr reicht, sowie Anzahl und Grund der Verfälle. App und Einzellauf zeigen dieselben Hinweise.
- Betrifft Ergebnisse mit kleinem `closeDte` und Verfällen nach Wochenenden/Feiertagen (vor allem SPY-Montagsverfälle); frühere Berichte wurden nicht neu gerechnet.

### 2026-12-19 – Trendfilter, Calendar-Beine, erweiterter Bericht
- Neue Einstellung `trendSma` (Feld „Trendfilter SMA“): 0 = aus; N > 0 = nur Einstieg bei Schluss > SMA N, N < 0 = nur bei Schluss < SMA |N|. Gezählt als übersprungen „Trend“.
- Beine können eine eigene Laufzeit `dte` haben (Calendar/Diagonal, im Beine-Editor „Eigene Laufzeit Tage“). Ausstiegsregeln und Verfall beziehen sich auf das kürzeste Bein; verfallene Beine werden zum inneren Wert abgerechnet, längere zu Marktkursen (Kette oder Modell) geschlossen. Auszahlungsprofil bewertet längere Beine mit Restzeitwert. Bei gemischten Laufzeiten keine Begrenzung über `optBounds`, Kapitalbedarf nur geschätzt.
- `tools/bt.js`: Bericht für alle Varianten um „Kosten und Risiko je Variante“ ($ je Kontrakt: Kapital Median/Max, schlechtester Trade, Prämie Ausführung/Mitte, Gebühren, Gewinnziel mit Verlust; p.a. bei bidask und mid) und „Drawdown in Stressfenstern“ ergänzt; Teilzeiträume mit DD und Sharpe gegen Halten.
- Korrektur `tools/av_load.js`: Verfälle, die auf einen Samstag (Standard-Verfall vor 2015) oder einen Feiertag fallen, werden auf den letzten Handelstag davor gelegt (höchstens 3 Tage). Vorher rechnete die Engine erst am folgenden Montag ab. Betrifft Alpha-Vantage-Läufe vor 2015; frühere Berichte damit gegebenenfalls neu rechnen.
- Tests: Demo-Daten mit festem Enddatum (zwei datumsabhängig fehlschlagende Tests behoben); neue Tests für Trendfilter, Calendar und Aktien-Bein mit `sizing` pct.

### 2026-12-17 – Alpha-Vantage-Daten im Kommandozeilen-Tester
- `tools/bt.js` kennt die Quelle `av`: im Testauftrag `"quelle": "av"`, im Einzellauf `--quelle av`. `av_load.engineData()` setzt die Tagesdateien in das Engine-Format um: tägliche Ketten (nur Standardkontrakte, Verfälle bis knapp über der größten `dte`), eigene IV/Delta, Splits rückwirkend bereinigt wie bei DoltHub, Dividenden, Quartalszahlen, Zinsen; Tages-IV = ATM-IV um 30 Tage aus den eigenen Werten. Daten ab 2025-01-01 nur mit `--holdout` auf der Kommandozeile; Zeiträume oder `endDate` im Holdout ohne Schalter brechen ab. Kopfzeile und Hinweis nennen die Quelle und den Holdout-Status. App und Engine unverändert.
- Gegenprobe 2019-03 bis 2024 gegen DoltHub: Kaufen & Halten identisch (SPY, AAPL, NVDA, KO, XLF; Splits korrekt). Bei Ausführung zur Mitte nahezu gleiche Ergebnisse; zu Bid/Ask fällt Alpha Vantage bei KO und XLF schwächer aus, weil dort jeder Ausstieg zu echten Kursen erfolgt statt mit geschätztem Spread aus der wöchentlichen DoltHub-Kette.

### 2026-12-16 – Alpha-Vantage-Download
- Neu: `tools/av_fetch.py` (Download, fortsetzbar, Holdout ab 2025 getrennt und schreibgeschützt) und `tools/av_load.js` (Lesen; Daten ab 2025-01-01 nur mit ausdrücklichem Schalter `{ holdout: true }` bzw. `--holdout`). App, Engine und `tools/bt.js` sind unverändert. `av-data/` steht in `.gitignore`. `tools/r2_sync.py` sichert `av-data/` in einem privaten Cloudflare-R2-Bucket (S3-Signatur ohne Fremdbibliothek, Jahres-Archive, nur Geändertes) und stellt es wieder her.

### 2026-12-16 – Testaufträge streng geprüft
- `tools/bt.js` bricht bei unbekannten Feldern mit „Fehler:“ ab, statt sie zu ignorieren: in `basis`, auf oberster Ebene des Auftrags, in Varianten-Schlüsseln (auch Bein-Felder wie `bein1.vaule`), in `zeitraeume` und bei unbekannter `sortierung`; ebenso bei Einzelläufen (`optbt-1`). Anlass: Raster 2 lief ohne `widthTol`/`maxLossPerTrade`, weil die Felder still verworfen wurden.

### 2026-12-16 – Spreads realistisch begrenzt
- **Grenzen je Position:** Der Optionsteil wird nie besser oder schlechter bewertet als sein bestes bzw. schlechtestes Verfallsergebnis (`optBounds`). Ein Put-Spread kostet beim Schließen höchstens die Breite, auch wenn Bid/Ask oder die IV-Fläche mehr ergäben. Vorher waren Verluste größer als die Breite möglich (KO 7, XLF 8, XLE 6 Trades im Test 2019–2022).
- **Keine unmöglichen Einstiege:** Kreditspreads, die zu Bid/Ask nur mit Lastschrift gingen, und Kurse außerhalb der Grenzen werden übersprungen („Kurs ungültig“).
- **Kapitalbedarf = echter max. Verlust:** zu Ausführungspreisen plus Gebühren für Ein- und Ausstieg (vorher zur Mitte, ohne Gebühren). Bei Kapital ≤ 0 keine neuen Einstiege, Drawdown höchstens 100 % (vorher bis 118 %).
- **Neue Einstellungen:** `widthTol` (Breite muss bis auf X Punkte stimmen; -1 = beliebig wie bisher, 0 = exakt) und `maxLossPerTrade` (max. Verlust je Trade in $; 0 = aus).
- **Neue Kennzahlen:** Ø Prämie zu Ausführungspreisen, Ø Gebühren je Trade, übersprungene Einstiege nach Grund, Ausstiege getrennt nach exakt / Verfall / IV-Fläche / Modell. Trades enthalten `fillPremium`, `fees`, `maxLoss`.
- **Daten:** `dolthub_fetch.py` kann Splits nur bis zu einem Datum bereinigen (`--splits-bis`) und unter anderem Namen speichern (`--suffix`); neuer Datensatz XLE-U (bis 2024, ohne Split 2025). `rates.csv` wird ergänzt statt überschrieben; vorhandene Zwischenspeicher anderer Symbolgruppen werden mitgenutzt.
- **Werkzeuge:** `tools/diag.js`, `tools/diag2.js`, `tools/regression.js`.
- Regressionstest (KO, XLF, 08.02.2019–31.12.2022, Daten bis 2024, Breite exakt, max. Verlust 110 $): kein Trade verliert mehr als seinen max. Verlust; max. Drawdown 6–62 % statt 100–118 %.

### Frühere Stände
- **PR #2:** echte US-Zinsen, Dividenden (inkl. Kaufen & Halten), Filter Quartalszahlen, Daten für XLK, XLF, XLE, NVDA, KO; Sharpe auf Überrendite.
- **PR #1:** Optionen-Backtester als iPhone-App mit echten DoltHub-Daten (SPY, DIA, AAPL), Strategie-Chat-Anleitung, Testaufträge per `tools/bt.js`.
