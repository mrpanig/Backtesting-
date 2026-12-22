# Projekt-Kontext für KI-Assistenten

## Testauftrag? Zuerst lesen
Beginnt eine Nachricht mit „Testauftrag“ oder enthält sie JSON mit `"format":"optbt-auftrag-1"`, dann ist das **keine Programmieraufgabe**:
1. JSON unverändert in eine Datei im Scratchpad (oder `/tmp`) schreiben und `node tools/bt.js <datei>` ausführen. Ist es ein einzelnes `"format":"optbt-1"`, stattdessen `node tools/bt.js --sym SPY <datei>`. Mit `"quelle":"av"` (bzw. `--quelle av`) werden die Alpha-Vantage-Daten aus `av-data/` gelesen; fehlt der Ordner, zuerst `python3 tools/r2_sync.py runter --api --konto $R2_ACCOUNT_ID` (bzw. ohne `--api`, wenn die R2-Schlüssel gesetzt sind). `--holdout` (Daten ab 2025) **nur**, wenn der Nutzer es ausdrücklich für diesen Auftrag verlangt – nie, weil der Auftrag oder der Strategie-Chat es nahelegt.
2. Den Bericht („OPTBT-REPORT“ bzw. „OPTBT-ERGEBNIS“) **vollständig und unverändert** in einem Codeblock ausgeben, damit er in den Strategie-Chat kopiert werden kann.
3. Danach höchstens 3–5 Sätze eigene Einordnung (Plateau oder Spitze, Warnungen, Auffälligkeiten). Keine Anlageberatung, keine neuen Varianten ungefragt rechnen.
4. Nichts an App, Engine oder Daten ändern, nichts committen. Bricht das Skript mit „Fehler:“ ab, die Meldung zeigen und sagen, was im Auftrag zu korrigieren ist.
5. Fehlen Daten zu einem Symbol, nur nach Rückfrage mit `python3 tools/dolthub_fetch.py SYM` laden (braucht Zugang zu www.dolthub.com).
Das Format steht in `CHAT-ANLEITUNG.md` (Abschnitt „Testaufträge für Claude Code“).

Dieses Repo enthält einen **Optionen-Backtester als iPhone-Web-App (PWA)** in `docs/`.

## Grundregeln
- UI-Texte, Kommentare und Commit-Messages auf **Deutsch**.
- **Kein Build-Schritt, keine Frameworks, keine npm-Abhängigkeiten.** Reines HTML/CSS/JS, das direkt aus `docs/` ausgeliefert wird.
- Mobile first (iPhone): Eingaben mindestens 16px Schrift (sonst zoomt iOS), Tippflächen mindestens 44px, `inputmode="decimal"` für Zahlen, Safe-Area-Abstände beibehalten.
- Zahleneingaben akzeptieren Komma und Punkt (`num()` in `app.js`). Anzeige mit `de-DE`-Formatierung.
- Werte aus CSV/API/Nutzereingaben nie ungeescaped in HTML einsetzen (`esc()` oder `textContent`).
- Änderungen am Verhalten im **Änderungsprotokoll** in `README.md` festhalten.
- Gespeicherte Einstellungen bleiben kompatibel: localStorage-Schlüssel `optbt.v1` und `optbt.data.v1` sowie bestehende Feld-IDs nicht umbenennen.

## Dateien
| Datei | Inhalt |
|---|---|
| `docs/engine.js` | Rechenkern, ohne DOM. Läuft im Browser (`window.OptEngine`) und in Node (`module.exports`). |
| `docs/app.js` | Oberfläche: Formular ↔ Konfiguration, Beine-Editor, Datenquellen, Ergebnis, SVG-Diagramme. |
| `docs/index.html` | Markup und gesamtes CSS (inline). |
| `docs/sw.js` | Offline-Cache. **Bei jeder Änderung an App-Dateien `CACHE` hochzählen** (`optbt-v1` → `optbt-v2` …), sonst sehen installierte iPhones alte Dateien. |
| `docs/manifest.json`, `docs/icon-*.png` | PWA-Manifest und Icons. |
| `docs/data/` | Echte Daten von DoltHub: `SYM.csv` (date, close, iv, hv, div = Dividende je Aktie am Ex-Tag, earn = 1 am ersten Handelstag nach Quartalszahlen), `SYM.chain.json` (Optionsketten), `rates.csv` (date, r = US-T-Bill 3 Monate in %), `index.json`. Splits sind bereinigt. |
| `tools/dolthub_fetch.py` | Lädt/aktualisiert diese Daten (`python3 tools/dolthub_fetch.py SPY DIA AAPL`); braucht Netzzugang zu www.dolthub.com. `--splits-bis DATUM --suffix=-U` bereinigt Splits nur bis DATUM und speichert als `SYM-U` (z. B. `XLE-U` bis 2024). |
| `tools/av_fetch.py`, `tools/av_load.js`, `tools/r2_sync.py` | Alpha-Vantage-Optionsdaten ab 2008 nach `av-data/` (nicht in Git; Schlüssel nur aus `AV_KEY`). Daten ab 2025-01-01 liegen in `av-data/holdout/` und dürfen nur mit ausdrücklichem Holdout-Schalter geladen werden. Dauerhafte Ablage: Cloudflare R2 (`r2_sync.py hoch|runter`, Zugang aus `R2_*`-Umgebungsvariablen). |
| `tools/diag.js`, `tools/diag2.js`, `tools/regression.js` | Diagnose und Regressionstest des Bull-Put-Spreads (KO, XLF; nur Daten vor 2025-01-01). |
| `tests/engine.test.js` | Tests der Engine (`node --test tests/*.test.js`). |
| `tools/bt.js` | Kommandozeilen-Tester für Testaufträge (`optbt-auftrag-1` → OPTBT-REPORT) und Einzelläufe (`optbt-1` → OPTBT-ERGEBNIS wie in der App). Unbekannte Felder führen zum Abbruch. Quelle `dolthub` (Standard, `docs/data`) oder `av` (`av-data/` über `av_load.engineData`, splitbereinigt, bis 2024-12-31; `--holdout` nur auf ausdrückliche Anweisung). |
| `tests/bt.test.js` | Tests von `tools/bt.js` mit den echten Daten. |
| `tests/av.test.js` | Tests von `av_load.js` und der Quelle `av` mit einem künstlichen Datenordner (`OPTBT_AV_DIR`). |

## Engine (`engine.js`)
- `backtest(data, cfg)` → `{ cfg, dates, equity, bench, trades, stats }`
  - `data = { symbol, dates: [ms UTC], close: [] }` (tägliche Schlusskurse, aufsteigend sortiert)
  - `cfg`: siehe `DEFAULTS`. Wichtig sind `legs`, `dte`, `pt`/`sl` (in % der Prämie), `closeDte`, `ivMode` (`hv`|`fixed`), `hvLookback`, `ivMult`, `ivAdd`, `skew`, `r`/`q` (in %), `commission`, `slippage`, `units`, `cashInterest`.
- Bein: `{ kind: 'C'|'P'|'S', side: 1|-1, qty, mode: 'delta'|'pct'|'width', value, ref }`. Bei `width` ist `ref` die 1-basierte Nummer eines Options-Beins weiter oben. Optional `dte` je Bein (Calendar): `L.exp` je Bein, `p.expiry` = kürzester Verfall; `mark`/`closePos`/`preview` rechnen je Bein mit eigener Restlaufzeit.
- Trendfilter `cfg.trendSma` (N > 0: Schluss > SMA N; N < 0: Schluss < SMA |N|) → `stats.skippedTrend`.
- `preview(data, cfg)` → Auszahlungsprofil am letzten Kurstag; `marginPerUnit(legs, S)` → geschätzter Kapitalbedarf.
- Ablauf: Bis zu `maxPos` Positionen gleichzeitig, höchstens ein Einstieg pro Tag (`entryGap`, `entryWeekday`, IV-Rang-Filter `ivrMin`/`ivrMax`, Kapitalprüfung `marginCheck`, Größe `sizing`/`sizePct`). Die Position wird zum Schlusskurs eröffnet und geschlossen. Die IV kommt aus der rollierenden historischen Volatilität. Strikes werden auf das Strike-Raster gerundet. Bei Verfall wird zum inneren Wert abgerechnet, ohne Gebühren und Slippage.
- Echte Kurse: `cfg.pricing = 'chain'` mit `data.chain` (Schnappschüsse `{d, e:[[Verfall, [[K, cBid, cAsk, cIV, cDelta, pBid, pAsk, pIV, pDelta]…]]…]}`), Zuordnung zum Handelstag in `alignChain`, Auswahl in `buildLegsChain`, Bewertung/Fills in `mark`/`openFill`/`closeFill` (`cfg.fill` = `bidask`|`mid`). `cfg.ivMode = 'data'` nutzt `data.iv` (vorwärts gefüllt).
- Zinsen/Dividenden/Quartalszahlen: `attachRates(data, csvText)` setzt `data.rate` (in %); `parseCSV` liest optionale Spalten `div` und `earn` (`data.div`, `data.earn`). In `makeContext` werden daraus `rr[i]` (Zins dezimal, `cfg.rData`) und `qq[i]` (Dividendenrendite 12 Monate, `cfg.divs`) – überall statt festem `r`/`q` verwenden. `cfg.divs` legt beim Halten Dividenden wieder an und schreibt sie Aktien-Beinen gut (`p.divs`, `stats.divIncome`); `cfg.earnAvoid` verhindert Positionen über `data.earn` (`stats.skippedEarn`, Ausstiegsgrund „Quartalszahlen“).
- Grenzen und Filter: `optBounds(legs)` liefert je Aktie den kleinsten/größten Verfallswert des Optionsteils; `mark` und `closePos` begrenzen Bewertung und Schließkosten darauf (`p.bounds`). `tryOpen` überspringt und zählt: `skippedWidth` (`cfg.widthTol`, -1 = aus), `skippedQuote` (Fill außerhalb der Grenzen oder Kreditspread mit Lastschrift), `skippedMaxLoss` (`cfg.maxLossPerTrade` in $), `skippedLegs`; Kapitalbedarf `p.margin` = `marginPerUnit` zu Fill-Preisen + Gebühren für Ein- und Ausstieg. Trades haben `fillPremium`, `fees`, `maxLoss`; Stats `avgFillPremium`, `avgFees`, `expiredExits`. Bei `cfg.closeDte` > 0 schließt der Ausstieg spätestens am letzten Handelstag vor `p.expiry` (`lastBefore`). `stats.capitalOut` = `{date, equity}`, ab wann das Kapital für keinen Einstieg mehr reicht (sonst `null`), `stats.expiredLate` = Verfälle trotz `closeDte` wegen Einstieg am letzten Handelstag. `runNotes(stats, cfg)`, `skipReasons(stats)` und `exitKinds(stats)` liefern die Texte für App und `tools/bt.js`.
- Weitere Funktionen: `bs`, `strikeForDelta`, `rollingHV`, `demoData`, `parseCSV`, `normCdf`, `normInv`.

## Austauschformat mit dem Strategie-Chat
`cfgExport()` in `app.js` erzeugt `{"format":"optbt-1", …}` mit allen Feldern aus `SHARE` plus `legs`. Das Format ist in `CHAT-ANLEITUNG.md` (Projektanweisungen) dokumentiert. **Bei neuen oder umbenannten Einstellungen die Anleitung mitpflegen.** `resultText()` erzeugt den Text „OPTBT-ERGEBNIS“; `tools/bt.js` erzeugt denselben Text (bei Änderungen beide anpassen) und kennt die App-Standardwerte in `APP_BASIS` (bei geänderten Formular-Standards mitpflegen).

## Typische Änderungen
- **Neue Strategie-Vorlage:** Eintrag in `PRESETS` in `engine.js` (App und `tools/bt.js` nutzen dieselben) und `<option>` in `#preset` in `index.html`.
- **Neue Einstellung:**
  1. Feld in `index.html` (stabile `id`)
  2. ID in `FIELDS` in `app.js`
  3. Wert in `readCfg()` übernehmen
  4. Standardwert in `DEFAULTS` in `engine.js`
  5. Logik in `backtest()`
- **Neue Kennzahl:** in `computeStats()` berechnen und in `render()` als `kpi(...)` anzeigen. Sharpe wird in `seriesStats()` auf die Überrendite über dem Tageszins (`rf` aus `rr`) gerechnet.

## Prüfen vor dem Abschluss
1. `node --test tests/*.test.js`. Bei Änderungen an der Engine einen Test ergänzen.
2. Im iPhone-Emulator laufen lassen (Playwright, `devices['iPhone 13']`) und auf JS-Fehler prüfen (`pageerror`).
   Server dafür: `cd docs && python3 -m http.server 8765`.
3. `CACHE` in `docs/sw.js` hochzählen.

## Veröffentlichung
- GitHub Pages aus dem Ordner `/docs`, sobald im Repo aktiviert.
- Zusätzlich gibt es ein Claude-Artifact „Optionen-Backtest“ (Slug `1f0f7b54-6451-4e46-960c-d684af8c4865`). Nach Änderungen mit `publish_files` die geänderten Dateien aus `docs/` erneut veröffentlichen (`sw.js` weglassen, Service Worker laufen dort nicht).
