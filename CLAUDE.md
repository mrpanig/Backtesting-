# Projekt-Kontext für KI-Assistenten

Dieses Repo enthält einen **Optionen-Backtester als iPhone-Web-App (PWA)** in `docs/` und einen älteren Python-RSL-Backtest (`main.py`, nicht Teil der App).

## Grundregeln
- UI-Texte, Kommentare und Commit-Messages auf **Deutsch**.
- **Kein Build-Schritt, keine Frameworks, keine npm-Abhängigkeiten.** Reines HTML/CSS/JS, das direkt aus `docs/` ausgeliefert wird.
- Mobile first (iPhone): Eingaben mindestens 16px Schrift (sonst zoomt iOS), Tippflächen mindestens 44px, `inputmode="decimal"` für Zahlen, Safe-Area-Abstände beibehalten.
- Zahleneingaben akzeptieren Komma und Punkt (`num()` in `app.js`). Anzeige mit `de-DE`-Formatierung.
- Werte aus CSV/API/Nutzereingaben nie ungeescaped in HTML einsetzen (`esc()` oder `textContent`).
- Gespeicherte Einstellungen bleiben kompatibel: localStorage-Schlüssel `optbt.v1` und `optbt.data.v1` sowie bestehende Feld-IDs nicht umbenennen.

## Dateien
| Datei | Inhalt |
|---|---|
| `docs/engine.js` | Rechenkern, ohne DOM. Läuft im Browser (`window.OptEngine`) und in Node (`module.exports`). |
| `docs/app.js` | Oberfläche: Formular ↔ Konfiguration, Beine-Editor, Datenquellen, Ergebnis, SVG-Diagramme. |
| `docs/index.html` | Markup und gesamtes CSS (inline). |
| `docs/sw.js` | Offline-Cache. **Bei jeder Änderung an App-Dateien `CACHE` hochzählen** (`optbt-v1` → `optbt-v2` …), sonst sehen installierte iPhones alte Dateien. |
| `docs/manifest.json`, `docs/icon-*.png` | PWA-Manifest und Icons. |
| `docs/data/` | Echte Daten von DoltHub: `SYM.csv` (date, close, iv, hv), `SYM.chain.json` (Optionsketten), `index.json`. |
| `tools/dolthub_fetch.py` | Lädt/aktualisiert diese Daten (`python3 tools/dolthub_fetch.py SPY DIA AAPL`); braucht Netzzugang zu www.dolthub.com. |
| `tests/engine.test.js` | Tests der Engine (`node --test tests/*.test.js`). |

## Engine (`engine.js`)
- `backtest(data, cfg)` → `{ cfg, dates, equity, bench, trades, stats }`
  - `data = { symbol, dates: [ms UTC], close: [] }` (tägliche Schlusskurse, aufsteigend sortiert)
  - `cfg`: siehe `DEFAULTS`. Wichtig sind `legs`, `dte`, `pt`/`sl` (in % der Prämie), `closeDte`, `ivMode` (`hv`|`fixed`), `hvLookback`, `ivMult`, `ivAdd`, `skew`, `r`/`q` (in %), `commission`, `slippage`, `units`, `cashInterest`.
- Bein: `{ kind: 'C'|'P'|'S', side: 1|-1, qty, mode: 'delta'|'pct'|'width', value, ref }`. Bei `width` ist `ref` die 1-basierte Nummer eines Options-Beins weiter oben.
- `preview(data, cfg)` → Auszahlungsprofil am letzten Kurstag; `marginPerUnit(legs, S)` → geschätzter Kapitalbedarf.
- Ablauf: Bis zu `maxPos` Positionen gleichzeitig, höchstens ein Einstieg pro Tag (`entryGap`, `entryWeekday`, IV-Rang-Filter `ivrMin`/`ivrMax`, Kapitalprüfung `marginCheck`, Größe `sizing`/`sizePct`). Die Position wird zum Schlusskurs eröffnet und geschlossen. Die IV kommt aus der rollierenden historischen Volatilität. Strikes werden auf das Strike-Raster gerundet. Bei Verfall wird zum inneren Wert abgerechnet, ohne Gebühren und Slippage.
- Echte Kurse: `cfg.pricing = 'chain'` mit `data.chain` (Schnappschüsse `{d, e:[[Verfall, [[K, cBid, cAsk, cIV, cDelta, pBid, pAsk, pIV, pDelta]…]]…]}`), Zuordnung zum Handelstag in `alignChain`, Auswahl in `buildLegsChain`, Bewertung/Fills in `mark`/`openFill`/`closeFill` (`cfg.fill` = `bidask`|`mid`). `cfg.ivMode = 'data'` nutzt `data.iv` (vorwärts gefüllt).
- Weitere Funktionen: `bs`, `strikeForDelta`, `rollingHV`, `demoData`, `parseCSV`, `normCdf`, `normInv`.

## Austauschformat mit dem Strategie-Chat
`cfgExport()` in `app.js` erzeugt `{"format":"optbt-1", …}` mit allen Feldern aus `SHARE` plus `legs`. Das Format ist in `CHAT-ANLEITUNG.md` (Projektanweisungen) dokumentiert. **Bei neuen oder umbenannten Einstellungen die Anleitung mitpflegen.** `resultText()` erzeugt den Text „OPTBT-ERGEBNIS“.

## Typische Änderungen
- **Neue Strategie-Vorlage:** Eintrag in `PRESETS` in `app.js` und `<option>` in `#preset` in `index.html`.
- **Neue Einstellung:**
  1. Feld in `index.html` (stabile `id`)
  2. ID in `FIELDS` in `app.js`
  3. Wert in `readCfg()` übernehmen
  4. Standardwert in `DEFAULTS` in `engine.js`
  5. Logik in `backtest()`
- **Neue Kennzahl:** in `computeStats()` berechnen und in `render()` als `kpi(...)` anzeigen.

## Prüfen vor dem Abschluss
1. `node --test tests/*.test.js`. Bei Änderungen an der Engine einen Test ergänzen.
2. Im iPhone-Emulator laufen lassen (Playwright, `devices['iPhone 13']`) und auf JS-Fehler prüfen (`pageerror`).
   Server dafür: `cd docs && python3 -m http.server 8765`.
3. `CACHE` in `docs/sw.js` hochzählen.

## Veröffentlichung
- GitHub Pages aus dem Ordner `/docs`, sobald im Repo aktiviert.
- Zusätzlich gibt es ein Claude-Artifact „Optionen-Backtest“ (Slug `1f0f7b54-6451-4e46-960c-d684af8c4865`). Nach Änderungen mit `publish_files` die geänderten Dateien aus `docs/` erneut veröffentlichen (`sw.js` weglassen, Service Worker laufen dort nicht).
