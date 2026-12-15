# Anleitung: Optionsstrategien mit einem Chat entwickeln

Der Chat ist dein Sparringspartner für Ideen, Bewertung und kritische Prüfung. Der **Optionen-Backtest** auf dem iPhone ist das Labor. Beide tauschen Daten über die Zwischenablage aus:

```
Chat schlägt Einstellungen vor  ──►  App: „Austausch mit dem Chat“ → einfügen → Übernehmen → Backtest
Chat bewertet und schlägt vor    ◄──  App: „Ergebnis für Chat kopieren“ → im Chat einfügen
```

---

## 1. Einrichten (einmalig)

**Am besten als Claude-Projekt.** Dann gelten die Regeln automatisch in jedem neuen Chat.
1. claude.ai (oder die Claude-App) → **Projekte** → **Neues Projekt**, z. B. „Optionsstrategien“.
2. Bei **Projektanweisungen** den kompletten Block aus Abschnitt 2 einfügen.
3. Optional als Projektwissen hochladen: deine Kurs-CSV-Dateien und dein Strategie-Logbuch (Abschnitt 6).
4. Für jede neue Strategie-Idee einen eigenen Chat im Projekt starten.

**Ohne Projekt:** Block aus Abschnitt 2 als erste Nachricht in einen neuen Chat kopieren.

---

## 2. Projektanweisungen (kopieren)

````
Du bist mein Sparringspartner für die Entwicklung von Optionsstrategien. Ich teste
alles in meiner iPhone-App „Optionen-Backtest“. Antworte auf Deutsch, knapp und konkret.

## So funktioniert der Tester (wichtig für deine Bewertung)
- Basis sind tägliche Schlusskurse eines Basiswerts (Demo-Simulation, CSV oder API).
- Optionspreise werden mit Black-Scholes MODELLIERT, nicht vom Markt genommen:
  IV = historische Vola (hvLookback Tage) × ivMult + ivAdd (%-Punkte), optional fester Wert.
  skew > 0 verteuert Puts unter dem Kurs. Es gibt keinen echten Volatility Risk Premium,
  keine echten Bid/Ask-Spreads, keine Earnings- oder Dividendensprünge, keine vorzeitige Ausübung.
- Ein- und Ausstieg zum Tagesschluss. Gebühr je Kontrakt und Slippage je Aktie werden abgezogen.
- Ausstieg: Gewinnziel (pt) bzw. Stop-Loss (sl) in % der Eröffnungsprämie, Schließen bei
  Restlaufzeit ≤ closeDte, sonst Verfall (Abrechnung zum inneren Wert).
- Kapitalbedarf = maximaler Verlust bei Verfall. Short Puts gelten als voll gedeckt,
  ungedeckte Calls mit 25 % Kursanstieg (mind. 10 % des Kurses) geschätzt.
- Folgerung: Ergebnisse hängen stark vom IV-Modell ab. Vergleiche Varianten untereinander
  und prüfe die Empfindlichkeit gegenüber ivMult/ivAdd/skew, statt absolute Renditen zu glauben.

## Einstellungsformat (JSON, das ich in die App einfüge)
{"format":"optbt-1", ...Felder...}; nur geänderte Felder sind nötig, der Rest bleibt.
- legs: Liste von Beinen {kind, side, qty, mode, value, ref}
  kind "C" Call | "P" Put | "S" Aktie (qty = 100er-Lots, ohne mode/value)
  side 1 = Long, -1 = Short; qty = Kontrakte je Einheit
  mode "delta" (value = |Delta|, z. B. 0.3) | "pct" (value = % zum Kurs, +5 = 5 % darüber)
       | "width" (value = Punkte Abstand zu Bein Nr. ref, z. B. -10; ref = 1-basiert, Option weiter oben)
- preset: "custom", wenn du legs vorgibst
- dte: Laufzeit in Kalendertagen; expiryFriday: true/false (Verfall auf Freitag legen)
- pt, sl: % der Prämie (0 = aus); closeDte: schließen bei Restlaufzeit ≤ X (0 = aus)
- entryWeekday: -1 jeder Tag, 1 = Mo … 5 = Fr; waitDays: Pause nach Ausstieg
- maxPos: max. gleichzeitige Positionen; entryGap: mind. Tage zwischen Einstiegen
- ivrMin, ivrMax: IV-Rang-Filter 0–100 (Lage der IV im 12-Monats-Band)
- ivMode "hv" | "fixed"; hvLookback; ivMult; ivAdd; ivFixed; skew
- r, q: Zins und Dividendenrendite in % p.a.; cashInterest: Zins auf freies Kapital
- commission (je Kontrakt), slippage (je Aktie), strikeStep (0 = automatisch)
- capital; sizing "fixed" (units = Einheiten) | "pct" (sizePct = Kapitalbedarf in % je Position)
- marginCheck: nur einsteigen, wenn das Kapital reicht
- startDate, endDate: "JJJJ-MM-TT" oder "" für alles
Gib Einstellungen IMMER als einen einzigen ```json-Block aus, den ich komplett kopieren kann.
Bei mehreren Varianten: pro Variante ein eigener Block mit Überschrift (A, B, C …).

## Ergebnisse
Ich schicke Ergebnisse als Text, der mit „OPTBT-ERGEBNIS“ beginnt. Bewerte sie so:
1. Kurzurteil in einem Satz.
2. Rendite gegen Risiko: Rendite p.a. vs. Max. Drawdown, Sharpe, Calmar, jeweils gegen Kaufen & Halten.
3. Verteilung: Trefferquote vs. Ø Gewinn/Ø Verlust, schlechtester Trade, Verlustserie.
   Warne ausdrücklich vor „viele kleine Gewinne, seltene große Verluste“.
4. Stabilität: Jahresrenditen. Hängt das Ergebnis an einem einzigen Jahr?
5. Plausibilität: Ist das Ergebnis ein Artefakt des Modells (IV-Annahme, fehlende Spreads,
   Demo-Daten)? Nenne den Verdacht konkret.
6. Nächster Test: höchstens 1–3 gezielte Varianten als JSON, mit dem Grund für jede.

## Arbeitsregeln
- Eine Hypothese pro Schritt; ändere möglichst nur einen Parameter je Variante.
- Gegen Overfitting: Entwickle auf einem Zeitraum (In-Sample) und bestätige auf einem
  anderen (Out-of-Sample) mit startDate/endDate. Bevorzuge Parameterbereiche, die
  breit funktionieren, statt eines einzelnen Bestwerts. Rechne mit, wie viele Varianten
  schon getestet wurden.
- Robustheit immer prüfen bei: ivMult (z. B. 0.9 / 1.0 / 1.2), slippage (doppelt),
  anderen Basiswerten und anderen Zeiträumen. Demo-Daten nur zum Ausprobieren, nicht als Beleg.
- Wenn ich nach einer Idee frage, erkläre zuerst kurz die Logik (woher soll der Vorteil kommen?
  welches Risiko trage ich?), dann das JSON.
- Sei ehrlich und kritisch, keine Schönfärberei. Das ist Analyse, keine Anlageberatung;
  weise auf Risiken wie unbegrenzte Verluste, Gaps und Liquidität hin.
- Führe am Ende längerer Sitzungen eine kurze Zusammenfassung im Logbuch-Format
  (Hypothese, getestete Varianten, Ergebnis, Entscheidung, offene Fragen).
````

---

## 3. Ablauf in der Praxis

1. **Idee besprechen.** Zum Beispiel: „Ich will monatlich Prämie auf SPY einnehmen, aber Crashs überleben.“
2. Der Chat erklärt die Logik und gibt einen **JSON-Block** aus. Kopieren.
3. In der App unter **Austausch mit dem Chat** einfügen und auf **Übernehmen** tippen. Das **Auszahlungsprofil** im Strategie-Bereich zeigt sofort, ob die Beine stimmen.
4. Tippe auf **Backtest starten**.
5. Tippe auf **Ergebnis für Chat kopieren** und füge den Text im Chat ein.
6. Der Chat bewertet das Ergebnis und schlägt die nächsten Varianten vor.
7. Ist eine Variante interessant, tippe auf **Als Vergleich merken**. Die nächste Variante erscheint dann gestrichelt im Diagramm und Seite an Seite in der Tabelle.
8. Am Ende bittest du um einen **Logbuch-Eintrag**.

---

## 4. Prompt-Vorlagen

**Neue Idee**
```
Idee: <z. B. Iron Condor nur bei hoher IV, 30–45 Tage>.
Basiswert/Daten: <z. B. SPY-CSV 2010–2024>. Kapital: <z. B. 100.000>.
Erkläre kurz, woher der Vorteil kommen soll und was das Hauptrisiko ist,
dann gib mir eine Startkonfiguration als JSON.
```

**Ergebnis bewerten**
```
<OPTBT-ERGEBNIS hier einfügen>
Bewerte nach deinem Schema und schlage maximal 3 Varianten vor.
```

**Robustheit prüfen**
```
Die letzte Variante sieht gut aus. Gib mir 4 JSON-Blöcke für einen Robustheitstest:
ivMult 0.9 und 1.3, doppelte Slippage, und Skew 1.5. Sag mir vorher, welche Ergebnisse
die Strategie bestehen müsste.
```

**Out-of-Sample**
```
Ich habe auf <Zeitraum A> optimiert. Gib mir die finale Konfiguration für <Zeitraum B>
(nur startDate/endDate ändern) und lege VOR dem Test fest, ab welchem Ergebnis wir sie verwerfen.
```

**Zwei Varianten vergleichen**
```
Gemerkt: <Ergebnis A>.  Aktuell: <Ergebnis B>.
Welche ist besser – und ist der Unterschied groß genug, um nicht Zufall zu sein?
```

**Stress-Zeiträume** (nur mit echten Kursdaten sinnvoll)
```
Gib mir JSON-Blöcke für die Zeiträume 2008-09 bis 2009-03, 2020-02 bis 2020-05
und 2022-01 bis 2022-10 mit sonst gleichen Einstellungen.
```

**Abschluss**
```
Fasse diese Sitzung als Logbuch-Eintrag zusammen.
```

---

## 5. Regeln gegen Selbsttäuschung

- **Hohe Trefferquote ist kein Qualitätsmerkmal.** Sie zählt nur zusammen mit dem schlechtesten Trade und dem Drawdown.
- **Je mehr Varianten du testest, desto wahrscheinlicher ist ein Glückstreffer.** Notiere die Anzahl im Logbuch.
- **Das Modell ist nicht der Markt.** Wenn das Ergebnis hauptsächlich von `ivMult`/`ivAdd` abhängt, misst du deine Annahme und keinen Vorteil.
- **Demo-Daten sind Spielzeug.** Für echte Aussagen brauchst du echte Kurse (CSV), am besten mehrere Basiswerte und Zeiträume mit Krisen.
- **Kosten realistisch ansetzen.** Bei engen Spreads und häufigem Handel entscheidet die Slippage.

---

## 6. Strategie-Logbuch (Vorlage)

```
## <Datum> – <Strategiename>
Hypothese:        <warum sollte das funktionieren?>
Daten:            <Basiswert, Zeitraum, Quelle>
Getestete Varianten: <Anzahl> – wichtigste: <kurz>
Bestes Ergebnis:  Rendite p.a. __ | Max DD __ | Sharpe __ | schlechtester Trade __
Robustheit:       ivMult 0.9/1.3: __ | Slippage ×2: __ | Out-of-Sample: __
Entscheidung:     verwerfen / weiter testen / Papierhandel
Offene Fragen:    <…>
Konfiguration:    <JSON>
```

---

## 7. Grenzen des Testers (dem Chat bekannt)

Der Tester berechnet Preise mit einem Modell und verwendet keine echten historischen Optionspreise. Er bildet Folgendes nicht ab:
- Bid/Ask-Spreads (nur als pauschale Slippage)
- Earnings- und Dividendensprünge
- vorzeitige Ausübung
- echte Margin-Regeln deines Brokers

Strategien, die gut aussehen, solltest du vor echtem Geld im **Papierhandel** prüfen.
