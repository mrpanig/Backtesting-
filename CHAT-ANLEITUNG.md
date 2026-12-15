# Anleitung: Den Optionen-Tester per Chat weiterentwickeln

## 1. Chat starten

**Empfohlen: Claude Code** (claude.ai/code oder in der Claude-App unter „Code“)
1. Neue Sitzung starten und das Repo `mrpanig/Backtesting-` auswählen.
2. Claude liest dann automatisch `CLAUDE.md` und kennt Aufbau und Regeln des Projekts.
3. Voraussetzung: GitHub ist verbunden (https://claude.ai/connect-github) und die Claude GitHub App ist für das Repo installiert. Sonst kann Claude Änderungen nicht speichern (pushen).

**Alternative: normaler Chat ohne Repo**
Lade die Dateien `docs/index.html`, `docs/app.js`, `docs/engine.js` und `CLAUDE.md` hoch und füge den Start-Prompt unten ein.

## 2. Start-Prompt (kopieren)

```
Ich entwickle meinen Optionen-Backtester weiter (iPhone-Web-App in docs/).
Lies zuerst CLAUDE.md und halte dich an die Regeln dort
(Deutsch, kein Build-Schritt, mobile first, Tests, sw.js-Cache hochzählen).

Meine Änderung:
<hier beschreiben, was du willst>

Wenn du fertig bist: Tests laufen lassen, im iPhone-Emulator prüfen,
committen, pushen und das Artifact „Optionen-Backtest“ aktualisieren.
Sag mir am Ende kurz, was sich geändert hat und wie ich es teste.
```

## 3. Gute Wünsche formulieren

Je genauer, desto besser. Am besten **eine Änderung pro Nachricht**:

| Statt … | besser … |
|---|---|
| „Mach das besser“ | „Füge die Strategie *Jade Lizard* hinzu: Short Put Delta 0,30 plus Bear-Call-Spread Delta 0,20, 5 Punkte breit.“ |
| „Mehr Statistiken“ | „Zeige zusätzlich den Calmar-Ratio und die längste Verlustserie.“ |
| „Das Diagramm ist komisch“ | Screenshot schicken und schreiben, was falsch aussieht. |

**Beispiele für Erweiterungen:**
- „Mehrere Positionen gleichzeitig erlauben, z. B. jeden Montag eine neue.“
- „Einstieg nur, wenn die IV über ihrem 1-Jahres-Durchschnitt liegt (IV-Rank-Filter).“
- „Positionsgröße automatisch als % vom Kapital statt fester Anzahl.“
- „Margin-Bedarf schätzen und Trades auslassen, wenn das Kapital nicht reicht.“
- „Zwei Backtests nebeneinander vergleichen.“
- „Auszahlungsdiagramm (Payoff) der Strategie bei Verfall anzeigen.“
- „Echte historische Optionspreise aus einer CSV einlesen statt Black-Scholes.“
- „Rollen statt schließen: bei 21 DTE in den nächsten Monat rollen.“

**Fehler melden:** Schreib, was du eingestellt hast (Vorlage, Daten, Werte), was du erwartet hast und was passiert ist. Ein Screenshot vom iPhone hilft sehr.

## 4. Änderungen auf dem iPhone sehen

- **Artifact-Link:** Seite neu laden.
- **GitHub Pages / Home-Bildschirm-App:** App schließen und neu öffnen. Falls noch die alte Version erscheint: einmal in Safari öffnen und neu laden. Claude muss dazu in `sw.js` die Cache-Version hochzählen (steht in `CLAUDE.md`).

## 5. Tipps

- Bitte Claude, **vor größeren Umbauten zuerst einen Plan** vorzuschlagen („Erst Plan, dann umsetzen“).
- Bei Rechenlogik nach einem **Test** fragen, der zeigt, dass es stimmt.
- Ergebnisse kritisch sehen: Die Optionspreise sind modelliert, nicht echt. Vergleiche Varianten untereinander, statt die absoluten Zahlen für bare Münze zu nehmen.
- Gefällt eine Änderung nicht: „Mach die letzte Änderung rückgängig“ (alles ist in Git versioniert).
