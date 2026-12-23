# 0004 Tesseract für die Texterkennung

## Status

Angenommen

## Kontext

Ein Modell soll Kopfdaten aus Bildern von Belegen extrahieren. Für das Training steht keine GPU zur Verfügung.

Diskutierte Alternativen

- LayoutLMv3, wertet Text und Bild aus
- Donut, liest ohne Texterkennung aus dem Bild

## Entscheidung

Tesseract erkennt den Text. Das trainierte Modell sucht die Felder in den erkannten Wörtern und ihren Positionen.

Begründung

- Training und Betrieb laufen ohne GPU.
- Fehler lassen sich der Texterkennung oder der Feldsuche zuordnen.
- Die Gewichte von LayoutLMv3 stehen unter CC BY-NC-SA 4.0 und schließen eine kommerzielle Nutzung aus.

## Konsequenzen

- Das Modell sieht das Bild nicht.
- Fehler der Texterkennung erreichen das Modell. Tabellenlinien werden deshalb vor der Texterkennung entfernt.
