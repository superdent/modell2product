# 0004 Tesseract für die Texterkennung

## Status

Angenommen

## Kontext

Die Aufgabe gibt ein vortrainiertes Modell zur Texterkennung vor, etwa Tesseract oder EasyOCR, kombiniert mit Layout- und Felderkennung. Sie verlangt außerdem eine Rotationserkennung.

Diskutierte Alternativen

- EasyOCR

## Entscheidung

Tesseract erkennt den Text. Das trainierte Modell sucht die Felder in den erkannten Wörtern und ihren Positionen.

Begründung

- Tesseract erkennt auch die Drehung einer Seite und deckt damit die Rotationserkennung ab.
- Tesseract liefert je Wort Position und Konfidenz.
- Tesseract läuft ohne PyTorch, EasyOCR setzt es voraus.

## Konsequenzen

- Das Modell sieht das Bild nicht.
- Fehler der Texterkennung erreichen das Modell. Tabellenlinien werden deshalb vor der Texterkennung entfernt.
