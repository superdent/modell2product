# 0002 Erkennung und Batch-Verarbeitung als getrennte Dienste

## Status

Angenommen

## Kontext

Die Aufgabe verlangt einen Dienst, der Belege in Batches verarbeitet.

Diskutierte Alternativen

- Ein Dienst, der Belege sammelt und zu einer Uhrzeit selbst verarbeitet

## Entscheidung

Das Backend erkennt genau einen Beleg je Aufruf. Der Batch-Dienst verarbeitet zur eingestellten Uhrzeit die abgelegten Belege und ruft das Backend je Beleg auf.

Begründung

- Jeder Dienst hat eine Verantwortung.
- Andere Systeme können die Erkennung direkt aufrufen.
- Zeitsteuerung und Belegablage gehören nicht ins Backend.

## Konsequenzen

- Ein Container mehr.
- Ein HTTP-Aufruf je Beleg.
- Ist das Backend nicht erreichbar, bricht der Lauf ab, und die Belege bleiben im Eingang.
