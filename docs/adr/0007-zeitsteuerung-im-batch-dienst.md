# 0007 Zeitsteuerung im Batch-Dienst

## Status

Angenommen

## Kontext

Die Aufgabe verlangt, neue Belege jede Nacht automatisch zu verarbeiten, und nennt dafür Werkzeuge wie cron, Jenkins, GitHub Actions oder Azure DevOps.

Diskutierte Alternativen

- cron
- Jenkins, GitHub Actions oder Azure DevOps

## Entscheidung

Der Batch-Dienst startet den täglichen Lauf selbst. Die Uhrzeit wird in seiner Oberfläche eingestellt.

Begründung

- Die Zeitsteuerung lässt sich über die Weboberfläche bedienen und einsehen.
- Während der Entwicklung lassen sich Uhrzeit und Läufe jederzeit ändern.

## Konsequenzen

- Die Zeitsteuerung ist eigener Code und muss getestet werden.
- Läuft der Batch-Dienst zur eingestellten Uhrzeit nicht, entfällt der Lauf bis zum nächsten Tag.
