# 0003 MLflow als Modellregister

## Status

Angenommen

## Kontext

Jeder Trainingslauf erzeugt eine Modellversion. Das Backend braucht genau eine davon.

Diskutierte Alternativen

- Modell im Backend-Image
- Modellordner als Volume im Backend
- Webserver für Modelldateien

## Entscheidung

Das Training lädt jede Version mit Kennzahlen und Berichten nach MLflow hoch. Die Freigabe erfolgt über den Alias production. Das Backend lädt beim Start oder auf Anforderung die freigegebene Version.

Begründung

- Ein Modell geht ohne Neubau des Backend-Images in Betrieb.
- Zu jeder Version liegen Kennzahlen und Berichte vor.
- Die Freigabe ist ein eigener Schritt.

## Konsequenzen

- Ein Container mehr.
- Ohne MLflow lädt das Backend kein Modell.
