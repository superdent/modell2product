# 0001 Dienste in Podman-Containern

## Status

Angenommen

## Kontext

Das System läuft als Dienst. Backend, Batch-Dienst und MLflow brauchen je eine Laufzeitumgebung. Das Training gehört nicht dazu.

Diskutierte Alternativen

- Dienste in Python-Umgebungen direkt auf dem Rechner

## Entscheidung

Jeder Dienst läuft in einem eigenen Podman-Container. Eine Compose-Datei startet das System.

Begründung

- Images lassen sich ohne Downloads beim Bauen reproduzieren.
- Daten liegen in Volumes und nicht auf Laufwerken des Rechners.
- Der Schritt in die Cloud bleibt klein.

## Konsequenzen

- Tesseract und die Sprachdateien liegen im Backend-Image.
- Das Training läuft außerhalb von Podman und erreicht MLflow über einen Port.
