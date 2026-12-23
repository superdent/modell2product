# 0006 Jupyter-Notebooks für die Trainingsentwicklung

## Status

Angenommen

## Kontext

Merkmale, Verfahren und Schwellen des Modells müssen in mehreren Durchläufen ausprobiert werden.

Diskutierte Alternativen

- Entwicklung direkt in Python-Skripten

## Entscheidung

Das Training wird in der Entwicklungsphase in Jupyter-Notebooks entwickelt.

Begründung

- Zwischenergebnisse und Grafiken sind nach jedem Schritt sichtbar.
- Einzelne Schritte lassen sich wiederholen, ohne alles neu zu rechnen.

## Konsequenzen

- Für wiederholbare Läufe wird der Code in Pipeline-Skripte übertragen. Die Skripte liefern dieselben Testergebnisse wie die Notebooks.
- Der Trainingscode liegt doppelt vor.
