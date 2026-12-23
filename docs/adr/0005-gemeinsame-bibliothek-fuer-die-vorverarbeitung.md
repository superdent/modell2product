# 0005 Gemeinsame Bibliothek für die Vorverarbeitung

## Status

Angenommen

## Kontext

Training und Backend bereiten Belege mit Texterkennung, Normalisierung und Feldsuche auf. Weichen beide voneinander ab, sieht das Modell im Betrieb andere Merkmale als im Training.

Diskutierte Alternativen

- Vorverarbeitung in Training und Backend getrennt umsetzen
- Vorverarbeitung als Dienst mit API

## Entscheidung

Training und Backend nutzen denselben Python-Code für die Vorverarbeitung, samt Tesseract-Sprachdateien.

Begründung

- Das Modell erhält im Betrieb dieselben Merkmale wie im Training.

## Konsequenzen

- Training und Backend sind gekoppelt.
- Das Backend ist an Python gebunden.
- Eine Änderung an der Vorverarbeitung erfordert ein Training und ein Backend-Image.
