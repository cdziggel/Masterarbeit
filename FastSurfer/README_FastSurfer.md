# FastSurfer Unsicherheitsanalyse

## Voraussetzungen
- WSL2 (Ubuntu)
- Python 3.x mit folgenden Paketen: `numpy`, `nibabel`, `scipy`, `scikit-learn`, `pandas`, `matplotlib`, `nilearn`
- FastSurfer Conda Environment (siehe FastSurfer Repository)

## Schritt 1: Wahrscheinlichkeiten generieren

Die Wahrscheinlichkeiten aus FastSurfer werden mit dem beigefügten `.sh` Skript generiert.
Input- und Output-Pfade müssen in den `.sh` Skripten angepasst werden. Das Skript kann jeweils für eine Sequenz (T1,T1ce,T2,Flair) ausgeführt werden.

Dafür muss in WSL2 folgendes Repository geklont werden:
https://github.com/Deep-MI/FastSurfer/tree/dev
Für die Arbeit wurde Commit `7e53343` (Version 2.4.2) verwendet.

In dem Ordner `Modell` befindet sich die angepasste Datei aus der FastSurfer Architektur. In Zeile 406-408 wurde der Code angepasst, sodass die rohen Wahrscheinlichkeiten gespeichert werden. Diese Datei muss in das FastSurfer Repository eingefügt werden.



## Schritt 2: Auswertung

Nach der Generierung der Wahrscheinlichkeiten können die Dateien aus dem Ordner `Auswertung` ausgeführt werden. 

- `FastSurfer_TumorKeinTumor.py` – Vergleich der Unsicherheitsmetriken (Entropie, Variation Ratio, Probability Margin) zwischen Tumor- und gesunden Regionen, ROC-AUC, ECE und AUSEC
- `FastSurfer_Subregions.py` – Analyse der Unsicherheiten in den Tumorsubregionen (nekrotisch, Edema, Fortgeschritten)
- `FastSurfer_Klassenvorhersage.py` – Analyse der vorhergesagten Klassen in Tumor- vs. gesunden Regionen
- `FastSurfer_Segmentierung.py` – Generierung der Segmentierung / Unsicherheitsmaps

In jedem Skript muss nur die `main()` ausgeführt werden. Input- und Output-Pfade müssen oben in der `main` angepasst werden. Falls eine Sequenz nicht benötigt wird, kann der entsprechende Block auskommentiert werden.

Die generierten Grafiken werden in dem Ordner gespeichert, aus dem die ausgeführt wird.