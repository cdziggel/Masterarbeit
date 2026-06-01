# MedSegMamba Unsicherheitsanalyse

## Voraussetzungen
- WSL2 (Ubuntu)
- Conda Environment `medsegmamba`
- Python Pakete: `numpy`, `nibabel`, `scipy`, `scikit-learn`, `pandas`, `matplotlib`, `nilearn`, `torch`
- FreeSurfer 7.4.1 (für Skull Stripping)

## Schritt 1: Skull Stripping

Vor der Inferenz muss für jedes Bild ein Skull Stripping mit FreeSurfer durchgeführt werden. Dafür können die beigefügten `.sh` Skripte verwendet werden. Es gibt jeweils ein Skript für T1 und T1ce. Bei T1ce muss der `-notal-check` Flag verwendet werden da der Talairach-Schritt bei Kontrastmittelbildern fehlschlägt.

Input- und Output-Pfade müssen in den Skripten angepasst werden. Das Skull Stripping kann parallelisiert werden (Standard: 6 parallele Jobs) Je nach verfügbaren Kernen im Prozessor kann dieser Wert angepasst werden. Ich habe ihn auf 6 gestellt da der Prozess sonst zu viel Zeit eingenommen hätte

## Schritt 2: Wahrscheinlichkeiten generieren

Nach dem Skull Stripping können die Wahrscheinlichkeiten mit dem beigefügten `.sh` Skript generiert werden. Dafür muss das MedSegMamba Repository https://github.com/aaroncao06/MedSegMamba (commit 7f86b43) vorhanden sein sowie die Gewichte unter `weights/MedSegMamba_aseg.epoch15.pt`.

In dem Ordner `Modell` befindet sich die angepasste `MedSegMamba_recon_aseg_hsf.py`. Folgende Änderungen wurden vorgenommen:
- `--output_prob_path` Argument hinzugefügt um die rohen Wahrscheinlichkeiten zu speichern (Zeile 24)
- `run_and_reconstruct` wurde angepasst: statt eines globalen Softmax werden die Patch-Wahrscheinlichkeiten direkt gemittelt (`count_map`) und eine Brain-Maske angewendet (Zeile 100 - 106)

Input- und Output-Pfade müssen in den `.sh` Skripten angepasst werden. Es gibt jeweils ein Skript für T1 und T1ce.

## Schritt 3: Auswertung

Nach der Generierung der Wahrscheinlichkeiten können die Dateien aus dem Ordner `Auswertung` ausgeführt werden. 

- `MedSegMamba_TumorKeinTumor.py` – Vergleich der Unsicherheitsmetriken (Entropie, Variation Ratio, Probability Margin) zwischen Tumor- und gesunden Regionen, ROC-AUC, ECE und AUSEC
- `MedSegMamba_Subregions.py` – Analyse der Unsicherheiten in den Tumorsubregionen (nekrotisch, Edema, Fortgeschritten)
- `MedSegMamba_Klassenvorhersage.py` – Analyse der vorhergesagten Klassen in Tumor- vs. gesunden Regionen
- `MedSegMamba_Segmentierung.py` – Generierung der Segmentierung / Unsicherheitsmaps

In jeder Datei muss nur die `main()` ausgeführt werden. Input- und Output-Pfade müssen oben in der `main` sowie die `NU_MGZ_ROOT` Variable angepasst werden.

Die generierten Grafiken werden in dem Ordner gespeichert, aus dem die ausgeführt wird.
