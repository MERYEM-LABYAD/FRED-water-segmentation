"""Test sur de NOUVELLES donnees : analyse toutes les images d'un dossier et ecrit un CSV + masques.
Exemple :  python predict_folder.py D:\\photos_test --model deeplab --threshold 0.4 --out results\\nouvelles_donnees
"""
import argparse
import csv
from pathlib import Path

import fred_infer as fi

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--model", choices=list(fi.MODELS), default="deeplab")
    ap.add_argument("--threshold", type=float, default=0.4)
    ap.add_argument("--fit", choices=["crop", "stretch"], default="crop")
    ap.add_argument("--out", default="results/nouvelles_donnees")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in Path(a.folder).iterdir() if p.suffix.lower() in EXTS)
    print(len(files), "images trouvées")
    with open(out / "resultats.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "modele", "seuil", "eau_pourcent", "niveau", "erreur"])
        for p in files:
            try:
                r = fi.analyze(p, a.model, a.threshold, 0.5, a.fit, export_dir=out / "exports")
                s = r["stats"]
                w.writerow([p.name, a.model, a.threshold, s["water_percent"], s["level"], ""])
                print(f"{p.name}: {s['water_percent']} % - {s['level']}")
            except fi.InputError as e:
                w.writerow([p.name, a.model, a.threshold, "", "", str(e)])
                print(f"{p.name}: IGNOREE ({e})")
    print("Résultats :", out / "resultats.csv")


if __name__ == "__main__":
    main()
