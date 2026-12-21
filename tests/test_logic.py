"""Tests de la logique (sans PyTorch) :  python tests/test_logic.py"""
import sys, tempfile, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
from PIL import Image
import fred_infer as fi

def expect_error(fn, *a, **k):
    try:
        fn(*a, **k)
    except fi.InputError as e:
        return str(e)
    raise AssertionError("InputError attendue")

tmp = Path(tempfile.mkdtemp())
# 1) entrees invalides
expect_error(fi.load_image_safely, None)
(tmp / "faux.jpg").write_text("ceci n'est pas une image")
expect_error(fi.load_image_safely, tmp / "faux.jpg")
Image.new("RGB", (30, 30)).save(tmp / "petite.png")
expect_error(fi.load_image_safely, tmp / "petite.png")
# 2) formats valides : RGB, niveaux de gris, RGBA
for mode, name in [("RGB", "a.jpg"), ("L", "b.png"), ("RGBA", "c.png")]:
    Image.new(mode, (800, 500)).save(tmp / name)
    img = fi.load_image_safely(tmp / name)
    assert img.mode == "RGB", mode
# 3) ajustement : tailles de sortie
img = Image.new("RGB", (1000, 400), (10, 20, 30))
for m in ("crop", "stretch"):
    assert fi.fit_image(img, m).shape == (fi.H, fi.W, 3)
expect_error(fi.fit_image, img, "inconnu")
# 4) superposition et resume
rgb = np.zeros((fi.H, fi.W, 3), np.uint8)
P = np.zeros((fi.H, fi.W), np.float32); P[200:300, 100:500] = 0.9
mask = P > 0.4
ov = fi.make_overlay(rgb, mask, 0.5)
assert ov.shape == rgb.shape and ov[250, 300].sum() > 0 and ov[0, 0].sum() == 0
s = fi.summarize(P, mask, 0.4)
assert s["level"].startswith("Zone d'eau importante"), s
assert fi.summarize(P * 0, P * 0 > 0.4, 0.4)["level"].startswith("Aucune")
# 5) seuil invalide
expect_error(fi.analyze, tmp / "a.jpg", "deeplab", 1.5)
print("OK : tous les tests de logique passent")
