"""Pretraitement, inference et exports pour l'application FRED (segmentation de l'eau sur la route).

Les fonctions de ce module (hors `run_model`) n'ont pas besoin de PyTorch : elles peuvent etre testees seules.
"""
import json
import tempfile
import time
import uuid
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "weights"

# --- Parametres identiques a l'entrainement (voir weights/config_25ep.json) ---
H, W = 384, 640
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
_cfg = WEIGHTS / "config_25ep.json"
if _cfg.exists():
    try:
        _c = json.loads(_cfg.read_text())
        H, W = int(_c["H"]), int(_c["W"])
        MEAN = np.array(_c["mean"], np.float32)
        STD = np.array(_c["std"], np.float32)
    except Exception:  # config illisible : on garde les valeurs par defaut
        pass

# Modeles (25 epoques) choisis sur la VALIDATION (meilleure validation parmi les 3 graines) ; thr = seuil optimal sur la validation
MODELS = {
    "deeplab": dict(label="DeepLabV3+ (recommandé)", file="deeplab_A25_s1.pt", thr=0.40),
    "unet": dict(label="U-Net", file="unet_A25_s0.pt", thr=0.60),
}
LABEL_TO_KEY = {v["label"]: k for k, v in MODELS.items()}

MIN_SIDE = 64      # pixels : en dessous, l'image est refusee
MAX_SIDE = 6000    # pixels : au dessus, l'image est reduite avant traitement
WATER_COLOR = (30, 144, 255)
SMALL, LARGE = 0.01, 0.05   # seuils indicatifs d'affichage (non valides scientifiquement)


class InputError(Exception):
    """Entree invalide (message destine a l'utilisateur)."""


# ---------------------------------------------------------------- pretraitement
def load_image_safely(path):
    if path is None or str(path).strip() == "":
        raise InputError("Aucune image fournie : charge une photo (jpg, png, webp...).")
    try:
        img = Image.open(path)
        img.load()
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as e:
        raise InputError(f"Fichier illisible ou ce n'est pas une image valide ({type(e).__name__}).")
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[3])
        img = bg
    else:
        img = img.convert("RGB")
    w, h = img.size
    if min(w, h) < MIN_SIDE:
        raise InputError(f"Image trop petite ({w}x{h}) : minimum {MIN_SIDE} pixels de côté.")
    if max(w, h) > MAX_SIDE:
        img.thumbnail((MAX_SIDE, MAX_SIDE))
    return img


def fit_image(img, mode="crop", resample=Image.BILINEAR):
    """Renvoie un tableau uint8 (H, W, 3). 'crop' = recadrage centre au format du modele ; 'stretch' = etirement."""
    w, h = img.size
    if mode == "crop":
        r = W / H
        if w / h > r:
            nw = int(h * r)
            img = img.crop(((w - nw) // 2, 0, (w - nw) // 2 + nw, h))
        else:
            nh = int(w / r)
            img = img.crop((0, (h - nh) // 2, w, (h - nh) // 2 + nh))
    elif mode != "stretch":
        raise InputError(f"Mode d'ajustement inconnu : {mode}")
    return np.array(img.resize((W, H), resample), np.uint8)


# ---------------------------------------------------------------- modele
_CACHE = {}


def _device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def _load(key):
    if key in _CACHE:
        return _CACHE[key]
    if key not in MODELS:
        raise InputError(f"Modèle inconnu : {key}")
    path = WEIGHTS / MODELS[key]["file"]
    if not path.exists():
        raise FileNotFoundError(f"Poids introuvables : {path}. Place le fichier dans le dossier weights/.")
    import torch
    import segmentation_models_pytorch as smp
    dev = _device()
    ctor = smp.Unet if key == "unet" else smp.DeepLabV3Plus
    model = ctor("resnet34", encoder_weights=None, classes=1)
    model.load_state_dict(torch.load(path, map_location=dev))
    model = model.to(dev).eval()
    _CACHE[key] = (model, dev)
    return _CACHE[key]


def run_model(key, rgb_u8):
    """rgb_u8 : (H, W, 3) uint8 -> probabilites d'eau (H, W) float32 dans [0, 1]."""
    import torch
    model, dev = _load(key)
    x = ((rgb_u8.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None]
    with torch.no_grad():
        p = torch.sigmoid(model(torch.from_numpy(x).to(dev)))
    return p[0, 0].float().cpu().numpy()


# ---------------------------------------------------------------- post-traitement
def colorize_prob(P):
    import matplotlib
    cmap = matplotlib.colormaps["viridis"]
    return (cmap(np.clip(P, 0, 1))[..., :3] * 255).astype(np.uint8)


def make_overlay(rgb, mask, alpha=0.5, color=WATER_COLOR):
    m = mask.astype(np.float32)[..., None] * float(alpha)
    out = rgb.astype(np.float32) * (1 - m) + np.array(color, np.float32) * m
    return out.clip(0, 255).astype(np.uint8)


def summarize(P, mask, threshold):
    frac = float(mask.mean())
    if frac < SMALL:
        level = "Aucune zone d'eau détectée"
    elif frac < LARGE:
        level = "Petite zone d'eau détectée"
    else:
        level = "Zone d'eau importante détectée"
    return dict(water_percent=round(frac * 100, 2), level=level,
                threshold=float(threshold), max_probability=round(float(P.max()), 3))


# ---------------------------------------------------------------- verite terrain (si disponible)
TRUTH_SUFFIX = "_VRAI_masque"


def find_truth(path):
    """Cherche le vrai masque a cote de l'image : <nom>_VRAI_masque.png. Renvoie un chemin ou None."""
    p = Path(str(path))
    cand = p.with_name(p.stem + TRUTH_SUFFIX + ".png")
    return cand if cand.exists() else None


def load_truth(path, fit_mode="crop"):
    """Vrai masque (bool, H x W) ajuste comme la photo (meme recadrage), ou None s'il n'existe pas."""
    t = find_truth(path)
    if t is None:
        return None
    try:
        m = Image.open(t).convert("L")
        m.load()
        return fit_image(m, fit_mode, Image.NEAREST) > 127
    except Exception:
        return None


def compare_masks(pred, truth):
    """Compare le masque predit au vrai masque : IoU, Dice, precision, rappel, et vrai % d'eau."""
    pred, truth = pred.astype(bool), truth.astype(bool)
    tp = int((pred & truth).sum()); fp = int((pred & ~truth).sum()); fn = int((~pred & truth).sum())
    iou = tp / (tp + fp + fn) if (tp + fp + fn) else 1.0   # rien a trouver et rien trouve = parfait
    return dict(iou=round(iou, 3),
                dice=round(2 * tp / (2 * tp + fp + fn), 3) if (2 * tp + fp + fn) else 1.0,
                precision=round(tp / (tp + fp), 3) if (tp + fp) else None,
                recall=round(tp / (tp + fn), 3) if (tp + fn) else None,
                true_water_percent=round(float(truth.mean()) * 100, 2),
                tp=tp, fp=fp, fn=fn)


def error_map(rgb, pred, truth):
    """Photo assombrie + vert = bien detecte, rouge = fausse alarme, orange = eau manquee."""
    out = (rgb.astype(np.float32) * 0.45)
    pred, truth = pred.astype(bool), truth.astype(bool)
    for sel, col in (((pred & truth), (46, 204, 113)), ((pred & ~truth), (231, 76, 60)), ((~pred & truth), (243, 156, 18))):
        out[sel] = out[sel] * 0.25 + np.array(col, np.float32) * 0.75
    return out.clip(0, 255).astype(np.uint8)


def analyze(path, model_key="deeplab", threshold=0.4, alpha=0.5, fit_mode="crop", export_dir=None):
    """Pipeline complet : image -> pretraitement -> modele -> resultats (+ exports si export_dir)."""
    if not 0.0 < float(threshold) < 1.0:
        raise InputError("Le seuil doit être strictement entre 0 et 1.")
    img = load_image_safely(path)
    rgb = fit_image(img, fit_mode)
    P = run_model(model_key, rgb)
    mask = P > float(threshold)
    res = dict(rgb=rgb, probs=P, mask=mask,
               overlay=make_overlay(rgb, mask, alpha), heatmap=colorize_prob(P),
               mask_img=(mask.astype(np.uint8) * 255),
               stats=summarize(P, mask, threshold), model=model_key, files=[])
    truth = load_truth(path, fit_mode)
    if truth is not None:
        res["truth"] = truth
        res["truth_img"] = truth.astype(np.uint8) * 255
        res["error_img"] = error_map(rgb, mask, truth)
        res["metrics"] = compare_masks(mask, truth)
        res["stats"]["iou_vs_truth"] = res["metrics"]["iou"]
        res["stats"]["true_water_percent"] = res["metrics"]["true_water_percent"]
    if export_dir is not None:
        d = Path(export_dir)
        d.mkdir(parents=True, exist_ok=True)
        stem = Path(str(path)).stem or "image"
        Image.fromarray(res["mask_img"]).save(d / f"{stem}_masque.png")
        Image.fromarray(res["overlay"]).save(d / f"{stem}_superposition.png")
        (d / f"{stem}_stats.json").write_text(
            json.dumps(dict(image=Path(str(path)).name, model=model_key, **res["stats"]),
                       ensure_ascii=False, indent=1), encoding="utf-8")
        res["files"] = [str(d / f"{stem}_masque.png"), str(d / f"{stem}_superposition.png"),
                        str(d / f"{stem}_stats.json")]
    return res


def new_export_dir():
    base = Path(tempfile.gettempdir()) / "fred_exports"
    base.mkdir(exist_ok=True)
    return base / f"{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"