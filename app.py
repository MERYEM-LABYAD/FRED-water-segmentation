"""Interface Gradio : segmentation de l'eau sur la route (FRED).  Lancer :  python app.py

Dossiers optionnels a cote de app.py (les images y apparaissent comme exemples cliquables) :
  tests_fred/  : images de TEST FRED (+ <nom>_VRAI_masque.png : l'appli compare alors au vrai masque)
  hors_fred/   : photos d'ailleurs (cas difficiles, sans vrai masque)
"""
import tempfile
from pathlib import Path

import gradio as gr

import fred_infer as fi

ROOT = Path(__file__).resolve().parent
EXPORT_ROOT = Path(tempfile.gettempdir()) / "fred_exports"
EXPORT_ROOT.mkdir(exist_ok=True)
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

CSS = """
.hero {padding:18px 22px;border-radius:14px;background:linear-gradient(120deg,#0f4c81,#1e90ff);color:#fff;margin-bottom:8px}
.hero h1 {margin:0 0 4px 0;font-size:1.7em;color:#fff}
.hero, .hero * {color:#fff !important}
.hero p {margin:0;opacity:.95}
.steps {display:flex;gap:10px;flex-wrap:wrap;margin:6px 0 10px 0}
.step {flex:1;min-width:180px;padding:10px 12px;border-radius:10px;background:rgba(30,144,255,.12);border:1px solid rgba(30,144,255,.35)}
.step b {color:#1e90ff}
.verdict {padding:16px 18px;border-radius:14px;border:2px solid var(--c);background:color-mix(in srgb,var(--c) 14%,transparent)}
.verdict .big {font-size:2.6em;font-weight:800;line-height:1.05;color:var(--c)}
.verdict .lvl {font-size:1.15em;font-weight:700}
.verdict .sub {opacity:.8;font-size:.92em;margin-top:4px}
.chips {display:flex;gap:8px;flex-wrap:wrap;margin-top:10px}
.chip {padding:6px 10px;border-radius:999px;background:rgba(128,128,128,.18);font-size:.92em}
.chip b {font-size:1.05em}
.legend span {display:inline-block;margin-right:14px}
.dot {display:inline-block;width:11px;height:11px;border-radius:3px;margin-right:5px;vertical-align:-1px}
.warn {font-size:.9em;opacity:.85}
"""
THEME = gr.themes.Soft(primary_hue="blue")

WARN = ("**Outil d'étude, pas un outil de décision.** Modèles entraînés sur FRED (routes du Queensland, Australie) : "
        "ils marchent bien sur des images de test FRED, mais **beaucoup moins sur des photos d'ailleurs** "
        "(test préliminaire sur 20 photos : environ la moitié des inondations ratées, avec une version précédente des modèles). "
        "Ne jamais s'en servir pour décider de rouler ou non.")


def _list_images(folder):
    d = ROOT / folder
    if not d.is_dir():
        return []
    return sorted(str(p) for p in d.iterdir()
                  if p.suffix.lower() in IMG_EXT and fi.TRUTH_SUFFIX not in p.stem)


TESTS = _list_images("tests_fred")
HORS = _list_images("hors_fred")

def resolve(image_path):
    """Gradio copie les images dans son cache : on retrouve le fichier d'origine (et son vrai masque) par son nom."""
    if not image_path:
        return image_path
    name = Path(str(image_path)).name
    for t in TESTS + HORS:
        if Path(t).name == name:
            return t
    return image_path


LEVEL_COLOR = {"Aucune": "#7f8c8d", "Petite": "#e08e0b", "Zone": "#1e90ff"}


def verdict_html(res, model_label):
    s = res["stats"]
    color = LEVEL_COLOR.get(s["level"].split()[0], "#1e90ff")
    chips = (f'<span class="chip">Modèle : <b>{model_label}</b></span>'
             f'<span class="chip">Seuil : <b>{s["threshold"]:.2f}</b></span>'
             f'<span class="chip">Certitude max : <b>{s["max_probability"]:.2f}</b></span>')
    html = (f'<div class="verdict" style="--c:{color}"><div class="lvl">{s["level"]}</div>'
            f'<div class="big">{s["water_percent"]:.1f} %</div>'
            f'<div class="sub">de l\'image est classée « eau » par le modèle</div>'
            f'<div class="chips">{chips}</div></div>')
    m = res.get("metrics")
    if m:
        chips = (f'<span class="chip">Vrai % d\'eau : <b>{m["true_water_percent"]:.1f} %</b></span>'
                 f'<span class="chip">IoU : <b>{m["iou"]:.2f}</b></span>'
                 f'<span class="chip">Dice : <b>{m["dice"]:.2f}</b></span>')
        if m["precision"] is not None:
            chips += f'<span class="chip">Précision : <b>{m["precision"]:.2f}</b></span>'
        if m["recall"] is not None:
            chips += f'<span class="chip">Rappel : <b>{m["recall"]:.2f}</b></span>'
        html += ('<div style="margin-top:10px"><b>Comparaison avec le vrai masque</b> '
                 '(1,00 = identique, 0 = rien en commun)</div>'
                 f'<div class="chips">{chips}</div>')
    return html


def analyser(image_path, modele, seuil, opacite, ajustement):
    empty = (None, None, None, None, gr.update(visible=False),
             "<i>Choisis une image à gauche (ou clique sur un exemple), l'analyse démarre toute seule.</i>", None)
    if not image_path:
        return empty
    image_path = resolve(image_path)
    try:
        key = fi.LABEL_TO_KEY[modele]
        mode = "crop" if ajustement.startswith("Recadrer") else "stretch"
        res = fi.analyze(image_path, key, seuil, opacite, mode, export_dir=fi.new_export_dir())
    except (fi.InputError, FileNotFoundError) as e:
        raise gr.Error(str(e))
    except Exception as e:  # erreur inattendue : message clair plutot qu'un plantage
        raise gr.Error(f"Erreur inattendue pendant l'analyse : {type(e).__name__}: {e}")
    return (res["overlay"], res["mask_img"], res["heatmap"], res.get("error_img"),
            gr.update(visible="error_img" in res), verdict_html(res, modele), res["files"])


def comparer(image_path, ajustement):
    if not image_path:
        raise gr.Error("Choisis d'abord une image dans l'onglet « Analyser une image ».")
    image_path = resolve(image_path)
    mode = "crop" if ajustement.startswith("Recadrer") else "stretch"
    outs, notes = [], []
    for key in ("unet", "deeplab"):
        try:
            r = fi.analyze(image_path, key, fi.MODELS[key]["thr"], 0.5, mode)
        except (fi.InputError, FileNotFoundError) as e:
            raise gr.Error(str(e))
        outs.append(r["overlay"])
        line = f"**{fi.MODELS[key]['label']}** : {r['stats']['water_percent']:.1f} % d'eau"
        if "metrics" in r:
            line += f" · IoU **{r['metrics']['iou']:.2f}** (vrai : {r['metrics']['true_water_percent']:.1f} %)"
        notes.append(line)
    return outs[0], outs[1], "  \n".join(notes)


def _pick(liste):
    def f(evt: gr.SelectData):
        return liste[evt.index]
    return f


def build_ui():
    with gr.Blocks(title="FRED - eau sur la route") as demo:
        gr.HTML('<div class="hero"><h1>💧 Où est l\'eau sur la route ?</h1>'
                "<p>Deux réseaux de neurones (U-Net et DeepLabV3+) entraînés sur le dataset public FRED "
                "repèrent les zones d'eau sur une photo de route.</p></div>"
                '<div class="steps"><div class="step"><b>1.</b> Clique sur un exemple ou envoie ta photo</div>'
                '<div class="step"><b>2.</b> L\'analyse démarre toute seule</div>'
                '<div class="step"><b>3.</b> Bouge le seuil, change de modèle, compare au vrai masque</div></div>')
        with gr.Accordion("⚠️ À savoir avant d'utiliser", open=False):
            gr.Markdown(WARN)
        with gr.Tabs():
            with gr.Tab("🔍 Analyser une image"):
                with gr.Row():
                    with gr.Column(scale=4):
                        img = gr.Image(label="Ta photo de route", type="filepath", height=280)
                        if TESTS:
                            gr.Markdown("**Exemples : images de TEST FRED** (jamais vues à l'entraînement). Clique pour analyser.")
                            gal = gr.Gallery(value=TESTS, columns=4, height=200, allow_preview=False,
                                             show_label=False, object_fit="cover")
                        if HORS:
                            gr.Markdown("**Photos hors FRED** (cas difficiles, sans vrai masque).")
                            gal2 = gr.Gallery(value=HORS, columns=4, height=150, allow_preview=False,
                                              show_label=False, object_fit="cover")
                        if not TESTS and not HORS:
                            gr.Markdown("_Astuce : crée un dossier `tests_fred/` à côté de `app.py` avec des images de test "
                                        "FRED (+ leurs `_VRAI_masque.png`) pour avoir des exemples cliquables._")
                        modele = gr.Radio([v["label"] for v in fi.MODELS.values()],
                                          value=fi.MODELS["deeplab"]["label"], label="Modèle")
                        with gr.Accordion("Réglages", open=False):
                            seuil = gr.Slider(0.05, 0.95, value=fi.MODELS["deeplab"]["thr"], step=0.05,
                                              label="Seuil (plus bas = plus sensible, plus de fausses alarmes)")
                            opacite = gr.Slider(0.0, 1.0, value=0.55, step=0.05, label="Opacité du bleu")
                            ajust = gr.Radio(["Recadrer au centre", "Étirer (déforme l'image)"],
                                             value="Recadrer au centre", label="Format du modèle (640×384)")
                        btn = gr.Button("🔄 Relancer l'analyse", variant="primary")
                    with gr.Column(scale=6):
                        verdict = gr.HTML("<i>Choisis une image à gauche (ou clique sur un exemple), l'analyse démarre toute seule.</i>")
                        out_over = gr.Image(label="Eau détectée (en bleu)", height=340)
                        with gr.Row():
                            out_mask = gr.Image(label="Masque (blanc = eau)", height=190)
                            out_heat = gr.Image(label="Certitude du modèle (jaune = sûr)", height=190)
                        with gr.Column(visible=False) as err_col:
                            out_err = gr.Image(label="Erreurs par rapport au vrai masque", height=250)
                            gr.HTML('<div class="legend warn"><span><i class="dot" style="background:#2ecc71"></i>bien détecté</span>'
                                    '<span><i class="dot" style="background:#e74c3c"></i>fausse alarme</span>'
                                    '<span><i class="dot" style="background:#f39c12"></i>eau manquée</span></div>')
                        out_files = gr.File(label="Exports (masque, superposition, statistiques)", file_count="multiple")

                entrees = [img, modele, seuil, opacite, ajust]
                sorties = [out_over, out_mask, out_heat, out_err, err_col, verdict, out_files]
                img.change(analyser, entrees, sorties, api_name="analyser")
                btn.click(analyser, entrees, sorties)
                seuil.release(analyser, entrees, sorties)
                opacite.release(analyser, entrees, sorties)
                ajust.change(analyser, entrees, sorties)
                modele.change(lambda m: fi.MODELS[fi.LABEL_TO_KEY[m]]["thr"], modele, seuil).then(analyser, entrees, sorties)
                if TESTS:
                    gal.select(_pick(TESTS), None, img)
                if HORS:
                    gal2.select(_pick(HORS), None, img)

            with gr.Tab("⚖️ Comparer U-Net et DeepLab"):
                gr.Markdown("Même image, les deux modèles côte à côte (chacun avec son seuil recommandé). "
                            "L'image est celle choisie dans l'onglet précédent.")
                b2 = gr.Button("Comparer sur l'image courante", variant="primary")
                with gr.Row():
                    c1 = gr.Image(label="U-Net", height=300)
                    c2 = gr.Image(label="DeepLabV3+", height=300)
                ctxt = gr.Markdown()
                b2.click(comparer, [img, ajust], [c1, c2, ctxt], api_name="comparer")
    return demo


demo = build_ui()

if __name__ == "__main__":
    demo.launch(allowed_paths=[str(EXPORT_ROOT), str(ROOT)], theme=THEME, css=CSS)