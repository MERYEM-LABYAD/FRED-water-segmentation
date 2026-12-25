# Water-on-road segmentation on FRED

Binary semantic segmentation (**water vs. everything else**) on front-camera road images, with a Gradio demo app.
Course project, module *Systèmes intelligents* (EMG Rabat, Génie Informatique).

> **Study project, not a safety tool.** The models were trained on FRED (Queensland, Australia) only.
> On photos from other sources (web photos of floods) they are weak and miss large water areas.
> Never use them to decide whether to drive.

## Data
- **FRED** — Malone, Demmel, Glaser (QUT), arXiv 2605.22018. Hugging Face: `CMalone-Jupiter/FRED` (gated: accept the
  conditions and use your own read token). Licence **CC BY-NC-SA 4.0** (non-commercial, share-alike, cite the paper).
  Dev kit: <https://github.com/AVR3-Training-Centre/python-FRED> (BSD-3).
- Used: **front camera + labels of the flooded sequences** (5 sequences, one per location: Cambogan, Dairy Creek,
  Holmview, Mount Cotton, Pullenvale). 2 674 image/label pairs. Not used: rear camera, LiDAR, IMU/GPS, dry runs.
- Masks: 0 = other, 1 = road, 2 = water. We keep **water (==2) vs. rest**.
- Images are resized to 640×384 and normalised with fixed ImageNet statistics.
- **Mount Cotton** has 1 442 usable pairs and is subsampled (1 frame out of 4) so that it does not dominate: 1 593 images used.
- **Split ("level A")**: each sequence is cut in **time order**: 70 % train / gap / 12 % validation / gap / remaining test.
  The gaps (max(2, 3 % of the sequence)) remove near-identical neighbouring frames between blocks.

| Set | Images | Share of the 1 593 used images | Water share (pixels) |
|---|---|---|---|
| train | 1 114 | 69.9 % | 5.95 % |
| validation | 188 | 11.8 % | 6.86 % |
| test | 203 | 12.7 % | 13.98 % |
| excluded in gaps | 88 | 5.5 % | – |

Per-sequence counts: `results/decoupage_par_sequence.csv` (produced by `training/report_tables_and_figures.py`).

## Models and training
U-Net and DeepLabV3+ (`segmentation_models_pytorch`), ResNet34 encoder initialised from ImageNet (starting point,
fine-tuned entirely on FRED), Dice + BCE loss, AdamW (lr 1e-4, wd 1e-4), cosine schedule, mixed precision, batch 8,
**25 epochs**, augmentation (flip, brightness/contrast, blur, shadow). The best epoch and the decision threshold are
chosen on the **validation** set; the test set is used once for scoring. **3 seeds** (0, 1, 2). Baseline: mean train
mask (position prior, no learning).

## Results (test, 203 images, mean ± std over 3 seeds)
| Model | IoU | Dice | Precision | Recall | False-positive rate (pixels) | IoU per image* | AP |
|---|---|---|---|---|---|---|---|
| Baseline (position prior) | 0.296 | 0.457 | 0.521 | 0.407 | 6.1 % | 0.290 | 0.438 |
| U-Net | 0.684 ± 0.045 | 0.812 ± 0.031 | 0.928 ± 0.013 | 0.722 ± 0.042 | 0.91 % ± 0.13 | 0.661 ± 0.017 | 0.838 ± 0.025 |
| DeepLabV3+ | 0.768 ± 0.068 | 0.867 ± 0.044 | 0.897 ± 0.025 | 0.840 ± 0.061 | 1.56 % ± 0.31 | 0.704 ± 0.049 | 0.928 ± 0.029 |

\* mean of per-image IoU, with IoU = 1 when an image has neither true nor predicted water (the convention described in
the FRED paper). The other IoU/Dice values are computed over all test pixels.

DeepLabV3+ finds more water (higher recall) and makes more false alarms than U-Net. It is ahead in every seed on the
pixel IoU, but with only 3 seeds and a large seed variability (DeepLabV3+ IoU 0.69–0.82) no formal statistical test
was done, and per image the two models are tied on one seed.

### Per site (test, mean over 3 seeds, IoU)
| Site | Test images | True water in test part | U-Net | DeepLabV3+ |
|---|---|---|---|---|
| Cambogan | 31 | 0.1 % | 0.695 | 0.587 |
| Dairy Creek | 35 | 12.1 % | 0.765 | 0.809 |
| Holmview | 52 | 22.8 % | 0.451 | 0.667 |
| Mount Cotton | 46 | 21.6 % | 0.924 | 0.912 |
| Pullenvale | 39 | 5.9 % | 0.652 | 0.638 |

Read with care: the test part is the *end* of each sequence, so the amount of water differs a lot between sites
(Cambogan's test part has almost no water, so its IoU rests on a few hundred pixels). **All 5 sites are also present in
training**: this table shows quality per site, not generalisation to an unseen site. Details: `results/tableau_par_site.csv`.

## Protocol B: train on one site, test on unseen sites
Requested by the supervisor as a second protocol, following the principle of the FRED paper benchmark. **New models**,
separate from level A (the level-A models saw all five sites, so testing them on "other sites" would not be honest).
- **Train / validation: Mount Cotton only**, in time order: 1 009 train / 43 gap / 173 validation / 43 gap; the last 174
  images are kept as a same-site reference. Water share: 14.4 % (train), 6.3 % (validation).
- **Test: 100 % of the four other sites** (Cambogan 233, Dairy Creek 280, Holmview 420, Pullenvale 299 = 1 232 images).
- Same architectures and configuration as level A (ResNet34, Dice + BCE, AdamW, 25 epochs, same augmentation), 3 seeds.
  The threshold is chosen on the Mount Cotton validation set (a fixed 0.5 is also reported). Baseline: mean Mount Cotton train mask.
- Main metric: **IoU per image, empty = 1** (same convention as the paper).

| IoU per image (mean ± std, 3 seeds) | Cambogan | Dairy Creek | Holmview | Pullenvale | Mean of the 4 | Mount Cotton (end, same site) |
|---|---|---|---|---|---|---|
| Baseline | 0.017 | 0.035 | 0.048 | 0.180 | – | 0.606 |
| U-Net | 0.099 ± 0.000 | 0.012 ± 0.020 | 0.200 ± 0.050 | 0.126 ± 0.039 | 0.109 ± 0.006 | 0.888 ± 0.006 |
| DeepLabV3+ | 0.129 ± 0.023 | 0.048 ± 0.049 | 0.236 ± 0.063 | 0.139 ± 0.038 | 0.138 ± 0.024 | 0.886 ± 0.008 |

With a fixed threshold of 0.5 the picture is the same (mean of the 4 sites: U-Net 0.099 ± 0.012, DeepLabV3+ 0.141 ± 0.027).
Pixel-level details (IoU, Dice, precision, recall, false-positive rate per site) are in the report.

**Reading.** A model trained on a single site does **not** generalise to unseen sites (about 0.89 on the known site, 0.11-0.14
on unseen ones). Recall on unseen sites is very low (U-Net 0-15 %, DeepLabV3+ 3-22 %) with few false alarms, except at Pullenvale.
At Pullenvale the mean-mask baseline (0.180) is above both models. The DeepLabV3+ vs U-Net difference (0.138 vs 0.109) is
small compared with the variability across seeds and sites (only 3 seeds): not established.

**Comparison with the paper (indicative only).** The paper reports, for DeepLabV3 + RAU trained on Mount Cotton, a mean IoU
of 31.1 / 6.9 / 18.8 / 18.0 % on Cambogan / Dairy Creek / Holmview / Pullenvale (their Table 3, to be re-checked in the PDF;
mean of the four: 18.7 %). Ours (DeepLabV3+): 12.9 / 4.8 / 23.6 / 13.9 % (mean 13.8 %). Same order of magnitude, but model,
settings and threshold selection differ: we do not claim to be better or worse. Both studies find that cross-site
generalisation is hard. Causes are not tested here (plausible: a single training scene type, different water appearance,
domain shift). Results: `results/B_resume_depuis_log.csv`, `results/fig_B_iou_par_lieu.png`, `results/fig_B_A_contre_B.png`.
Protocol B weights are not published (the Kaggle outputs of that run were lost; the numbers come from the run log).


### AutoML hyper-parameter search (FLAML + MLflow)
We tested whether an automatic search beats our hand-chosen DeepLabV3+ settings. FLAML searched learning rate, weight decay, Dice/BCE weight, augmentation probabilities and encoder (ResNet34/50) on **validation IoU only** (11 trials, 10 epochs, seed 0, tracked with MLflow). The best configuration was retrained for 25 epochs with 3 seeds and tested once on the 203 test images.

| DeepLabV3+ | IoU | Dice | Precision | Recall | IoU / image | AP |
|---|---|---|---|---|---|---|
| Manual (level A) | 0.768 ± 0.068 | 0.867 | 0.897 | 0.840 | 0.704 | 0.928 |
| AutoML (ResNet50) | 0.777 ± 0.012 | 0.874 | 0.906 | 0.845 | 0.708 | 0.937 |

The +0.009 IoU difference is far below the seed-to-seed spread of the manual setting, so **we do not claim an improvement**. The best configuration also uses a larger encoder, and the manual reference comes from an earlier run. The released v1.0 weights are unchanged. Code: `training/automl_flaml.py`; results: `results/automl/`.

AutoML (FLAML + MLflow)
11 short DeepLabV3+ trials (validation only). Best trial: val IoU 0.758 vs 0.754 for the manual setting; final test IoU 0.777 ± 0.012 vs 0.768 ± 0.068 (3 seeds). No demonstrable gain, so the manual v1.0 weights are kept. Files: training/automl_flaml.py, results/automl/.

Local photos (Morocco), preliminary
25 phone photos (8 with water, 17 without; 2 places, 1 annotator) were used as an extra test. Photos are NOT published (privacy). Without retraining, both models detect almost no water (DeepLabV3+ recall 0.04, AP 0.12; no-skill AP 0.09). After fine-tuning DeepLabV3+ on the photos (4 contiguous blocks, 3 seeds, held-out block): IoU 0.22 ± 0.09, recall 0.35, precision 0.48, AP 0.30, but also more false alarms (4.8 % of non-water pixels vs 0.9 %). Both places appear in training and test, so this shows adaptation, not generalisation to a new place. Script: training/maroc_finetune_cv.py; results: results/maroc/.

### Limits
- Level A: **all 5 sites are in train and test** (later frames in test): it measures new images of known sites, not unseen sites.
- Few sites (5), consecutive near-identical frames, shallow rural floods in Queensland; only 3 seeds, no formal statistical test.
- An older leave-one-site-out run (5 epochs, earlier protocol, 4 sites in training) gave a mean IoU of about 0.35-0.39; protocols differ,
  so it only suggests that the variety of training sites matters.
- On a small set of web photos outside FRED, an earlier 10-epoch version detected only part of the floods. The final
  25-epoch models were not re-evaluated on that set.
- Not a safety system: no alert logic or navigation is implemented.
- The final models were also measured on 25 local photos (see above): without fine-tuning they detect almost no water.

## Install and run the app
```bash
python -m venv fred_env
fred_env\Scripts\activate          # Windows (Linux/macOS: source fred_env/bin/activate)
pip install -r requirements.txt
python app.py                      # then open http://127.0.0.1:7860
```
Training scripts (run on Kaggle) also need `pip install -r requirements-train.txt` (albumentations, scikit-learn);
they were run with the library versions of the Kaggle environment, which are not pinned here.fred_env\Scripts\activate          # Windows (Linux/macOS: source fred_env/bin/activate)

Put the weights in `weights/`: `deeplab_A25_s1.pt`, `unet_A25_s0.pt` and `config_25ep.json`
(download link: see *Weights* below). Both were chosen by **validation** score among the 3 seeds, not by test score.

**Weights.** Download `deeplab_A25_s1.pt` and `unet_A25_s0.pt` from the
[v1.0 release](https://github.com/MERYEM-LABYAD/FRED-water-segmentation/releases/tag/v1.0)
and put them in `weights/` next to `config_25ep.json`. Checksums (SHA-256):
- `deeplab_A25_s1.pt`: `9f25104be3fe7698a7b9d241c6cbab24f42956231b5e450d5ff30c21d4a13d0f`
- `unet_A25_s0.pt`: `a94f430c78c0e3eab192222371435c7a6f431e78d998a3d1da5dfa667a1cb53e`

Logic tests (no GPU/PyTorch needed): `python tests/test_logic.py`

## App features
Upload an image or click an example, choose the model (DeepLabV3+ default threshold 0.40, U-Net 0.60), adjust the
threshold, overlay opacity and fit mode; see the water overlay, mask, probability map and — for FRED test images — the
comparison with the true mask and an error map (green = correct, red = false alarm, orange = missed water). A tab
compares the two models on the same image. Mask, overlay and statistics can be downloaded. Unreadable or too small files
are rejected with a message.

## Repository layout
```
app.py                               Gradio interface
fred_infer.py                        preprocessing, inference, post-processing, exports
tests/test_logic.py                  logic tests
training/train_and_evaluate.py       data split, training (2 models x 3 seeds), evaluation, figures (Kaggle)
training/report_tables_and_figures.py tables per site, split documentation, PR curve, error maps, loss curves (Kaggle)
training/export_test_examples.py     exports 15 FRED test images + true masks for the app (Kaggle)
training/train_protocol_B.py         protocol B: train on Mount Cotton, test on the 4 other sites (Kaggle)
weights/                             config_25ep.json (weights as release assets)
results/                             figures and tables (level A and protocol B)
```
The training scripts were written as Kaggle notebook cells (GPU, Hugging Face token stored as a Kaggle secret).

## Citation
Malone, C., Demmel, S., Glaser, S. *FRED: A Multi-Modal Autonomous Driving Dataset for Flooded Road Environments.*
arXiv:2605.22018 (2026). Dataset licence CC BY-NC-SA 4.0.

Code licence: MIT (see LICENSE). FRED data: CC BY-NC-SA 4.0, not redistributed.