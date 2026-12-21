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

### Limits and comparison with the FRED paper
- The FRED authors report poor generalisation of existing methods across locations. As we read the paper, their
  segmentation benchmark trains on Mount Cotton and tests on the other four locations; **our protocol is different**
  (same 5 locations in train and test, later frames in test), so the numbers are **not comparable**. Reproducing their
  protocol is planned.
- An older leave-one-site-out run (5 epochs, earlier protocol) gave a mean IoU of about 0.35–0.39: lower than the table above.
- On a small set of web photos outside FRED, an earlier 10-epoch version detected only part of the floods. The final
  25-epoch models were not re-evaluated on that set.
- Few locations (5), consecutive near-identical frames, shallow rural floods in Queensland.

## Install and run the app
```bash
python -m venv fred_env
fred_env\Scripts\activate          # Windows (Linux/macOS: source fred_env/bin/activate)
pip install -r requirements.txt
python app.py                      # then open http://127.0.0.1:7860
```
Put the weights in `weights/`: `deeplab_A25_s1.pt`, `unet_A25_s0.pt` and `config_25ep.json`
(download link: see *Weights* below). Both were chosen by **validation** score among the 3 seeds, not by test score.

**Weights.** The `.pt` files (~90 MB each) are not committed; they are attached to the GitHub Release of this repository.

**Examples in the interface (optional).** FRED images are not redistributed here (gated dataset). To get clickable
FRED *test* examples with their true masks, run `training/export_test_examples.py` on Kaggle (it needs your own Hugging
Face token as a Kaggle secret), unzip the result into `tests_fred/` next to `app.py`. The app then shows IoU/Dice and an
error map against the ground truth. A `hors_fred/` folder can hold other photos (no ground truth).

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
weights/                             config_25ep.json (weights as release assets)
results/                             figures and tables
```
The training scripts were written as Kaggle notebook cells (GPU, Hugging Face token stored as a Kaggle secret).

## Citation
Malone, C., Demmel, S., Glaser, S. *FRED: A Multi-Modal Autonomous Driving Dataset for Flooded Road Environments.*
arXiv:2605.22018 (2026). Dataset licence CC BY-NC-SA 4.0.
