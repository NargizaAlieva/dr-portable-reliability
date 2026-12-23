# Reliability of DR screening models on portable fundus images

Code for the bachelor thesis *Evaluating the Reliability of Deep Learning Models for
Diabetic Retinopathy Screening on Portable Fundus Images* (Nargiza Alieva,
Ala-Too International University, supervisor Ms. Azhar Kazakbaeva).

Models are trained on tabletop images (BRSET) and evaluated on handheld images
(mBRSET). The study measures how sensitivity changes at a transferred threshold,
how many labeled local images are needed to restore it, and whether rejecting
unreliable images helps.

## Data

The data are **not** included and must never be committed.
Both datasets are available on PhysioNet after credentialing:

- BRSET v1.0.2: https://doi.org/10.13026/mysn-8b26
- mBRSET v1.0: https://doi.org/10.13026/qxpd-1y65

Expected local layout (ignored by git):

```
data/raw/BRSET/1.0.2/label_brset.csv
data/raw/BRSET/1.0.2/fundus_photos/
data/raw/mBRSET/labels_mbrset.csv
data/raw/mBRSET/images/
```

Paths are set in `src/drrel/config.py`, or with the environment variables
`DRREL_DATA`, `DRREL_PROCESSED` and `DRREL_OUTPUT`.

## Structure

```
src/drrel/config.py            paths, column names, seeds, preprocessing and training settings
src/drrel/labels.py            common label format, referable DR and STDR definitions
src/drrel/splits.py            patient-level splits
src/drrel/preprocess.py        crop to the field of view, 224 x 224, common mask for all cameras
src/drrel/dataset.py           images and labels for training and prediction
src/drrel/models.py            ResNet-50, ViT-B/16, DINOv3 and RETFound
src/drrel/train.py             class-weighted BCE, AdamW, early stopping on validation AUC
src/drrel/metrics.py           sensitivity, specificity, missed STDR, ECE, bootstrap intervals
src/drrel/recalibration.py     new threshold, Platt, temperature scaling, prevalence correction
src/drrel/rejection.py         rejection by quality, uncertainty and at random
src/drrel/adapt.py             fine-tuning on a local sample with 4-fold cross-fitting
scripts/check_schema.py        prints column names and value counts only (no rows)
scripts/make_splits.py         creates the splits and prints aggregate checks
scripts/preprocess_images.py   preprocesses all images once (data/processed)
scripts/strip_retfound.py      keeps only the encoder weights of the RETFound checkpoint
scripts/train.py               trains one model with one or more seeds
scripts/evaluate.py            RQ1 and RQ2, transfer at the fixed threshold and S(n, m) curves
scripts/evaluate_rejection.py  RQ3, rejection at equal rejection rates
scripts/evaluate_extra.py      equal specificity, camera, diabetes, grade and quality subgroups, patient rule, referral burden
scripts/compare_models.py      paired differences between models on the same patients
scripts/make_figures.py        figures from the aggregate results
scripts/finetune_local.py      fine-tuning compared with a new threshold on the same local images (docs/finetune_plan.md)
notebooks/train.ipynb          training and evaluation in Google Colab
app/photo.py                   checks that the file is a readable retinal photo
app/inference.py               runs the DR ensemble and the quality classifier
app/gradcam.py                 draws a map for photos with signs of DR: Grad-CAM for ResNet-50, blur map for DINOv3
app/decision.py                refer, retake or no referral
app/server.py                  local web server of the prototype
app/static/                    page for the nurse
scripts/check_prototype.py     compares the prototype with the saved predictions
```

## Steps

```
python scripts/make_splits.py
python scripts/preprocess_images.py --workers 4 --zip
python scripts/train.py --model resnet50 --seeds 0 1 2 3 4
python scripts/train.py --model vit_b16 --seeds 0 1 2 3 4
python scripts/train.py --model dinov3 --seeds 0 1 2 3 4
python scripts/train.py --model retfound --seeds 0 1 2 3 4 --retfound-weights RETFound_encoder.pth
python scripts/train.py --task quality --model resnet50 --seeds 0
python scripts/train.py --model resnet50 --subset 10 --seeds 0 1 2
python scripts/evaluate.py --runs resnet50_n100_s0 resnet50_n100_s1 resnet50_n100_s2 resnet50_n100_s3 resnet50_n100_s4 --name resnet50
python scripts/evaluate_rejection.py --runs resnet50_n100_s0 resnet50_n100_s1 resnet50_n100_s2 resnet50_n100_s3 resnet50_n100_s4 --quality-run quality_resnet50_n100_s0 --name resnet50
python scripts/compare_models.py --models dinov3 resnet50 vit_b16 retfound
python scripts/make_figures.py --eval resnet50 --rejection resnet50
python scripts/make_figures.py --learning
```

The notebook runs the full set of experiments in this order. A finished run is skipped
when a training command is repeated. Each model uses the input normalization of its
pretrained weights.

## Definitions

- Referable DR: ICDR grade 2 or higher, or macular edema.
- Sight-threatening DR (STDR): ICDR grade 3 or higher, or macular edema.

## Rules for this repository

- No images, labels, splits or per-image predictions in git (see `.gitignore`).
- Scripts print aggregate numbers only.

## Prototype

The weights are not included. Put the runs named in `app/cameras.json` into `outputs/runs/`, then start the server
and open http://127.0.0.1:8000.

```
python -m uvicorn app.server:app
```

The prototype uses DINOv3 by default. Its thresholds were made and checked with:

```
python scripts/export_thresholds.py --runs dinov3_mvp_s0 dinov3_mvp_s1 dinov3_mvp_s2 dinov3_mvp_s3 dinov3_mvp_s4 --quality-run quality_resnet50_n100_s0
python scripts/check_prototype.py
```

ResNet-50 is the faster option. To use it, set the environment variable `DRREL_CAMERAS=cameras_resnet50.json` and start the server.

This is a research prototype, not a medical device.
