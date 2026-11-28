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

Paths are set in `src/drrel/config.py`, or with the environment variable `DRREL_DATA`.

## Structure

```
src/drrel/config.py     paths, column names, seeds, split fractions
src/drrel/labels.py     common label format, referable DR and STDR definitions
src/drrel/splits.py     patient-level splits
scripts/check_schema.py prints column names and value counts only (no rows)
scripts/make_splits.py  creates the splits and prints aggregate checks
```

## Definitions

- Referable DR: ICDR grade 2 or higher, or macular edema.
- Sight-threatening DR (STDR): ICDR grade 3 or higher, or macular edema.

## Rules for this repository

- No images, labels, splits or per-image predictions in git (see `.gitignore`).
- Scripts print aggregate numbers only.
