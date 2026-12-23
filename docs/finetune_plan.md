# Plan: fine-tuning on local images compared with recalibration

Written on 22 December 2026, before any fine-tuning run. This is an additional analysis that was planned after the first results on the mBRSET test set were known. It will be reported as post hoc.

## Question

A clinic has n labeled images from its portable camera. Is it better to use them to fine-tune the model, or only to choose a new threshold? The comparison is made with the same labeled images in each repetition.

## Data

- Labeled samples are drawn from the graded images of the mBRSET recalibration pool, as in RQ1. Each sample consists of whole patients (`sample_patients` in `src/drrel/recalibration.py`).
- Sample sizes: about 50, 100, 200 and 400 images. The size of 25 images is left out, because it often contains fewer than two patients with referable DR, and four folds cannot be formed.
- Repetitions: 20 for each size. Fewer than in RQ1 (100), because each repetition trains four models.
- The samples are drawn with a fixed seed (0).

## Methods compared

All methods use the same labeled sample in a repetition.

1. **Threshold, one model.** The base model (DINOv3, `dinov3_mvp_s0`) is not changed. The threshold is the highest value at which the sensitivity on the sample is at least the target.
2. **Threshold, ensemble.** The same, with the mean logit of the five DINOv3 models used in the prototype (`dinov3_mvp_s0` to `s4`).
3. **Fine-tuning.** The base model is fine-tuned on the sample with 4-fold cross-fitting. Patients are split into four folds, stratified by referable DR. Four models are trained, each on three folds. Each model predicts the patients of the fold it did not see. The threshold is chosen on these out-of-fold logits in the same way as in method 1. New images are scored with the mean logit of the four models.

Fine-tuning settings: all layers trained, AdamW, weight decay 0.05, class-weighted binary cross-entropy (weights from the sample), gradient clipping at 1, the same image augmentation as in the main training. The learning rate and the number of optimizer steps are chosen in the development stage below and then fixed.

Probabilities for the ECE are obtained with Platt scaling fitted on the labeled sample (on the out-of-fold logits for method 3).

If a sample has fewer than two patients with referable DR, the repetition is counted as a failure for all methods.

## Development stage (recalibration pool only)

- Grid: learning rate 1e-5 and 3e-5, 50 and 150 optimizer steps.
- Sizes 50 and 200, 3 repetitions each.
- Evaluation on the pool patients that are not in the sample. The mBRSET test set is not used.
- Choice: the setting with the highest median AUC of the fine-tuned scores on these patients. If two settings differ by less than 0.005, the one with fewer steps is chosen.
- The chosen setting is written into this file, with the date, before the test run.

## Final run (mBRSET test set, once)

- All four sizes, 20 repetitions, threshold aimed at 90% (main) and 95% (additional) on the sample.
- Outcomes on the test set, at the image level and at the patient level (a patient is referred if at least one image is positive):
  - main: specificity, together with the share of repetitions with a sensitivity of at least 90%;
  - also: sensitivity, missed sight-threatening DR, referral rate, ECE and AUC.
- Paired difference in specificity between method 3 and methods 1 and 2 in each repetition, reported as the median and the 5th and 95th percentiles over repetitions.

## What counts as a benefit

Fine-tuning is considered better than the threshold if, at the patient level and the 90% target, the median paired difference in specificity is at least 0.10, and its share of repetitions with a sensitivity of at least 90% is not more than 0.05 lower. Any other result is reported as it is.

## Limitations known in advance

- The pool and the test set come from the same campaign and the same camera.
- 20 repetitions give a rough picture of the variation, not a precise one.
- The repetitions overlap, because they are drawn from one pool.

## Chosen settings

Written on 23 December 2026, after the development stage and before the test run.

- Learning rate 1e-5, 50 optimizer steps.

Median image-level AUC on the pool patients outside the sample:

| Learning rate | Steps | about 50 images | about 200 images |
|---|---|---|---|
| no fine-tuning (one model) | - | 0.878 | 0.880 |
| 1e-5 | 50 | 0.862 | 0.874 |
| 1e-5 | 150 | 0.853 | 0.865 |
| 3e-5 | 50 | 0.833 | 0.855 |
| 3e-5 | 150 | 0.830 | 0.845 |

The chosen setting had the highest AUC at both sizes, and the difference from the next one was larger than 0.005. One of the three samples of about 50 images had fewer than two patients with referable DR, so the first column is based on two repetitions.

No setting improved the AUC of the base model on the pool. In these repetitions, the specificity at the 90% target was also lower after fine-tuning than with a new threshold. The test run is still done once as planned, and its result is reported whatever it is.

One correction was made to the code before the test run. The summary left out samples with fewer than two patients with referable DR. They are now counted as failures in the share of successful repetitions, as this plan states.
