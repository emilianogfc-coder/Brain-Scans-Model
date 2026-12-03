# Brain Scans: tumor slice classifier

Flags MRI slices that contain a brain tumor. Each 2D slice is turned into a 512-number embedding by
[BiomedCLIP](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224) (frozen,
not retrained), and a small classifier (logistic regression or KNN) decides *tumor* / *no tumor*.

- **Trained on:** Medical Segmentation Decathlon BraTS (Task01), 484 glioma patients.
- **Tested externally on:** UCSF-PDGM, 495 glioma patients from a different hospital and scanner, never used for training.

## Results

| Model | Dataset | ROC AUC | Recall (tumor slices found) | Specificity (healthy slices cleared) | Accuracy |
|---|---|---|---|---|---|
| Logistic regression | BraTS test (48 patients) | 0.945 | 0.94 | 0.68 | 0.81 |
| Logistic regression | UCSF-PDGM (495 patients, external) | 0.917 (95% CI 0.908–0.926) | 0.95 | 0.55 | 0.75 |
| KNN (k = 21) | BraTS test (48 patients) | 0.953 | 0.96 | 0.66 | 0.81 |
| KNN (k = 21) | UCSF-PDGM (495 patients, external) | 0.89 | 0.95 | 0.49 | 0.72 |

With logistic regression, **99.8% of UCSF-PDGM patients (494 of 495) had at least one tumor slice flagged.**

- **Logistic regression is the recommended model.** KNN scores slightly higher on BraTS but drops more on
  the new hospital's scans, so logistic regression generalizes better.
- **Finding tumors carries over to a new hospital; clearing healthy slices less so.** Recall stays at
  0.94–0.95, while specificity falls from 0.68 to 0.55. Part of that gap is the new scanner; part is
  healthy slices right next to the tumor, which are hard on both datasets.
- **The decision threshold is set so that 95% of tumor slices are caught**, trading false alarms for
  fewer missed tumors. The tool is meant to **flag slices for a radiologist to review**, not to rule tumors out.

Each test uses 20 slices per patient (up to 10 with tumor, 10 without). Full numbers are in
`artifacts/metrics_<model>.json` (BraTS) and `artifacts/metrics_<model>_ucsf.json` (UCSF-PDGM).

## Requirements

- Python 3.11 or newer
- AWS credentials that can read the dataset bucket
- A GPU is recommended for step 1 (BiomedCLIP); training the classifier runs fine on CPU

## Setup

```bash
git clone https://github.com/emilianogfc-coder/Brain-Scans-Model.git
cd Brain-Scans-Model
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Create a `.env` file in the project root:

```bash
S3_BUCKET=your_bucket
S3_PREFIX=prefix_path
AWS_REGION=your_aws_region
```

### Data layout in S3

Both datasets use the same layout: one 4D NIfTI per patient (240 × 240 × 155 × 4, channels FLAIR, T1, T1-Gd, T2),
one mask per patient (0 background, 1 edema, 2 non-enhancing tumor, 3 enhancing tumor) and a `dataset.json` listing them.

```
<S3_PREFIX>/
├── dataset.json
├── imagesTr/  labelsTr/        # BraTS (MSD Task01)
└── external/
    ├── dataset.json
    ├── imagesTr/  labelsTr/    # UCSF-PDGM, converted to the same format
    └── imagesFU/  labelsFU/    # 6 follow-up scans, kept out of dataset.json
```

## How to run

All outputs are written to `artifacts/`.

### 1. Embed the training data

```bash
python -m brain_scans.embeddings
```

For each patient it picks up to 10 slices with tumor and 10 without, maps FLAIR / T1-Gd / T2 to RGB,
and embeds them with BiomedCLIP. Output: `artifacts/embeddings.parquet`.
Add `--limit 10` for a quick test on 10 patients.

### 2. Train and test the classifier

```bash
python -m brain_scans.train --model logreg      # or --model knn
```

Patients are split 80 / 10 / 10 (train / validation / test), so slices of one patient never end up in two
sets. The model is tuned with 5-fold cross-validation, retrained on train + validation, and scored once
on the test patients.
Outputs: `artifacts/classifier_logreg.joblib` and `artifacts/metrics_logreg.json`.

### 3. Embed the external dataset

```bash
S3_PREFIX=emiliano/projects/3D_brain_scans/Data/Brain/external \
  python -m brain_scans.embeddings --out artifacts/embeddings_ucsf.parquet
```

Setting `S3_PREFIX` on the command line overrides the value in `.env` for this run only.

### 4. Evaluate on the external dataset

```bash
python -m brain_scans.train --model logreg --external artifacts/embeddings_ucsf.parquet
```

Scores the model and threshold saved in step 2, with no retraining. It prints the classification report,
ROC AUC with a 95% confidence interval (patients resampled, not slices) and the share of patients flagged.
Output: `artifacts/metrics_logreg_ucsf.json`.

## Project structure

```
src/brain_scans/
├── config.py          # settings: S3 location, paths, preprocessing constants
├── data.py            # reading NIfTI files from S3, patient-level splits
├── preprocessing.py   # slice selection and MRI-to-RGB conversion
├── embeddings.py      # BiomedCLIP embeddings (step 1 and 3)
├── model.py           # classifiers: logistic regression, KNN
└── train.py           # training, evaluation and external evaluation (step 2 and 4)
```

## Notes and limitations

- **Edema counts as tumor.** A slice is labeled *tumor* if any part of the mask is non-zero, which matches
  the BraTS "whole tumor" region (tumor plus surrounding edematous / invaded tissue).
- **Every patient has a glioma.** The *no tumor* slices come from patients with a tumor elsewhere in the brain;
  the model has never seen a healthy brain, so results do not carry over to scans of people without tumors.
- **Scans must be preprocessed like BraTS** (skull-stripped, registered to the same template, 240 × 240 × 155).
  Raw clinical scans have not been tested.
- **Most false alarms are near the tumor.** On both datasets, healthy slices close to the tumor edge are
  flagged far more often than slices far from it.
- **Tumor segmentation** (where the tumor is, by region) is in development and will be added to `src/`.

## Data and licences

- **BraTS (MSD Task01):** Medical Segmentation Decathlon, CC BY-SA 4.0. http://medicaldecathlon.com/
- **UCSF-PDGM v5:** Calabrese et al., The Cancer Imaging Archive, CC BY 4.0. https://doi.org/10.7937/tcia.bdgf-8v37
