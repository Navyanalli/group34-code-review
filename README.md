# Sensitivity-Focused Pneumonia Detection from Chest X-Ray Images

Deep-learning models that classify chest X-rays as **Normal** or **Pneumonia**, tested on a second, independent hospital dataset, with a Streamlit demo app. University of Hertfordshire group project, Group 34.

> **Educational research prototype only.** This is not a medical device and must never be used to diagnose, treat or make decisions about any patient.

## Project status

**In progress.** The saved training notebook contains results for the tuned run up to the end of ResNet50 training. An earlier, untuned run was completed and tested; its results are below.

| Stage | Status |
|:--|:--|
| Data download, audit, duplicate removal and patient-aware split | Done |
| Hyperparameter tuning, all five models | Done |
| Final training: custom CNN, ResNet50 | Done |
| Final training: DenseNet121, EfficientNetB0, CXR-FusionNet | Code written, no saved results yet |
| Internal and external test evaluation, KPI check | Done for the first run, pending for the tuned run |
| Streamlit app | Code written, needs the exported final model |

## Why sensitivity

Pneumonia is the largest infectious cause of death in children worldwide, and the radiologists needed to read chest X-rays are scarce in many places. A missed case is more harmful than a false alarm, so the project prioritises sensitivity while keeping specificity practical. Models trained at one hospital often perform worse elsewhere, so every model is also tested on data from other hospitals.

**Research question:** which of a custom CNN, ImageNet transfer learning and our own hybrid model gives the highest pneumonia sensitivity with specificity of at least 0.80, and how well does the best model generalise to an external hospital dataset?

## Data

| Set | Source | Normal | Pneumonia | Total |
|:--|:--|--:|--:|--:|
| Training | Mendeley `train` | 1,165 | 3,315 | 4,480 |
| Validation | Mendeley `train` | 183 | 543 | 726 |
| Internal test | Mendeley `test` | 234 | 387 | 621 |
| External test | POLCOVID | 452 | 342 | 794 |

Counts are after removing exact duplicates. No patient appears in more than one set. The X-rays are **not** stored in this repository; see [docs/README_data.md](docs/README_data.md) for sources, licences, access steps and ethics.

![Number of Normal and Pneumonia images in each dataset](reports/figures/class_distribution.png)

*Image counts before duplicates were removed.*

## Method

1. **Prepare:** remove SHA-256 duplicates, extract patient IDs and split Mendeley's training folder about 85/15, grouped by patient.
2. **Pre-process:** resize to 224 × 224 with three channels. Training images get small rotations, shifts, zooms and contrast changes, but no horizontal flips.
3. **Train five models** with class weights and early stopping on validation ROC-AUC:
   - **Custom CNN**, built from scratch
   - **ResNet50**, **DenseNet121** and **EfficientNetB0**, pre-trained on ImageNet, with head training followed by fine-tuning
   - **CXR-FusionNet**, our hybrid, which joins DenseNet121 and EfficientNetB0 features through a learned gate
4. **Tune** learning rate and dropout by grid search, plus batch size for the pre-trained and hybrid models, using the validation set only.
5. **Choose thresholds** on the validation set with Youden's index (sensitivity + specificity − 1).
6. **Evaluate** on both test sets, with 95% bootstrap confidence intervals and McNemar's tests on the internal set.
7. **Deploy** the model with the best validation ROC-AUC in the app.

## Results so far

### Tuned run: validation scores

These scores were used to choose settings. They are not test results.

| Model | ROC-AUC, default settings | ROC-AUC, tuned | Learning rate | Dropout | Batch size |
|:--|--:|--:|--:|--:|--:|
| Custom CNN | 0.9563 | 0.9812 | 0.0003 | 0.5 | 32 |
| ResNet50 | 0.9982 | 0.9982 | 0.001 | 0.3 | 32 |
| DenseNet121 | 0.9915 | 0.9925 | 0.001 | 0.2 | 32 |
| EfficientNetB0 | 0.9923 | 0.9923 | 0.001 | 0.3 | 32 |
| CXR-FusionNet | 0.9966 | 0.9981 | 0.0003 | 0.2 | 32 |

The pre-trained and hybrid models were tuned by training only their classification heads on frozen features. Tuning helped the custom CNN most and made little or no difference to the others. After final training, the best validation ROC-AUC was 0.9825 for the custom CNN and 0.9972 for ResNet50.

### First run: test results

The first run used default settings and the lowest threshold that kept validation specificity at 0.80.

| Model | Internal sensitivity | Internal specificity | Internal ROC-AUC | External sensitivity | External specificity | External ROC-AUC |
|:--|--:|--:|--:|--:|--:|--:|
| Custom CNN | 0.935 | 0.513 | 0.866 | 0.980 | 0.011 | 0.527 |
| ResNet50 | 1.000 | 0.551 | 0.988 | 0.939 | 0.265 | 0.681 |
| DenseNet121 | 1.000 | 0.500 | 0.992 | 0.936 | 0.257 | 0.678 |
| EfficientNetB0 | 1.000 | 0.701 | 0.989 | 0.942 | 0.296 | 0.672 |
| CXR-FusionNet | 1.000 | 0.637 | 0.992 | 0.924 | 0.277 | 0.679 |

**No model met every target.** The models found most pneumonia cases but raised too many false alarms, and performance dropped sharply on the external hospitals. This led to the change of threshold rule described under [Limitations](#limitations).

### Targets

| KPI | Target | First run | Tuned run |
|:--|:--|:--|:--|
| Sensitivity, internal test | ≥ 0.90 | Met by all five models | Pending |
| Specificity, internal test | ≥ 0.80 | Not met | Pending |
| ROC-AUC, internal test | ≥ 0.93 | Met by all except the custom CNN | Pending |
| ROC-AUC, external test | ≥ 0.80 | Not met | Pending |

## Team

| Member | Role |
|:--|:--|
| Arsalan Ataur Rehman | Project Coordinator (Team Leader) |
| Abbu Shaik | Data & Ethics Lead |
| Venkatesh Akurathi | CNN & Transfer Learning Lead |
| Mohammed Shoeb Akhtar | Hybrid & Optimisation Lead |
| Mohd Shahbaaz | Evaluation & Calibration Lead |
| Osman Hussain Mohammed | Application & QA Lead |
| Ravi Nadikota | Code Review Manager |

## Repository structure

```
├── app/
│   ├── app.py                        Streamlit app
│   └── .streamlit/config.toml        10 MB upload limit, usage statistics off
├── docs/README_data.md               Data sources, access, licences and ethics
├── notebooks/
│   ├── 01_model_training.ipynb       Data preparation, tuning, training and evaluation
│   └── 02_streamlit_app_colab.ipynb  Runs the app from Google Colab
├── reports/                          Tuning results and figures
├── tests/                            App and notebook tests
├── week3_plans/                      The six project plans
├── requirements.txt                  App dependencies
└── requirements-dev.txt              App dependencies plus test tools
```

## How to run

### Train the models

1. Get a Synapse access token by following [docs/README_data.md](docs/README_data.md).
2. Open `notebooks/01_model_training.ipynb` in Google Colab with a **GPU** runtime.
3. Run all cells and paste the token into the hidden prompt. The Mendeley download alone is 7.9 GB.
4. The last cell downloads `pneumonia_app_files.zip` (for the app), `project_outputs.zip` (models) and `reports_outputs.zip` (result tables).

### Run the app on your computer

The app needs the model files from `pneumonia_app_files.zip`, so finish training first. Use Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
unzip pneumonia_app_files.zip -d app
cd app
streamlit run app.py
```

TensorFlow must match the `tensorflow_version` in `app/models/app_config.json`. The saved run used 2.21.0.

To run the app without installing anything, use `notebooks/02_streamlit_app_colab.ipynb` in Colab.

### Run the tests

```bash
pip install -r requirements-dev.txt
flake8 app tests
pytest
```

The tests use a small stand-in model and random images, so they need no data or trained model. They check that the app works, not how accurate the real model is.

## Limitations

- Training data comes from children at one hospital, while the external set contains adults from several hospitals, so lower external performance is expected.
- The threshold rule was changed after a first run in which specificity on the internal test set fell to 0.50–0.70. Thresholds are still calculated from validation data only, but that choice was informed by a test result, so internal test scores may be slightly optimistic.
- Duplicate removal finds identical files only, not resized or recompressed copies.
- Labels may contain errors, and Mendeley has about three pneumonia images for every normal one.
- The models do not separate bacterial from viral pneumonia and do not detect COVID-19.
- The app's saliency map shows which pixels affected the prediction. It does not show where disease is.

## Changes from the original plans

The documents in `week3_plans/` record what was planned in Week 3. The implementation differs in these ways:

| Planned | Implemented |
|:--|:--|
| PyTorch | TensorFlow / Keras |
| Optuna search | Grid search |
| Highest sensitivity with specificity ≥ 0.80 | Youden's index |
| Grad-CAM heatmaps | Gradient saliency map |
| Focal loss comparison, temperature scaling, three seeds | Not implemented |
| 3,573 POLCOVID images | 794 images in the downloaded subsets |

## References

- Kermany, D. et al. (2018) *Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for Classification*, Mendeley Data, v3. [doi:10.17632/rscbjbr9sj.3](https://doi.org/10.17632/rscbjbr9sj.3)
- Kermany, D. et al. (2018) 'Identifying medical diagnoses and treatable diseases by image-based deep learning', *Cell*, 172(5), pp. 1122–1131. [doi:10.1016/j.cell.2018.02.010](https://doi.org/10.1016/j.cell.2018.02.010)
- POLCOVID dataset (2023) *Scientific Data*. [doi:10.1038/s41597-023-02229-5](https://doi.org/10.1038/s41597-023-02229-5)
- World Health Organization (2022) [*Pneumonia in children*](https://www.who.int/news-room/fact-sheets/detail/pneumonia) (fact sheet).
