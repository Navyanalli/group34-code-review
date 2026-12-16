# Data guide

The X-rays are not stored in this repository. `notebooks/01_model_training.ipynb` downloads them into `pneumonia_data/`, which Git ignores.

## Datasets

| | Mendeley Chest X-Ray, version 3 | POLCOVID |
|:--|:--|:--|
| Creators | Kermany et al. (2018), Guangzhou Women and Children's Medical Center | Consortium of Polish hospitals (2023) |
| Patients | Children aged 1–5, one hospital | Adults, several hospitals |
| Role | Training, validation and internal test | External test only |
| Classes used | Normal, Pneumonia | Normal, non-COVID pneumonia |
| Link | [rscbjbr9sj/3](https://data.mendeley.com/datasets/rscbjbr9sj/3) | [syn50877085](https://www.synapse.org/Synapse:syn50877085) |
| DOI | 10.17632/rscbjbr9sj.3 | 10.1038/s41597-023-02229-5 |
| Licence | CC BY 4.0 | CC BY, registered access through Synapse |

The OCT images in the Mendeley archive and the COVID-19 images in POLCOVID are not used.

## Getting access

**Mendeley:** the notebook downloads the archive (7.9 GB) automatically. If the download is refused, get the ZIP from the dataset page.

**POLCOVID:**

1. Create a free account at [synapse.org](https://www.synapse.org).
2. While signed in, open the [pneumonia](https://www.synapse.org/Synapse:syn50907664.1) and [normal](https://www.synapse.org/Synapse:syn50908745.1) subsets and accept any conditions of use.
3. Under **Account Settings → Personal Access Tokens**, create a token with **View** and **Download** permissions.
4. Paste the token into the notebook's hidden prompt. Never write it in a cell.

## Image counts

Counted from the downloaded files:

| Dataset | Folder | Normal | Pneumonia | Total |
|:--|:--|--:|--:|--:|
| Mendeley | `train` | 1,349 | 3,883 | 5,232 |
| Mendeley | `test` | 234 | 390 | 624 |
| POLCOVID | both subsets | 452 | 342 | 794 |
| **Total** | | **2,035** | **4,615** | **6,650** |

Removing exact duplicates leaves 6,621 images. The Mendeley total matches its documentation (5,856). The project plans expected 3,573 POLCOVID images, but the two downloaded subsets contain 794. The reason has not been confirmed.

## Labels and patient IDs

- Labels come from the folder names.
- Mendeley files are named `CLASS-PATIENT-IMAGE`, such as `NORMAL-6002769-0001.jpeg`. The middle number is the patient ID used to keep each child in one set.
- Each POLCOVID image is given its own ID, because that dataset is only used for testing.

## Ethics and data protection

- Both datasets are published in de-identified form. GDPR principles are still followed: research use only, restricted storage, no attempt to re-identify anyone, and deletion of local copies when the module ends.
- The project analyses existing public data. It recruits no participants and collects no new personal data.
- Both sources are cited, and their images are not redistributed. X-ray pictures have been removed from the saved notebook outputs.
- The app processes uploads in memory and does not save them.

## Before you commit

Never commit X-rays, trained models, access tokens or signed download links. Notebook outputs can contain all of these except models: the Mendeley download cell prints a signed link, and the preview cells draw X-rays. Clear those outputs first. `pytest` checks for common cases.
