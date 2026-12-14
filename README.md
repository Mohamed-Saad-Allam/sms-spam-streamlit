# SMS Spam Detection

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e.svg)](LICENSE)
[![Live app](https://img.shields.io/badge/Live%20app-streamlit.app-22c55e?logo=streamlit&logoColor=white)](https://spam-detecting.streamlit.app/)

A spam / ham classifier for SMS messages, built with scikit-learn and served as a Streamlit app.
Six models are compared on one fixed split, the best one is shipped and calibrated at load time, and
every number the app shows comes from that run.

## Table of contents

- [Data](#data)
- [Results](#results)
- [Chosen model](#chosen-model)
- [How to run](#how-to-run)
- [Project structure](#project-structure)
- [Artifacts](#artifacts)
- [Links](#links)

## Data

UCI SMS Spam Collection, dataset 228: <https://archive.ics.uci.edu/dataset/228/sms+spam+collection>

| Step | Rows |
| --- | --- |
| Raw messages in `data/SMSSpamCollection` | 5572 |
| Duplicate rows removed | 403 |
| Cleaned messages used | 5166 (4513 ham / 653 spam) |
| Train / test split (stratified, fixed indices) | 4132 / 1034 |

Duplicates are removed before the split, so the same message can never sit on both sides.
The split is stored in `data/common_split_indices.npz` and reused by every experiment.

**Cleaning:** lowercase, strip ASCII punctuation, drop English stopwords except `not`, `no`, `nor`.
**Features:** TF-IDF, 8242 features.

## Results

All six models trained and scored on the same 1034 test messages of the fixed split.
Spam is the positive class.

| Model | TP | FP | TN | FN | Sensitivity | Specificity | Precision | F1 | Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **LinearSVC** | 118 | 3 | 900 | 13 | **0.9008** | 0.9967 | 0.9752 | **0.9365** | **0.9845** | **0.9936** |
| RandomForest | 106 | 1 | 902 | 25 | 0.8092 | 0.9989 | 0.9907 | 0.8908 | 0.9749 | 0.9859 |
| MultinomialNB | 98 | 0 | 903 | 33 | 0.7481 | 1.0000 | 1.0000 | 0.8559 | 0.9681 | 0.9813 |
| DecisionTree | 90 | 27 | 876 | 41 | 0.6870 | 0.9701 | 0.7692 | 0.7258 | 0.9342 | 0.8286 |
| LogisticRegression | 85 | 4 | 899 | 46 | 0.6489 | 0.9956 | 0.9551 | 0.7727 | 0.9516 | 0.9913 |
| KNN | 79 | 0 | 903 | 52 | 0.6031 | 1.0000 | 1.0000 | 0.7524 | 0.9497 | 0.9444 |

Also measured on the same split: soft voting over five models, stacking with LogisticRegression as the
meta model and bagging over 50 trees (best sensitivity 0.9084, stacking), a grid search over `C` scored by
F1, a threshold sweep from 0.1 to 0.9, and train vs test gaps for every model. Those tables live in the
app's Comparisons tab, and they are the recorded output of the Task 3 notebook, not values computed when
the page loads.

## Chosen model

**LinearSVC on TF-IDF**, calibrated with `CalibratedClassifierCV` so the app can show a probability,
with a decision threshold of **0.40**.

Among the six single models it is first on accuracy (0.9845), sensitivity (0.9008), F1 (0.9365) and
ROC-AUC (0.9936). MultinomialNB and KNN reach a perfect specificity and precision of 1.0000, but they
miss far more spam (33 and 52 false negatives against 13), and a missed spam is the expensive mistake
here. Stacking goes one step further on this test split (sensitivity 0.9084, F1 0.9444, 12 false
negatives), but it is five models plus a meta model for a single false negative, and its ROC-AUC is
lower than the single model's (0.9925 against 0.9936), so the app ships the single LinearSVC.
0.40 is the threshold with the highest F1 on the sweep (0.9466, at sensitivity 0.9466 and
specificity 0.9922).

## How to run

```bash
git clone https://github.com/Mohamed-Saad-Allam/sms-spam-streamlit.git
cd sms-spam-streamlit

pip install -r requirements.txt
streamlit run app.py
```

The app opens on <http://localhost:8501>.

## Project structure

```
sms-spam-streamlit/
├── app.py                      # the Streamlit app, 5 tabs
├── requirements.txt
├── .streamlit/
│   └── config.toml             # dark theme
├── data/
│   ├── SMSSpamCollection       # raw UCI file
│   ├── data_set_clean.csv      # cleaned dataset used by the app
│   └── common_split_indices.npz# fixed train/test indices
├── artifacts/
│   ├── tfidf_vectorizer.pkl    # fitted TF-IDF vectorizer
│   └── model/
│       └── best_model.pkl      # saved LinearSVC
└── docs/
    └── screenshots/
```

The app reads `data/` and `artifacts/` and computes the prediction live. The comparison tables and
the curves are stored inside `app.py` as constants taken from the project runs.

## Artifacts

Each saved file has exactly one writer in the project folder:

| File | Written by | Read by |
| --- | --- | --- |
| `data/data_set_clean.csv` | `index.ipynb` (Task 1) | Task 2, Task 3, the app |
| `data/common_split_indices.npz` | `index.ipynb` (Task 1) | Task 2, Task 3, the app |
| `artifacts/tfidf_vectorizer.pkl` | `index.ipynb` (Task 1) | Task 2, Task 3, the app |
| `artifacts/model/best_model.pkl` | `Task3_Full_Version_with_sections.ipynb` | the app |

Task 3 loads the vectorizer that Task 1 saved and does not save it again, so that file is written once and never overwritten by a second notebook. The app only reads these files and never writes them.

## Links

- **Live app:** <https://spam-detecting.streamlit.app/>
- **Project folder** (notebooks, data, artifacts): <https://drive.google.com/drive/folders/1NnSOC7TLNLjuupZfNc_DKjdUT9HHqhjo>

## License

Released under the MIT License. See [LICENSE](LICENSE).

---

Machine Learning course project, 2026.
