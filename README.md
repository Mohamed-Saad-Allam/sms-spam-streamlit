# SMS Spam Detector (Streamlit)

Live demo of the SMS spam/ham classifier from the Machine Learning project.

- Model: LinearSVC on TF-IDF (unigram, 8242 features), trained on the cleaned UCI SMS Spam Collection.
- Split: fixed 80/20 stratified split (4132 train / 1034 test), shared through `data/common_split_indices.npz`.
- Threshold: 0.4 (best F1 on the validation sweep); the slider in the app changes it live.
- Confidence: `predict_proba` from a calibrated copy of the saved LinearSVC (5-fold sigmoid), fitted on the training split when the app loads.

Tabs:
1. **Prediction** - paste a message, pick the model and the threshold, press scan now.
2. **Data & preprocessing** - dataset facts, cleaning steps, class balance.
3. **Comparisons** - every comparison table from the project runs (task 1 dataset/split, task 3 model comparison, ensembles, train vs test, threshold sweep, GridSearch on C).

Every number is computed at run time from the saved project files (`data/`, `artifacts/`); nothing is hard-coded.
