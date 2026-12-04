# CMP6202 – Customer Churn Prediction
**Student:** Sukhmandeep | **Student ID:** 2414555

## Research question
How effectively can supervised machine-learning classifiers identify customers labelled as having churned in the IBM Telco Customer Churn sample?

## Dataset
IBM Telco Customer Churn sample: 7,043 rows and 21 columns (including customer identifier and target). The target is `Churn` (Yes/No). The project downloads the CSV from IBM's public GitHub sample-data repository when the file is not present locally:
https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv

The dataset is also distributed through Kaggle. Check the source terms before redistribution. Do not upload customer-level data to a public repository unless permitted.

## Setup
Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/train.py
```

The first run requires internet access to download the dataset. Alternatively, download the CSV manually and save it as:
`data/raw/Telco-Customer-Churn.csv`

## Outputs
`outputs/model_metrics.csv` contains the test metrics for Logistic Regression, Decision Tree, Random Forest and tuned Random Forest. Figures are saved in `outputs/figures/`. The script also writes confusion matrices, ROC curves, permutation importance, predictions, descriptive statistics, missingness summaries and tuning parameters.

## Reproducibility and design
- Fixed random seed: 42.
- Stratified 80/20 train/test split.
- Preprocessing is fitted inside scikit-learn pipelines.
- Numeric missing values are median-imputed; categorical missing values are mode-imputed.
- Categorical features are one-hot encoded; numeric features are standardised.
- Random Forest hyperparameters are selected by five-fold stratified cross-validation on the training partition only.
- The test partition is reserved for final evaluation.

## Important limitations
The dataset is a cross-sectional sample rather than a sequence of dated customer observations. Results estimate classification performance for this dataset split; they do not establish prospective performance in a changing live population or causal effects of retention offers. Accuracy must be interpreted alongside recall, precision, F1 and ROC-AUC because churn classes are imbalanced.

## Before submission
Run the code in your own environment. Insert the actual output values into the report's clearly marked result fields, inspect the generated charts, and ensure that your interpretation matches your own results. Record your Python and package versions and follow your university's AI-use and academic-integrity policy.


## Figures included

- `outputs/figures/figure_1_workflow.png` — study workflow.
- `outputs/figures/figure_2_target_distribution.png` — published dataset class profile (verify against CSV).
- `outputs/figures/figure_3_model_pipeline.png` — conceptual model pipeline.

After running `python src/train.py`, use the generated EDA, ROC, confusion-matrix and feature-importance plots in the final report. The three figures above are explanatory illustrations, not evidence of model accuracy.

## Reproducibility and evidence

Run the experiment from the repository root:

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
python src/train.py
```

The first run downloads the IBM Telco Customer Churn CSV if it is not already present in
`data/raw/`. If downloading is unavailable, place the permitted CSV copy at the path
documented by the training script. Record the Python version (`python --version`) and
installed dependency versions (`pip freeze > requirements-lock.txt`) after a successful
run. Keep the random seed, split strategy and cross-validation configuration unchanged
when reproducing the reported experiment.

### Outputs to retain as assessment evidence

- `outputs/model_metrics.csv` — held-out test metrics for each model.
- `outputs/best_parameters.json` — selected Random Forest hyperparameters.
- `outputs/test_predictions.csv` — test-set predictions and actual labels.
- `outputs/figures/` — EDA plots, model comparison, ROC curves, confusion matrices
  and permutation feature-importance visualisations.

Only report numerical findings that are present in the generated outputs. Discuss
precision and recall alongside accuracy because churn is the minority class. Do not
include a dataset file in a public repository unless its licence and terms permit it;
otherwise provide the original source and download instructions.

### Suggested repository layout

```text
CMP6202-Customer-Churn/
├── README.md
├── requirements.txt
├── requirements-lock.txt       # generated after successful environment setup
├── .gitignore
├── data/raw/                   # dataset, if redistribution is permitted
├── src/train.py
├── outputs/
│   ├── model_metrics.csv
│   ├── best_parameters.json
│   ├── test_predictions.csv
│   └── figures/
└── docs/methodology.md
```
