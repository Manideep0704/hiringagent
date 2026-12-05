# Iris Classification with Logistic Regression

A reproducible beginner ML project using Pandas and Scikit-learn to predict
Iris species from four flower measurements.

## Run

Tested with Python 3.11.9. From the repository directory:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py
python -m unittest -v
```

The dataset is bundled with Scikit-learn; training requires no download.
Running the script regenerates all files in `results/`.

## Dataset and method

- Load Scikit-learn's standard Iris dataset into a Pandas DataFrame: 150 rows,
  four numeric features (sepal length/width and petal length/width, in cm),
  and three balanced species classes (50 each).
- Audit missing values: the supplied dataset has **0**. Include a median
  imputer so missing numeric inputs can be handled without deleting rows.
- Use a stratified 80/20 split: 120 training and 30 test samples, with
  10 test samples per class. Fix `random_state=42` for reproducibility.
- Fit a pipeline of `SimpleImputer(strategy="median")`, `StandardScaler`,
  and `LogisticRegression(max_iter=1000, random_state=42)`.
  Imputation medians and scaling statistics are learned only from training
  data; the held-out set is transformed using those same fitted values.
- Evaluate once on the held-out set using accuracy and a confusion matrix.
  No hyperparameter selection uses the test data.

## Findings

**Test accuracy: 93.33% (28 of 30 correct).**

Rows represent actual species; columns represent predicted species:

| Actual / Predicted | setosa | versicolor | virginica |
|---|---:|---:|---:|
| setosa | 10 | 0 | 0 |
| versicolor | 0 | 9 | 1 |
| virginica | 0 | 1 | 9 |

![Test confusion matrix](results/confusion_matrix.png)

All setosa test samples were classified correctly. One versicolor was
predicted as virginica and one virginica as versicolor. This suggests the
model separates setosa well on this split, while the other two classes are
harder to distinguish. A constant-class prediction would achieve 33.33%
on this balanced test set.

This is a small, clean benchmark and only one split: each test error changes
accuracy by 3.33 percentage points. The score does not establish performance
on new real-world flower measurements. A useful extension is stratified
cross-validation on training data, reserving the test set for final evaluation.
Because Iris contains no missing values, imputation is included and checked
with synthetic missing inputs, but its effect on real missing data is not
measured here.

## Files

- `train.py`: dataset loading, preprocessing, training, evaluation, and plotting.
- `test_pipeline.py`: checks prediction with missing inputs and verifies that
  prediction does not change fitted preprocessing statistics.
- `requirements.txt`: exact versions of the three direct dependencies.
- `results/metrics.json`: accuracy, class order, matrix, and per-class report.
- `results/predictions.csv`: test predictions with original dataset row indices.
- `results/confusion_matrix.png`: evaluation visualization.

## GitHub submission

Create an empty GitHub repository named `iris-ml-classification` and upload
these project files, including the `results` directory. Submit the resulting
repository URL and ensure the evaluator has access. A local ZIP is provided
for convenience; extract it before uploading. No published repository URL
is claimed in this README.
"# hiringagent" 
