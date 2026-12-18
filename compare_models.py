"""
COMP364 Final Project: Decision Tree vs. Neural Network
Authorship: Nam Nguyen
AI use: Initial version of this script generated with Claude (Anthropic).
        Then, Nam reviewed, used Claude and Codex for modifications to polish
        the experimental design, documented the code, and ran the experiments.

Dataset: UCI Adult (income >50K), fetched from OpenML. Mixed numeric and
categorical features, ~49k rows.
"""
# Import libraries
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

# Set random seed for reproducibility
SEED = 0

# Preparing the dataset
X, y = fetch_openml("adult", version=2, as_frame=True, return_X_y=True)

# Drop columns that may not be useful for prediction:
# "fnlwgt" is a weighting factor for survey sampling
# "education" is redundant since "education-num" already captures education level numerially
X = X.drop(columns=["fnlwgt", "education"])

num = X.select_dtypes("number").columns
cat = X.select_dtypes(exclude="number").columns
X = X.astype({c: object for c in cat})  # Cast categorical columns to object type for consistency

# Log-transform skewed numeric columns: capital-gain and capital-loss
skew = ["capital-gain", "capital-loss"]
num = [c for c in num if c not in skew]

prep = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer()), ("sc", StandardScaler())]), num),
    ("skew", Pipeline([("log", FunctionTransformer(np.log1p)), ("sc", StandardScaler())]), skew),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="Missing")),    # Fill missing values with "Missing"
                      ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat),
])

# Creating labels
y = (y == ">50K").astype(int)

# Splitting datatset into training and test sets
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

# Fit and transform the training set, then only use the learned transformations
# to transform the test set, avoiding data leakage
X_fit_raw, X_val_raw, y_fit, y_val = train_test_split(
    X_tr, y_tr, test_size=0.2, stratify=y_tr, random_state=SEED)

# Fit preprocessing on the fit set only, then apply the learned transformations
# to the validation set, so no validation information leaks into preprocessing
X_fit = prep.fit_transform(X_fit_raw)
X_val = prep.transform(X_val_raw)


# Inspect the dataset - Commentted out to avoid cluttering terminal output - Uncomment if needed
# print("Dataset shape:", X.shape)
# print("\nFirst five rows:")
# print(X.head().to_string())

# print("\nColumn types:")
# print(X.dtypes)

# print("\nMissing values per column:")
# print(X.isna().sum())

# print("\nIncome counts:")
# print(y.value_counts())

# print("\nIncome proportions:")
# print(y.value_counts(normalize=True).round(3))

# print("\nNumeric column summary:")
# print(X.describe().T)

# print("\nCategorical column summary:")
# print(X.describe(include="object").T)

################ END OF FP1 ################

# Define the evaluation function
def evaluate(model, n=None, X_val=X_val, y_val=y_val):
    """Fit on the first n rows of the fit set; score on train subset and validation set."""
    n = n or X_fit.shape[0]
    t = time.perf_counter()
    model.fit(X_fit[:n], y_fit.iloc[:n])
    secs = time.perf_counter() - t
    p_tr, p_val = model.predict(X_fit[:n]), model.predict(X_val)
    return dict(train_acc=accuracy_score(y_fit.iloc[:n], p_tr),
                val_acc=accuracy_score(y_val, p_val),
                f1=f1_score(y_val, p_val),
                train_s=secs)


# Experiment 1: Capacity Sweep (scored on the validation set)

# Majority-class baseline (predicts the most frequent class for every row)
baseline = evaluate(DummyClassifier(strategy="most_frequent"))
print("Majority-class baseline:", {k: round(v, 4) for k, v in baseline.items()})

# Experiment with different hyperparameters for Decision Tree and MLP
depths = [1, 2, 3, 5, 8, 12, 20, None]              # From 1 to unlimited depth (None) for Decision Tree
widths = [2, 4, 8, 16, 32, 64, 128, 256, 512]       # From 2 to 512 (FP3 update from 128) hidden units for MLP
seeds = [0, 1, 2, 3, 4]                             # Test different seeds for MLP to account for randomness in weight initialization

dt_df = pd.DataFrame([{"param": d, **evaluate(DecisionTreeClassifier(max_depth=d, random_state=SEED))}
                      for d in depths])

nn_runs = pd.DataFrame([{"param": w, "seed": s,
                         **evaluate(MLPClassifier((w,), max_iter=200, early_stopping=True, random_state=s))}
                        for w in widths for s in seeds])

# We need to account for MLP randomness in weight initialization,
# so we report the mean and standard deviation
nn_df = nn_runs.drop(columns="seed").groupby("param").agg(["mean", "std"])

print("Decision tree (param = max_depth)\n", dt_df.round(4), "\n")
print("MLP (param = hidden units; mean/std over 5 seeds)\n", nn_df.round(4), "\n")

# Best settings by validation f1 score
best_d = depths[int(dt_df["f1"].idxmax())]
best_w = nn_df[("f1", "mean")].idxmax()
print("Best tree depth:", best_d, "| Best MLP width:", best_w)

################ END OF FP2 ################

# Experiment 2: Learning Curves
sizes = [250, 500, 1000, 2500, 5000, 10000, X_fit.shape[0]]
lc_seeds = [0, 1, 2]

rows = []
for n in sizes:
    rows.append({"n_train": n, "model": "tree", "seed": np.nan,
                 **evaluate(DecisionTreeClassifier(max_depth=best_d, random_state=SEED), n)})
    for s in lc_seeds:
        rows.append({"n_train": n, "model": "mlp", "seed": s,
                     **evaluate(MLPClassifier((best_w,), max_iter=200, early_stopping=True, random_state=s), n)})

lc = (pd.DataFrame(rows).drop(columns="seed")
        .groupby(["n_train", "model"]).mean().reset_index())
piv = lc.pivot(index="n_train", columns="model", values=["train_acc", "val_acc", "f1"])
print(piv.round(4))

# Plot 1: capacity sweep (train vs. validation accuracy and validation F1)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
x = range(len(depths))
ax[0].plot(x, dt_df["train_acc"], "o--", label="Train accuracy")
ax[0].plot(x, dt_df["val_acc"], "o-", label="Validation accuracy")
ax[0].plot(x, dt_df["f1"], "o-", label="Validation F1")
ax[0].set_xticks(list(x), [str(d) for d in depths])
ax[0].set_xlabel("max_depth (None = unlimited)"); ax[0].set_title("Decision tree capacity"); ax[0].legend()

for col, label, style in [("train_acc", "Train accuracy", "--"),
                          ("val_acc", "Validation accuracy", "-"),
                          ("f1", "Validation F1", "-")]:
    ax[1].errorbar(nn_df.index, nn_df[(col, "mean")], yerr=nn_df[(col, "std")],
                   fmt="o" + style, capsize=3, label=label)
ax[1].set_xscale("log", base=2)
ax[1].set_xlabel("Hidden units"); ax[1].set_title("MLP capacity (mean ± std, 5 seeds)"); ax[1].legend()
plt.tight_layout()
plt.savefig("capacity_sweep.png", dpi=150)

# Plot 2: learning curves (F1 is the main metric)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for metric, a, title in [("f1", ax[0], "Validation F1 (main metric)"),
                         ("val_acc", ax[1], "Validation accuracy")]:
    a.plot(piv.index, piv[metric]["tree"], "o-", label=f"Tree (depth {best_d})")
    a.plot(piv.index, piv[metric]["mlp"], "s-", label=f"MLP ({best_w} units)")
    a.set_xscale("log"); a.set_xlabel("Training set size"); a.set_title(title); a.legend()
plt.tight_layout()
plt.savefig("learning_curves.png", dpi=150)

# Final evaluation: reuse the preprocessing fit on the fit set
Xtr = prep.transform(X_tr)     # all 39,073 training rows (fit + validation)
Xte = prep.transform(X_te)

# Evaluation on the test set
def test_scores(model):
    t = time.perf_counter()
    model.fit(Xtr, y_tr)
    secs = time.perf_counter() - t
    p = model.predict(Xte)
    return dict(f1=f1_score(y_te, p), acc=accuracy_score(y_te, p),
                precision=precision_score(y_te, p, zero_division=0),
                recall=recall_score(y_te, p), train_s=secs)

res = [{"model": "baseline", **test_scores(DummyClassifier(strategy="most_frequent"))},
       {"model": "tree", **test_scores(DecisionTreeClassifier(max_depth=best_d, random_state=SEED))}]
res += [{"model": "mlp", "seed": s,
         **test_scores(MLPClassifier((best_w,), max_iter=200, early_stopping=True, random_state=s))}
        for s in seeds]

final = pd.DataFrame(res).drop(columns="seed").groupby("model").agg(["mean", "std"])
print(final.round(4))

# Move plt.show() to the end so it doesn't block the script output
plt.show()