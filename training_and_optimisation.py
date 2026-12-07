# ------------------------------------------------------------------
#   Group number : B24
#   Student ID   : 100426221
#   Partner IDs  : 100487430, 100476024.
# ------------------------------------------------------------------
#
# 1. k-NN from knn.py. 
# 2. A decision tree from scikit learn.
# 3. A random forest from scikit learn. 
#
# What this script does,
#   split the data into training and test sets
#   score accuracy, sensitivity (macro recall), and ROC AUC
#   tune two hyperparameters per model with 5 fold cross validation
#   compare those scores with the default settings
#   retrain the best setting of each model on the whole training set
#   save the trained models
#   score them on the test set
#   save plots of the class counts, the k-NN grid, the confusion matrices, and the comparison
#

import pickle
from pathlib import Path

# Spyder looks up PIL.Image while drawing plots. Pillow does not attach
# Image until this import, so without it Spyder reports that PIL has no Image.
import PIL.Image
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    recall_score,
    roc_auc_score,)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from knn import KNN

# Fixed seed so the split, the folds, and the forests come out the same every run.
RANDOM_STATE = 42
HERE = Path(__file__).resolve().parent
FIGURES = HERE / "figures"
MODELS = HERE / "models"


# Read hand_features.csv and keep only the photos where a hand was detected.
# X is the 63 landmark numbers. y is the letter.
def load_features():
    features = pd.read_csv(HERE / "hand_features.csv")
    # detected == 0 means MediaPipe did not find a hand.
    features = features[features["detected"] == 1].copy()
    # Coordinate columns start with x, y, or z. filename, label, and detected are left out.
    coordinates = [column for column in features.columns if column[0] in "xyz"]
    X = features[coordinates].to_numpy(dtype=float)
    y = features["label"].to_numpy()
    return X, y


# Sensitivity here is macro recall.
# For each letter, recall is (photos of that letter we got right) / (photos of that letter).
# Macro means we then average those 26 recalls, so every letter counts the same.
# Accuracy alone can look fine while one letter is always wrong.
def sensitivity(y_true, y_pred):
    return recall_score(y_true, y_pred, average="macro", zero_division=0)


# ROC AUC for 26 letters. 
# With only about two test photos per letter this number jumps around, so recall
# is the score used to pick the best settings. 
def roc_auc(y_true, proba, classes):
    return roc_auc_score(
        y_true,
        proba,
        multi_class="ovr",
        average="macro",
        labels=classes,)


# predict_proba columns are not always in the same letter order.
# This rebuilds them as A, B, C, so the AUC function can line the columns up with the true letters.
def aligned_proba(model, X, classes):
    raw = np.asarray(model.predict_proba(X), dtype=float)
    model_classes = list(model.classes_)
    aligned = np.zeros((len(X), len(classes)), dtype=float)
    for column, label in enumerate(model_classes):
        aligned[:, classes.index(label)] = raw[:, column]
    return aligned


# One accuracy, one sensitivity, and one ROC AUC for a fitted model on one set of rows.
# The predictions are kept as well, because the confusion matrix needs them.
def score_split(model, X, y, classes):
    predictions = model.predict(X)
    return {
        "accuracy": accuracy_score(y, predictions),
        "sensitivity": sensitivity(y, predictions),
        "roc_auc": roc_auc(y, aligned_proba(model, X, classes), classes),
        "predictions": predictions,}


# 5 fold cross validation on the training set. The test set is not touched here.
# The training rows are split into 5 parts. Each part takes a turn as the check set
# while the model is fitted on the other four. Stratified means each part still
# contains every letter, which matters when some letters only have less training photos.
# The three scores returned are the average across the five turns.
def cross_validate(build_model, X, y, classes):
    folder = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    fold_scores = []
    for train_index, valid_index in folder.split(X, y):
        # A new model each fold, so one fold cannot remember another fold's data.
        model = build_model()
        model.fit(X[train_index], y[train_index])
        fold_scores.append(score_split(model, X[valid_index], y[valid_index], classes))
    return {
        "accuracy": float(np.mean([row["accuracy"] for row in fold_scores])),
        "sensitivity": float(np.mean([row["sensitivity"] for row in fold_scores])),
        "roc_auc": float(np.mean([row["roc_auc"] for row in fold_scores])),}


# Pick the setting with the highest macro recall.
# If two settings tie on recall, take the higher accuracy, then the higher AUC.
def choose_best(results):
    return max(results, key=lambda row: (row["sensitivity"], row["accuracy"], row["roc_auc"]))


# Confusion matrix, rows are the true letter, columns are the predicted letter.
# A bright diagonal means the model usually predicts the right letter.
# An off-diagonal bright cell is a letter that keeps getting mistaken for another.
def save_confusion(y_true, y_pred, classes, title, filename):
    matrix = confusion_matrix(y_true, y_pred, labels=classes)
    figure, axis = plt.subplots(figsize=(9, 8))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks(range(len(classes)), classes, fontsize=7)
    axis.set_yticks(range(len(classes)), classes, fontsize=7)
    axis.set_xlabel("Predicted letter")
    axis.set_ylabel("True letter")
    axis.set_title(title)
    figure.colorbar(image, ax=axis, fraction=0.046)
    figure.tight_layout()
    figure.savefig(FIGURES / filename, dpi=150)
    plt.close(figure)


# Save the fitted model, the scaler, the letter list, and the winning settings.
def save_model(model, name):
    with open(MODELS / name, "wb") as file:
        pickle.dump(model, file)


# Two k-NN hyperperameters, k, and the distance formula.
# Small k follows the nearest photo closely and can be noisy.
# Large k averages over more photos and can blur letters that look similar, such as M and N.
def knn_grid(X, y, classes):
    results = []
    for n_neighbors in (1, 3, 5, 7, 11, 15):
        for metric in ("euclidean", "manhattan"):
            # The n= and m= defaults freeze this loop's values into the lambda.
            # Without that, every setting would use the last k and the last metric.
            scores = cross_validate(
                lambda n=n_neighbors, m=metric: KNN(n_neighbors=n, metric=m),
                X,
                y,
                classes,)
            scores.update(name="k-NN", n_neighbors=n_neighbors, metric=metric)
            results.append(scores)
            print(
                f"k-NN k={n_neighbors:2d} {metric:10s}  "
                f"acc={scores['accuracy']:.3f}  recall={scores['sensitivity']:.3f}  auc={scores['roc_auc']:.3f}")
    return results


# Two tree hyperperameters.
# max_depth caps how many questions the tree can ask. None means it keeps splitting until the leaves are pure.
# min_samples_leaf stops a leaf from being based on only one or two photos, which reduces memorising.
def tree_grid(X, y, classes):
    results = []
    for max_depth in (None, 3, 5, 8, 12):
        for min_samples_leaf in (1, 2, 4):
            scores = cross_validate(
                lambda depth=max_depth, leaf=min_samples_leaf: DecisionTreeClassifier(
                    max_depth=depth,
                    min_samples_leaf=leaf,
                    random_state=RANDOM_STATE,),
                X,
                y,
                classes,)
            scores.update(name="decision tree", max_depth=max_depth, min_samples_leaf=min_samples_leaf)
            results.append(scores)
            depth_label = "None" if max_depth is None else str(max_depth)
            print(
                f"tree depth={depth_label:4s} leaf={min_samples_leaf}  "
                f"acc={scores['accuracy']:.3f}  recall={scores['sensitivity']:.3f}  auc={scores['roc_auc']:.3f}")
    return results


# Two forest hyperparameters.
# n_estimators is how many trees vote. More trees usually stabilise the vote.
# max_depth limits each tree. None lets each tree grow fully.
def forest_grid(X, y, classes):
    results = []
    for n_estimators in (50, 100, 200):
        for max_depth in (None, 5, 10):
            scores = cross_validate(
                lambda trees=n_estimators, depth=max_depth: RandomForestClassifier(
                    n_estimators=trees,
                    max_depth=depth,
                    random_state=RANDOM_STATE,),
                X,
                y,
                classes,)
            scores.update(name="random forest", n_estimators=n_estimators, max_depth=max_depth)
            results.append(scores)
            depth_label = "None" if max_depth is None else str(max_depth)
            print(
                f"forest trees={n_estimators:3d} depth={depth_label:4s}  "
                f"acc={scores['accuracy']:.3f}  recall={scores['sensitivity']:.3f}  auc={scores['roc_auc']:.3f}")
    return results


# Bar chart of how many detected photos there are for each letter.
def plot_class_counts(y):
    letters, counts = np.unique(y, return_counts=True)
    figure, axis = plt.subplots(figsize=(9, 4))
    axis.bar(letters, counts, color="steelblue")
    axis.set_xlabel("Letter")
    axis.set_ylabel("Photos")
    axis.set_title("How many detected hands there are for each letter")
    figure.tight_layout()
    figure.savefig(FIGURES / "class_distribution.png", dpi=150)
    plt.close(figure)


# Grid of the k-NN cross validation recall. Rows are the two distances, columns are the k values.
def plot_knn_heatmap(results):
    metrics = ["euclidean", "manhattan"]
    neighbours = [1, 3, 5, 7, 11, 15]
    grid = np.zeros((len(metrics), len(neighbours)))
    for row in results:
        grid[metrics.index(row["metric"]), neighbours.index(row["n_neighbors"])] = row["sensitivity"]
    figure, axis = plt.subplots(figsize=(7, 3))
    image = axis.imshow(grid, cmap="viridis", vmin=0, vmax=1)
    axis.set_xticks(range(len(neighbours)), neighbours)
    axis.set_yticks(range(len(metrics)), metrics)
    axis.set_xlabel("k")
    axis.set_title("k-NN cross-validated macro recall")
    for i in range(len(metrics)):
        for j in range(len(neighbours)):
            axis.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center", color="white", fontsize=8)
    figure.colorbar(image, ax=axis, fraction=0.046)
    figure.tight_layout()
    figure.savefig(FIGURES / "knn_hyperparameters.png", dpi=150)
    plt.close(figure)


# Grouped bars for the three retrained models.
# Training recall near 1 means the model has memorised the training photos.
# The useful bars are the test recall and the test acuracy.
def plot_model_comparison(rows):
    labels = [row["model"] for row in rows]
    x = np.arange(len(labels))
    width = 0.25
    figure, axis = plt.subplots(figsize=(8, 4))
    axis.bar(x - width, [row["train_recall"] for row in rows], width, label="Training recall")
    axis.bar(x, [row["test_recall"] for row in rows], width, label="Test recall")
    axis.bar(x + width, [row["test_accuracy"] for row in rows], width, label="Test accuracy")
    axis.set_xticks(x, labels)
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("Score")
    axis.set_title("Retrained models: training set against the held-out test set")
    axis.legend()
    figure.tight_layout()
    figure.savefig(FIGURES / "model_comparison.png", dpi=150)
    plt.close(figure)


# A short text description of whichever settings won for that model.
def setting_label(row):
    if row["name"] == "k-NN":
        return f"k={row['n_neighbors']}, {row['metric']}"
    if row["name"] == "decision tree":
        return f"depth={row['max_depth']}, leaf={row['min_samples_leaf']}"
    return f"trees={row['n_estimators']}, depth={row['max_depth']}"


def main():
    FIGURES.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)

    X, y = load_features()
    # Every letter, in a fixed order, used for the AUC columns and the confusion matrices.
    classes = sorted(set(y))
    plot_class_counts(y)

    # 80 percent training, 20 percent test.
    # stratify=y keeps each letter's share the same in both sets.
    # Without that, a letter with only nine photos could end up entirely in one set.
    # random_state makes this the same split every time, so the results can be repeated.
    # Everything below this split, including the tuning, uses the training rows only.
    # The test rows are scored once, after the settings have been chosen.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)

    # The x, y, and z columns are not on the same scale. z is often a small depth value,
    # while x and y sit between 0 and 1. StandardScaler subtracts the training mean and
    # divides by the training standard deviation, so each column has a simillar spread.
    # The scaler is fitted on the training rows only, then applied to the test rows.
    # Fitting it on all the data would leak test information into the training.
    # The same scaled numbers are passed to all three classifiers.
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    print("Training rows:", len(y_train), " Test rows:", len(y_test))

    # Baseline: each model's default settings, scored with the same 5-fold procedure.
    # k-NN default is k=5 and Euclidean. The tree and the forest use scikit learn's defaults.
    print("\nDefault settings, 5-fold cross-validation on the training set")
    defaults = [
        ("k-NN", lambda: KNN()),
        ("decision tree", lambda: DecisionTreeClassifier(random_state=RANDOM_STATE)),
        ("random forest", lambda: RandomForestClassifier(random_state=RANDOM_STATE)),]
    for name, builder in defaults:
        scores = cross_validate(builder, X_train, y_train, classes)
        print(
            f"{name:16s} acc={scores['accuracy']:.3f}  "
            f"recall={scores['sensitivity']:.3f}  auc={scores['roc_auc']:.3f}")

    # Search the two hyperparameters for each model. This is the tuning step.
    print("\nTuning k-NN (k and distance)")
    knn_results = knn_grid(X_train, y_train, classes)
    print("\nTuning decision tree (max_depth and min_samples_leaf)")
    tree_results = tree_grid(X_train, y_train, classes)
    print("\nTuning random forest (n_estimators and max_depth)")
    forest_results = forest_grid(X_train, y_train, classes)

    # One winning setting per model, chosen from the cross validation recall.
    best = {
        "k-NN": choose_best(knn_results),
        "decision tree": choose_best(tree_results),
        "random forest": choose_best(forest_results),}
    plot_knn_heatmap(knn_results)

    # These functions build a fresh model from a winning row of settings.
    print("\nBest cross-validation setting for each model")
    builders = {
        "k-NN": lambda row: KNN(n_neighbors=row["n_neighbors"], metric=row["metric"]),
        "decision tree": lambda row: DecisionTreeClassifier(
            max_depth=row["max_depth"],
            min_samples_leaf=row["min_samples_leaf"],
            random_state=RANDOM_STATE,),
        "random forest": lambda row: RandomForestClassifier(
            n_estimators=row["n_estimators"],
            max_depth=row["max_depth"],
            random_state=RANDOM_STATE,),}
    filenames = {
        "k-NN": "knn.pkl",
        "decision tree": "decision_tree.pkl",
        "random forest": "random_forest.pkl",}

    # Retrain each winner on the entire training set, then score that one model
    # on the training set and on the test set. A big gap between those two
    # means the modell memorised the training photos.
    comparison = []
    for name, row in best.items():
        print(
            f"{name}: {setting_label(row)}  "
            f"cv acc={row['accuracy']:.3f}  cv recall={row['sensitivity']:.3f}  cv auc={row['roc_auc']:.3f}")
        model = builders[name](row)
        model.fit(X_train, y_train)
        train_scores = score_split(model, X_train, y_train, classes)
        test_scores = score_split(model, X_test, y_test, classes)
        print(
            f"  full training set  acc={train_scores['accuracy']:.3f}  "
            f"recall={train_scores['sensitivity']:.3f}  auc={train_scores['roc_auc']:.3f}")
        print(
            f"  held-out test set  acc={test_scores['accuracy']:.3f}  "
            f"recall={test_scores['sensitivity']:.3f}  auc={test_scores['roc_auc']:.3f}")
        save_model({"model": model, "scaler": scaler, "classes": classes, "settings": row}, filenames[name])
        save_confusion(
            y_test,
            test_scores["predictions"],
            classes,
            f"{name} on the test set",
            f"confusion_{name.replace(' ', '_')}.png",)
        comparison.append(
            {
                "model": name,
                "train_recall": train_scores["sensitivity"],
                "test_recall": test_scores["sensitivity"],
                "test_accuracy": test_scores["accuracy"],})

    plot_model_comparison(comparison)
    # The test scores decide which model is strongest overall.
    winner = max(comparison, key=lambda row: (row["test_recall"], row["test_accuracy"]))
    print(
        "\nOn the held-out test set, the strongest model by macro recall is "
        f"{winner['model']} (recall {winner['test_recall']:.3f}, accuracy {winner['test_accuracy']:.3f})."
    )
    print("Saved models in", MODELS)
    print("Saved plots in", FIGURES)


if __name__ == "__main__":
    main()
