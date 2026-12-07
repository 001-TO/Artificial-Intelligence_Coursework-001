# ------------------------------------------------------------------
#   Group number : B24
#   Student ID   : 100426221
#   Partner IDs  : 100487430, 100476024.
# ------------------------------------------------------------------
# math is used for the square root. Counter counts how often each letter appears.

import math
from collections import Counter


# Distance between two hands. Each hand is a list of 63 numbers (x, y, z for 21 landmarks).
# Euclidean distance is the straight line distance, square every difference, add them, square root.
# Manhattan distance adds the absolute differences and does not square them,
# so a big gap in one coordinate counts less than it does for Euclidean.
def _distance(left, right, metric):
    if metric == "euclidean":
        total = 0.0
        for a, b in zip(left, right):
            difference = a - b
            total += difference * difference
        return math.sqrt(total)
    if metric == "manhattan":
        total = 0.0
        for a, b in zip(left, right):
            total += abs(a - b)
        return total
    raise ValueError("metric must be euclidean or manhattan")


# The classifier stores the training hands and, for a new hand, copies the letter
# of the hands that sit closest to it.
class KNN:
    # n_neighbors is k, how many nearby hands get a vote.
    # metric chooses which distance formula to use.
    # The default k is 5 and the default distance is Euclidean.
    def __init__(self, n_neighbors=5, metric="euclidean"):
        if n_neighbors < 1:
            raise ValueError("n_neighbors must be at least 1")
        self.n_neighbors = n_neighbors
        self.metric = metric
        # These stay empty until fit is called.
        self.X_train = None
        self.y_train = None
        self.classes_ = None

    # k-NN does not build an equation. fit just keeps the training rows so predict can look them up.
    # X is the coordinates, y is the letter for each row. Both must be the same length.
    def fit(self, X, y):
        # Turn each row into a plain list of floats so this works for lists or for a NumPy array.
        self.X_train = [list(map(float, row)) for row in X]
        self.y_train = [label for label in y]
        if len(self.X_train) != len(self.y_train):
            raise ValueError("X and y must have the same number of rows")
        if not self.X_train:
            raise ValueError("training data is empty")
        # Sorted list of every letter seen in training, used later for the probability columns.
        self.classes_ = sorted(set(self.y_train))
        return self

    # Find the k training hands closest to this one and return their letters, nearest first.
    def _neighbour_labels(self, row):
        point = list(map(float, row))
        distances = []
        # Pair each training hand with how far it is from this new hand.
        for index, training_row in enumerate(self.X_train):
            distances.append((_distance(point, training_row, self.metric), index))
        # Smallest distance first. The index lets us look up that hand's letter.
        distances.sort()
        # If k is bigger than the training set, use every training hand.
        k = min(self.n_neighbors, len(distances))
        return [self.y_train[index] for _, index in distances[:k]]

    # Predict the letter for one hand.
    # The letter that shows up most among the k neighbours wins.
    # If two letters tie, the one that appeared earlier in the neighbour list wins,
    # and that list is sorted nearest first, so the closer hand breaks the tie.
    def predict_one(self, row):
        labels = self._neighbour_labels(row)
        counts = Counter(labels)
        best_count = max(counts.values())
        for label in labels:
            if counts[label] == best_count:
                return label
        return labels[0]

    # Predict a letter for every row in X.
    def predict(self, X):
        if self.X_train is None:
            raise RuntimeError("call fit before predict")
        return [self.predict_one(row) for row in X]

    # For each hand, the probability of a letter is the fraction of the k neighbours
    # that have that letter. The columns follow classes, so column 0 is A, then B, and so on.
    # The training script uses these numbers for the ROC AUC score.
    def predict_proba(self, X):
        if self.X_train is None:
            raise RuntimeError("call fit before predict_proba")
        probabilities = []
        for row in X:
            labels = self._neighbour_labels(row)
            counts = Counter(labels)
            probabilities.append([counts[label] / len(labels) for label in self.classes_])
        return probabilities
