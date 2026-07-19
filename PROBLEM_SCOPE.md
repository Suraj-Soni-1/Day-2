# Problem Scope — Task 2

## Problem statement
Predict the species (setosa / versicolor / virginica) of an iris
flower from its sepal and petal measurements.

## Success metric
Macro-averaged F1 score on a held-out test set — chosen over plain
accuracy because we want each of the 3 classes to be predicted well,
not just the majority class.