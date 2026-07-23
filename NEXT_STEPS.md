# Task 5 — Run Record & Next Steps

## Run summary
- Model: Logistic Regression (scikit-learn, max_iter=1000, seed=42)
- Validation accuracy: 1.0 | f1_macro: 1.0
- Baseline (Task 1 dummy): accuracy 0.3478 | f1_macro 0.172
- Result: model decisively beats baseline
- Errors: 0 misclassified rows on validation set

## Why this isn't overfitting
Verified via Task 2's feature profiling: petal length/width separate
the 3 classes almost perfectly with no overlap (see feature_profile.py
per-class means). A linear model can draw clean decision boundaries on
data this separable. This is a property of the Iris dataset (a known
"easy" toy dataset), not evidence the harness is broken.

## Next steps (what I'd try next)
1. Confirm this holds on the TEST set once, at the very end (not yet -
   test set stays untouched until the project is fully done).
2. Try a Decision Tree as a second model, compare metrics side by side
   in the experiment log, to see if results are consistent across
   model types (a sign the signal is real, not model-specific luck).
3. When real project data replaces Iris, expect this task to look very
   different - errors will exist, and finding + explaining patterns in
   them will be the actual point of Step 5.