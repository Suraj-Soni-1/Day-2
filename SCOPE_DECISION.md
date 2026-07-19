# Go/No-Go Decision — Task 2

## Summary of findings
- Target: species (3-class, balanced 33/33/33) — precisely defined,
  manually verified against real rows.
- Features: all 4 measurements pass quality checks (no missing values,
  sensible ranges, clear per-class separation).
- Leakage: none found. High correlation on petal length/width is
  genuine causal signal, not leakage (verified via temporal reasoning,
  not correlation alone).
- Balance: perfectly balanced target — accuracy is safe, but macro F1
  remains the chosen metric for robustness.

## Decision: GO

## Modelling approach
Start with a simple baseline (e.g. logistic regression or a small
decision tree) before anything complex, given how cleanly petal
measurements already separate the classes. A high-capacity model is
unlikely to be needed for this problem.