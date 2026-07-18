"""
Central config for Task 1 — System Ingestion & Model Environment Setup.
Change SEED here only. Every script/notebook imports it from here so
the whole pipeline stays reproducible with one source of truth.
"""

SEED = 42

# Split ratios: 70% train, 15% val, 15% test
TRAIN_SIZE = 0.70
VAL_SIZE = 0.15
TEST_SIZE = 0.15

METRICS_LOG_PATH = "logs/metrics_log.csv"