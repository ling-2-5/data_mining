from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "Project Resources"
RESULTS = ROOT / "results"
SUBMISSION = ROOT / "submission"
TRAIN_CSV = DATA / "bank_marketing_train.csv"
TEST_CSV = DATA / "bank_marketing_test.csv"

SEED = 5020
N_JOBS = 4
TUNE_SEED = SEED + 1      # folds used only for hyper-parameter search
REPORT_SEED = SEED        # folds used only for reported CV numbers
N_FOLDS = 5

COST = 20
BENEFIT = 80
CAP_RATE = 0.15
TEST_N = 8000
TEST_CAP = 1200
