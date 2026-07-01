from pathlib import Path

RANDOM_STATE = 42
TARGET_COLUMN = "Exited"
ID_COLUMNS = ("RowNumber", "CustomerId", "Surname")

EXPECTED_FEATURE_COLUMNS = (
    "CreditScore",
    "Geography",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
)

DEFAULT_TARGET_PRECISION = 0.75
DEFAULT_TEST_SIZE = 0.20
DEFAULT_CV_SPLITS = 5

DEFAULT_ARTIFACT_PATH = Path("artifacts") / "caixa_churn_artifact.joblib"
DEFAULT_METRICS_PATH = Path("reports") / "metrics.json"

