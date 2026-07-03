"""Validate hard-label submissions and score positive-class F1."""

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from mlebench.grade_helpers import InvalidSubmissionError

ID = "Id"
TARGET = "Credit Default"
REQUIRED_COLUMNS = [ID, TARGET]
VALID_LABELS = {0, 1}


def _validate_submission_schema(submission: pd.DataFrame) -> None:
    missing = [column for column in REQUIRED_COLUMNS if column not in submission.columns]
    if missing:
        raise InvalidSubmissionError(f"Submission is missing required column(s): {missing}")

    extra = [column for column in submission.columns if column not in REQUIRED_COLUMNS]
    if extra:
        raise InvalidSubmissionError(f"Submission contains unexpected column(s): {extra}")

    if list(submission.columns) != REQUIRED_COLUMNS:
        raise InvalidSubmissionError(f"Submission columns must be exactly {REQUIRED_COLUMNS}")


def _coerce_integer_column(values: pd.Series, name: str) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    numeric_array = numeric.to_numpy(dtype=float)

    if numeric.isna().any() or not np.isfinite(numeric_array).all():
        raise InvalidSubmissionError(f"`{name}` contains missing, infinite, or non-numeric values")

    if not np.equal(numeric_array, np.floor(numeric_array)).all():
        raise InvalidSubmissionError(f"`{name}` must contain integer values")

    return numeric.astype(np.int64)


def _coerce_binary_predictions(values: pd.Series) -> pd.Series:
    labels = _coerce_integer_column(values, TARGET)
    if not set(labels.unique()).issubset(VALID_LABELS):
        raise InvalidSubmissionError(f"`{TARGET}` must contain only 0 or 1")
    return labels


def grade(submission: pd.DataFrame, answers: pd.DataFrame) -> float:
    _validate_submission_schema(submission)
    assert list(answers.columns) == REQUIRED_COLUMNS, "Malformed answers schema"

    if len(submission) != len(answers):
        raise InvalidSubmissionError(
            f"Submission length ({len(submission)}) does not match expected length ({len(answers)})"
        )

    submission = submission.copy()
    submission[ID] = _coerce_integer_column(submission[ID], ID)
    submission[TARGET] = _coerce_binary_predictions(submission[TARGET])

    answers = answers.copy()
    answers[ID] = pd.to_numeric(answers[ID], errors="raise").astype(np.int64)
    answers[TARGET] = pd.to_numeric(answers[TARGET], errors="raise").astype(np.int64)
    assert answers[ID].is_unique, "Answer ids are not unique"
    assert set(answers[TARGET].unique()).issubset(VALID_LABELS), "Answer labels are not binary"

    if submission[ID].duplicated().any():
        raise InvalidSubmissionError("Submission contains duplicate ids")

    submission = submission.sort_values(ID).reset_index(drop=True)
    answers = answers.sort_values(ID).reset_index(drop=True)

    if not submission[ID].equals(answers[ID]):
        raise InvalidSubmissionError("Submission ids do not match the expected ids")

    return float(
        f1_score(
            answers[TARGET].to_numpy(),
            submission[TARGET].to_numpy(),
            pos_label=1,
            zero_division=0,
        )
    )
