import numpy as np
import pandas as pd

from src.confidence_intervals import balanced_accuracy, subject_counts
from src.paired_model_comparison import recalls


def test_balanced_accuracy_perfect_predictions():
    counts = np.array([10, 10, 20, 20])
    np.testing.assert_allclose(balanced_accuracy(counts), 1.0)


def test_balanced_accuracy_chance_prediction():
    counts = np.array([10, 10, 0, 20])
    np.testing.assert_allclose(balanced_accuracy(counts), 0.5)


def test_balanced_accuracy_incorrect_predictions():
    counts = np.array([0, 10, 0, 20])
    np.testing.assert_allclose(balanced_accuracy(counts), 0.0)


def test_balanced_accuracy_imbalanced_classes():
    counts = np.array([8, 10, 18, 30])
    np.testing.assert_allclose(balanced_accuracy(counts), 0.7)


def test_balanced_accuracy_vectorized():
    counts = np.array([
        [10, 10, 20, 20],
        [10, 10, 0, 20],
        [0, 10, 0, 20],
    ])

    np.testing.assert_allclose(
        balanced_accuracy(counts),
        [1.0, 0.5, 0.0],
    )


def test_subject_level_prediction_counts():
    df = pd.DataFrame({
        "subject": ["S001", "S001", "S001",
                    "S002", "S002", "S002"],
        "true_label": [0, 0, 1, 0, 1, 1],
        "predicted_label": [0, 1, 1, 0, 1, 0],
    })

    counts = subject_counts(df, ["S001", "S002"])

    expected = np.array([
        [1, 2, 1, 1],
        [1, 1, 1, 2],
    ])

    np.testing.assert_array_equal(counts, expected)


def test_condition_classification_recalls():
    df = pd.DataFrame({
        "true_label": [0, 0, 0, 0, 1, 1],
        "predicted_label": [0, 0, 0, 1, 1, 0],
    })

    metrics = recalls(df)

    np.testing.assert_allclose(
        metrics["execution_recall_pct"], 75.0
    )
    np.testing.assert_allclose(
        metrics["imagery_recall_pct"], 50.0
    )
    np.testing.assert_allclose(
        metrics["balanced_accuracy_pct"], 62.5
    )

    assert metrics["n_trials"] == 6