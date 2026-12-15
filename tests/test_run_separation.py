from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from src.build_run_pair_control import (
    TRAIN_SUBJECTS,
    VAL_SUBJECTS,
    EVAL_SUBJECTS,
    RESERVED,
    TRAIN_RUNS,
    VALID_RUNS,
    RUN_LABEL,
)

from src.run_decoding_control import RUNS, CONDITION
from model.run_run_pair_control import read_split


def test_run_control_participant_allocation():
    assert TRAIN_SUBJECTS == {
        f"S{i:03d}" for i in range(1, 29)
    }
    assert VAL_SUBJECTS == {
        f"S{i:03d}" for i in range(29, 36)
    }
    assert EVAL_SUBJECTS == {
        f"S{i:03d}" for i in range(36, 43)
    }
    assert RESERVED == {
        f"S{i:03d}" for i in range(43, 51)
    }


def test_run_control_participant_separation():
    partitions = [
        TRAIN_SUBJECTS,
        VAL_SUBJECTS,
        EVAL_SUBJECTS,
        RESERVED,
    ]

    for first, second in combinations(partitions, 2):
        assert first.isdisjoint(second)


def test_excluded_recording_runs():
    assert TRAIN_RUNS == {3, 4, 7, 8}
    assert VALID_RUNS == {11, 12}
    assert TRAIN_RUNS.isdisjoint(VALID_RUNS)


def test_motor_condition_coverage():
    assert {RUN_LABEL[r] for r in TRAIN_RUNS} == {0, 1}
    assert {RUN_LABEL[r] for r in VALID_RUNS} == {0, 1}


def test_pairwise_run_configuration():
    pairs = list(combinations(RUNS, 2))

    same_condition = [
        (a, b) for a, b in pairs
        if CONDITION[a] == CONDITION[b]
    ]

    cross_condition = [
        (a, b) for a, b in pairs
        if CONDITION[a] != CONDITION[b]
    ]

    assert len(pairs) == 15
    assert len(same_condition) == 6
    assert len(cross_condition) == 9


def make_synthetic_split(folder):
    X = np.zeros((2, 15, 480), dtype=np.float32)
    y = np.array([0, 1])

    np.savez_compressed(
        folder / "eval.npz",
        X=X,
        y=y,
        channels=np.array([f"ch{i}" for i in range(15)]),
        sfreq=160.0,
    )

    meta = pd.DataFrame({
        "subject": ["S036", "S036"],
        "run": [11, 12],
        "condition_label": [0, 1],
    })

    meta.to_csv(
        folder / "eval_metadata.csv",
        index=False,
    )


def test_valid_evaluation_split(tmp_path):
    make_synthetic_split(tmp_path)

    X, y, meta, channels = read_split(
        tmp_path,
        "eval",
        ["S036"],
        [11, 12],
    )

    assert X.shape == (2, 15, 480)
    assert len(channels) == 15
    np.testing.assert_array_equal(y, [0, 1])


def test_reject_unexpected_participant(tmp_path):
    make_synthetic_split(tmp_path)

    with pytest.raises(
        ValueError, match="incorrect people or runs"
    ):
        read_split(
            tmp_path,
            "eval",
            ["S037"],
            [11, 12],
        )


def test_reject_unexpected_recording_run(tmp_path):
    make_synthetic_split(tmp_path)

    with pytest.raises(
        ValueError, match="incorrect people or runs"
    ):
        read_split(
            tmp_path,
            "eval",
            ["S036"],
            [3, 4],
        )