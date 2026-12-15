from itertools import combinations

from src.build_condition_subject_holdout import (
    TRAIN_IDS,
    VAL_IDS,
    RESERVED_IDS,
    RUN_CONDITION,
    CENTRAL,
)


def test_participant_partition_sizes():
    assert len(TRAIN_IDS) == 35
    assert len(VAL_IDS) == 7
    assert len(RESERVED_IDS) == 8


def test_participant_partitions_are_disjoint():
    partitions = [
        set(TRAIN_IDS),
        set(VAL_IDS),
        set(RESERVED_IDS),
    ]

    for first, second in combinations(partitions, 2):
        assert first.isdisjoint(second)


def test_complete_participant_allocation():
    allocated = (
        set(TRAIN_IDS)
        | set(VAL_IDS)
        | set(RESERVED_IDS)
    )

    assert allocated == set(range(1, 51))


def test_expected_participant_boundaries():
    assert set(TRAIN_IDS) == set(range(1, 36))
    assert set(VAL_IDS) == set(range(36, 43))
    assert set(RESERVED_IDS) == set(range(43, 51))


def test_reserved_participants_excluded_from_development():
    development = set(TRAIN_IDS) | set(VAL_IDS)

    assert len(development) == 42
    assert development.isdisjoint(RESERVED_IDS)


def test_motor_condition_label_mapping():
    execution = {
        run for run, label in RUN_CONDITION.items()
        if label == 0
    }

    imagery = {
        run for run, label in RUN_CONDITION.items()
        if label == 1
    }

    assert execution == {3, 7, 11}
    assert imagery == {4, 8, 12}


def test_sensorimotor_channel_configuration():
    expected = [
        "FC3", "FC1", "FCz", "FC2", "FC4",
        "C3", "C1", "Cz", "C2", "C4",
        "CP3", "CP1", "CPz", "CP2", "CP4",
    ]

    assert CENTRAL == expected
    assert len(set(CENTRAL)) == 15