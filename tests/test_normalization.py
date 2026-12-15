import numpy as np

from model.train_condition_cnn import prepare_data


def make_eeg():
    rng = np.random.default_rng(42)
    train = rng.normal(size=(8, 15, 480)).astype(np.float32)
    val = rng.normal(size=(4, 15, 480)).astype(np.float32)
    return train, val


def test_rms_zero_mean():
    train, val = make_eeg()
    a, b = prepare_data(train, val, "rms")

    np.testing.assert_allclose(
        a.mean(axis=-1), 0, atol=1e-6
    )
    np.testing.assert_allclose(
        b.mean(axis=-1), 0, atol=1e-6
    )


def test_rms_unit_magnitude():
    train, val = make_eeg()
    a, b = prepare_data(train, val, "rms")

    np.testing.assert_allclose(
        np.sqrt(np.mean(a**2, axis=-1)), 1, atol=1e-6
    )
    np.testing.assert_allclose(
        np.sqrt(np.mean(b**2, axis=-1)), 1, atol=1e-6
    )


def test_rms_amplitude_invariance():
    train, val = make_eeg()

    a, b = prepare_data(train, val, "rms")
    a_scaled, b_scaled = prepare_data(
        train * 5, val * 10, "rms"
    )

    np.testing.assert_allclose(a, a_scaled, atol=1e-6)
    np.testing.assert_allclose(b, b_scaled, atol=1e-6)


def test_rms_constant_signal_stability():
    train = np.ones((8, 15, 480), dtype=np.float32)
    val = np.zeros((4, 15, 480), dtype=np.float32)

    a, b = prepare_data(train, val, "rms")

    assert np.isfinite(a).all()
    assert np.isfinite(b).all()

    np.testing.assert_allclose(a, 0)
    np.testing.assert_allclose(b, 0)


def test_rms_preserves_shape_and_dtype():
    train, val = make_eeg()
    a, b = prepare_data(train, val, "rms")

    assert a.shape == train.shape
    assert b.shape == val.shape
    assert a.dtype == np.float32
    assert b.dtype == np.float32


def test_ordinary_training_standardization():
    train, val = make_eeg()
    a, _ = prepare_data(train, val, "ordinary")

    np.testing.assert_allclose(
        a.mean(axis=(0, 2)), 0, atol=1e-6
    )
    np.testing.assert_allclose(
        a.std(axis=(0, 2)), 1, atol=1e-6
    )


def test_ordinary_normalization_uses_training_only():
    train, val = make_eeg()

    a, b = prepare_data(train, val, "ordinary")
    a_changed, b_changed = prepare_data(
        train, val + 100, "ordinary"
    )

    np.testing.assert_allclose(a, a_changed, atol=1e-6)

    train_std = train.std(
        axis=(0, 2), keepdims=True, dtype=np.float64
    )

    np.testing.assert_allclose(
        b_changed - b,
        np.broadcast_to(100 / train_std, b.shape),
        rtol=1e-5,
        atol=1e-5,
    )