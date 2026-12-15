import numpy as np

from src.run_rest_referenced_spectral import band_power


def test_mu_band_frequency_selectivity():
    t = np.arange(480) / 160.0
    signal = np.sin(2 * np.pi * 10 * t)
    power = band_power(signal.reshape(1, 1, -1))

    assert np.all(power["mu"] > power["beta"])


def test_beta_band_frequency_selectivity():
    t = np.arange(480) / 160.0
    signal = np.sin(2 * np.pi * 20 * t)
    power = band_power(signal.reshape(1, 1, -1))

    assert np.all(power["beta"] > power["mu"])


def test_spectral_power_amplitude_scaling():
    t = np.arange(480) / 160.0
    signal = np.sin(2 * np.pi * 10 * t)
    signal = signal.reshape(1, 1, -1)

    original = band_power(signal)
    scaled = band_power(2 * signal)

    np.testing.assert_allclose(
        scaled["mu"],
        4 * original["mu"],
        rtol=1e-5,
    )


def test_spectral_power_output_shape():
    rng = np.random.default_rng(42)
    signal = rng.normal(size=(4, 15, 480))
    power = band_power(signal)

    assert power["mu"].shape == (4, 15)
    assert power["beta"].shape == (4, 15)
    assert np.isfinite(power["mu"]).all()
    assert np.isfinite(power["beta"]).all()