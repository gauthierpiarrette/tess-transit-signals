"""Checks for missing-baseline rejection and uncertainty propagation."""
import numpy as np
from analyze import DUR, event


def test_missing_post_baseline_is_rejected():
    t = np.arange(-3.4, .35, .025) * DUR
    result = event(t, np.ones(len(t))*1000, 0.)
    assert not result['used']
    assert result['n_post'] == 0


def test_white_noise_error_matches_repeated_fits():
    # Unequal baseline coverage exercises intercept/slope/step covariance.
    rng = np.random.default_rng(5091)
    dt = np.concatenate((np.linspace(-3.3, -1.1, 55), np.linspace(-.3, .3, 27), np.linspace(1.1, 1.5, 12)))
    inside = np.abs(dt) < .35
    design = np.column_stack((np.ones(len(dt)), dt, -inside.astype(float)))
    truth = design @ np.array([1000., 2., 3.])
    samples = truth[:, None] + rng.normal(0, 4., (len(dt), 12000))
    fits = np.linalg.lstsq(design, samples, rcond=None)[0]
    empirical = np.std(fits[2]/fits[0], ddof=1)*1e6
    # Average residual noise scales across repeated fits, without forcing one
    # arbitrary noise realization to equal its generating variance.
    measured = [event(dt*DUR, samples[:, i], 0.)['ols_err_ppm'] for i in range(80)]
    assert abs(np.mean(measured)/empirical - 1) < .05


def test_signal_sign_and_linear_baseline():
    dt = np.arange(-3.4, 3.4, .03)
    inside = np.abs(dt) < .35
    y = 1000 + 4*dt - 2.5*inside
    result = event(dt*DUR, y, 0.)
    assert result['used']
    assert abs(result['depth_ppm'] - 2500) < 1e-6
