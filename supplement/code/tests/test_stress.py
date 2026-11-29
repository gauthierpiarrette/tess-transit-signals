"""Offline tests for the stress-test measurements, on synthetic images and light curves."""
import numpy as np
import pytest
from astropy.wcs import WCS

from newstars import pixels, stress
from newstars.lightcurve import LightCurve

RA, DEC = 150.0, 20.0
P, T0, DUR = 2.2, 1000.7, 0.09


def make_cutout(source: str, depth: float, seed: int = 0, n_days: float = 24.0) -> dict:
    """A 13x13 image stack: target, a neighbour two pixels (42") east, drifting sky, noise; one of them is eclipsed."""
    rng = np.random.default_rng(seed)
    t = 1000.0 + np.arange(0, n_days, 10.0 / 1440.0)
    target_xy, neigh_xy = (6.3, 6.6), (4.3, 6.6)          # +x is west in this WCS, so the neighbour is east
    w = WCS(naxis=2)
    w.wcs.crpix = [target_xy[0] + 1, target_xy[1] + 1]
    w.wcs.crval = [RA, DEC]
    w.wcs.cdelt = [-21.0 / 3600.0, 21.0 / 3600.0]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    psf_t = pixels._gauss_pix(13, 13, *target_xy, 0.7)
    psf_n = pixels._gauss_pix(13, 13, *neigh_xy, 0.7)
    in_tr = np.abs((t - T0 + 0.5 * P) % P - 0.5 * P) < 0.5 * DUR
    f_t = 5000.0 * (1 - depth * in_tr * (source == "target"))
    f_n = 2500.0 * (1 - depth * in_tr * (source == "neighbour"))
    sky = 100.0 + 15.0 * np.sin(2 * np.pi * (t - t[0]) / 6.0)
    flux = f_t[:, None, None] * psf_t + f_n[:, None, None] * psf_n + sky[:, None, None]
    flux = flux + rng.normal(0, 3.0, flux.shape)
    return dict(sector=1, t=t, flux=flux, wcs=w, camera=1, ccd=1)


NEIGHBOUR = [(RA + 42.0 / 3600.0 / np.cos(np.radians(DEC)), DEC, 0.5)]  # catalogue position and relative brightness


def test_dip_on_target_is_located_on_target():
    r = pixels.localise_sector(make_cutout("target", 0.01), RA, DEC, P, T0, DUR, neighbours=NEIGHBOUR)
    assert r is not None and r["n_transits"] >= 8
    assert r["offset_arcsec"] < 2.0
    assert 0.007 < r["depth_pixel_ppm"] * 1e-6 < 0.013


def test_dip_on_neighbour_is_located_on_neighbour():
    r = pixels.localise_sector(make_cutout("neighbour", 0.03), RA, DEC, P, T0, DUR, neighbours=NEIGHBOUR)
    assert r is not None
    assert abs(r["offset_arcsec"] - 42.0) < 3.0
    assert r["east"] > 35.0 and abs(r["north"]) < 4.0


def test_location_works_with_two_transits():
    """Long-period candidates have one or two transits per sector; the noise then comes from control images."""
    cut = make_cutout("neighbour", 0.03, n_days=24.0)
    r = pixels.localise_sector(cut, RA, DEC, P * 5, T0, DUR, neighbours=NEIGHBOUR)
    # at 5x the period only every fifth transit is 'in transit'; the others sit in ignored parts of the orbit
    assert r is not None and r["n_transits"] <= 3
    assert abs(r["offset_arcsec"] - 42.0) < 8.0


def test_crowding_does_not_fake_an_offset():
    """Without the neighbour in the scene model the reference is dragged toward it; with it, it is not."""
    cut = make_cutout("target", 0.01)
    alone = pixels.localise_sector(cut, RA, DEC, P, T0, DUR)
    scene = pixels.localise_sector(cut, RA, DEC, P, T0, DUR, neighbours=NEIGHBOUR)
    assert scene["offset_arcsec"] < alone["offset_arcsec"]


def test_sources_are_ranked_by_how_well_they_explain_the_images():
    import pandas as pd

    def gaia_table():
        g = pd.DataFrame(dict(source_id=[1, 2], ra=[RA, NEIGHBOUR[0][0]], dec=[DEC, DEC], phot_g_mean_mag=[12.0, 12.75],
                              phot_rp_mean_mag=[11.5, 12.25], sep_arcsec=[0.0, 42.0]))
        g.attrs.update(ra=RA, dec=DEC)
        return g

    for source, depth, expect_target in (("target", 0.01, True), ("neighbour", 0.03, False)):
        cut = make_cutout(source, depth)
        loc = dict(sectors=[pixels.localise_sector(cut, RA, DEC, P, T0, DUR, neighbours=NEIGHBOUR)])
        src = pixels.assess_sources(loc, gaia_table(), 12.0, 0.01)
        assert src["detection_sigma"] > 10.0
        assert src["best_is_target"] is expect_target
        assert abs(src["neighbours"][0]["margin"]) > 50.0


def test_aperture_depths_recover_the_injected_depth():
    ev = pixels.aperture_depths(make_cutout("target", 0.01), RA, DEC, P, T0, DUR)
    assert len(ev) >= 8
    assert abs(np.median(ev[:, 2]) - 0.01) < 0.002


def _events(odd_depth, even_depth, n=60, noise=4e-4, seed=1):
    rng = np.random.default_rng(seed)
    ep = np.arange(n)
    dep = np.where(ep % 2 == 1, odd_depth, even_depth) + rng.normal(0, noise, n)
    return np.column_stack([np.ones(n), ep, dep, np.full(n, noise)])


def test_alternating_depths_are_detected():
    oe = pixels.odd_even(_events(0.0080, 0.0069))
    assert oe["sigma"] > 5.0 and oe["p_value"] < 0.001
    assert oe["diff_ppm"] > 0 and 0.10 < oe["relative_diff"] < 0.20


def test_equal_depths_are_not_flagged():
    sig = [pixels.odd_even(_events(0.0075, 0.0075, seed=s))["sigma"] for s in range(8)]
    assert max(sig) < 3.5


def test_phase_curve_measures_companion_mass():
    tf = pytest.importorskip("newstars.transitfit")
    rng = np.random.default_rng(4)
    star = dict(mass=1.0, rad=1.0)
    period, t0 = 1.3, 2000.2
    a = tf.a_over_rs(period, 1.0)
    assert abs(tf.a_over_rs(365.25, 1.0) - 215.0) < 3.0           # Earth's orbit in solar radii
    companion = 0.2                                                 # solar masses: a small star
    alpha = 0.15 * (15 + 0.6) * (1 + 0.35) / (3 - 0.6)
    amp = alpha * companion / star["mass"] / a**3
    raws = []
    for s, start in ((1, 2000.0), (2, 2400.0)):
        t = start + np.arange(0, 25.0, 30.0 / 1440.0)
        t = t[(t - start < 12.0) | (t - start > 13.5)]
        phi = 2 * np.pi * (t - t0) / period
        f = 1.0 + 0.002 * np.sin(2 * np.pi * (t - start) / 9.0) - amp * np.cos(2 * phi) + rng.normal(0, 6e-4, len(t))
        raws.append(dict(sector=s, t=t, f=f, fraw=f, q=np.zeros(len(t), int), cad=np.arange(len(t))))
    pc = tf.phase_curve(raws, dict(period=period, t0=t0, duration=0.08), star)
    assert abs(pc["mass_msun"] - companion) < max(4 * pc["mass_err_msun"], 0.05)
    assert pc["mass_msun"] / pc["mass_err_msun"] > 5.0


def test_template_depths_see_alternating_transits():
    tf = pytest.importorskip("newstars.transitfit")
    pytest.importorskip("batman")
    rng = np.random.default_rng(2)
    period, t0 = 1.5, 3000.3
    t = 3000.0 + np.arange(0, 60.0, 10.0 / 1440.0)
    dt = np.full(len(t), 10.0 / 1440.0)
    best = dict(t0=t0, period=period, k=0.09, b=0.3, rho=1.0, u1=0.35, u2=0.25)
    model = tf.TransitData(t, t * 0, t * 0, dt).model(**{k: best[k] for k in ("t0", "period", "k", "b", "rho", "u1", "u2")})
    epoch = np.round((t - t0) / period).astype(int)
    f = 1.0 + (model - 1.0) * np.where(epoch % 2 == 1, 1.15, 0.85) + rng.normal(0, 1.5e-3, len(t))
    z = np.zeros(len(t))
    lc = LightCurve(t=t, f=f, e=np.full(len(t), 1.5e-3), fs=f, fl=f, x=z, y=z, sector=np.ones(len(t), int), dt=dt, edge=z + 5)
    fit = dict(best=best, beta=1.0, t14_hours=dict(median=3.0))
    td = tf.template_depths(lc, fit)
    assert td["odd_even_sigma"] > 5.0 and td["odd_even_diff_ppm"] > 0
    assert abs(td["all"]["depth_ppm"] - (1.0 - model.min()) * 1e6) < 600.0      # the model's own mid-transit depth
    assert abs(td["secondary"]["depth_ppm"]) < 4 * td["secondary"]["depth_err_ppm"]


def _result(**over):
    """A stress-test result in which every measurement is clean."""
    res = dict(
        ephemeris=dict(period=3.0, t0=0.0),
        odd_even_images=dict(sigma=0.8, diff_ppm=100.0, relative_diff=0.02, odd_ppm=5100.0, even_ppm=5000.0,
                             same_sign_sectors=2, per_sector_diff_ppm={1: 100.0, 2: 50.0, 3: -30.0}),
        template=dict(odd_even_sigma=0.5, odd_even_diff_ppm=80.0, all=dict(depth_ppm=5000.0, depth_err_ppm=150.0),
                      secondary=dict(depth_ppm=50.0, depth_err_ppm=150.0), control_rms_ppm=160.0),
        localisation=dict(sectors=[1], offset_arcsec=1.0, offset_err=0.8, offset_sigma=1.2, radius_3sigma=3.0),
        sources=dict(target=dict(dchi2=400.0, n_sectors=3, flux_loss_ppm=5000.0), neighbours=[], detection_sigma=20.0,
                     best_neighbour=None, best_is_target=True),
        phase=dict(mass_msun=0.001, mass_err_msun=0.002, mass_upper_3sigma_mjup=7.0, twin_light_fraction_upper=0.3,
                   reflection_ppm=10.0, reflection_err_ppm=50.0, twin_ripple_expected_ppm=900.0),
        fit_free=dict(rho_tension_sigma=0.6, rho=dict(median=0.9), rho_catalog=1.0, chi2=1000.0),
        fit_prior=dict(p_grazing=0.02, rp_rjup=dict(median=1.1, minus=0.1, plus=0.1), rp_rjup_lower05=0.95, chi2=1001.0),
        star=dict(gaia=dict(ruwe=1.0)),
    )
    res.update(over)
    return res


def test_verdict_clean_candidate_survives():
    v = stress.verdict(_result())
    assert v["label"] == "SURVIVES" and not v["failed"] and not v["cautions"]


def test_verdict_alternating_depths_reject():
    oe = dict(sigma=4.2, diff_ppm=900.0, relative_diff=0.13, odd_ppm=7800.0, even_ppm=6900.0, same_sign_sectors=5,
              per_sector_diff_ppm={i: 900.0 for i in range(5)})
    tp = dict(_result()["template"], odd_even_sigma=3.1, odd_even_diff_ppm=1300.0)
    v = stress.verdict(_result(odd_even_images=oe, template=tp))
    assert v["label"] == "REJECTED" and "odd_even" in v["failed"]
    assert "6.0000 d" in v["nature"] and "blended" in v["nature"]


def test_verdict_needs_both_measurements_to_agree():
    """A 4-sigma difference in the images that the light curve contradicts is a caution, not a rejection."""
    oe = dict(sigma=4.0, diff_ppm=900.0, relative_diff=0.13, odd_ppm=7800.0, even_ppm=6900.0, same_sign_sectors=3,
              per_sector_diff_ppm={i: 900.0 for i in range(5)})
    tp = dict(_result()["template"], odd_even_sigma=1.0, odd_even_diff_ppm=-300.0)
    v = stress.verdict(_result(odd_even_images=oe, template=tp))
    assert v["label"] == "DOUBTFUL" and not v["failed"]


def test_verdict_offset_and_stellar_mass_reject():
    loc = dict(sectors=[1], offset_arcsec=18.0, offset_err=1.5, offset_sigma=12.0, radius_3sigma=4.5)
    assert "offset" in stress.verdict(_result(localisation=loc))["failed"]
    # a catalogued neighbour that explains the images far better than the target
    nb = dict(sep_arcsec=40.0, g_mag=15.0, needed_depth=0.2, bright_enough=True, n_sectors=3, dchi2=430.0, margin=-30.0)
    src = dict(_result()["sources"], neighbours=[nb], best_neighbour=nb, best_is_target=False, detection_sigma=20.7)
    v = stress.verdict(_result(sources=src))
    assert "offset" in v["failed"] and "another star" in v["reasons"][0]
    # the same neighbour, but indistinguishable from the target: caution only, and neighbours stay in the FPP
    tie = dict(nb, dchi2=396.0, margin=4.0)
    v = stress.verdict(_result(sources=dict(_result()["sources"], neighbours=[tie], best_neighbour=tie)))
    assert v["label"] == "DOUBTFUL" and not v["on_target"]
    # a dip too faint to see in the images cannot pass the position test
    v = stress.verdict(_result(sources=dict(_result()["sources"], detection_sigma=2.0)))
    assert v["label"] == "DOUBTFUL" and not v["on_target"]
    heavy = dict(_result()["phase"], mass_msun=0.25, mass_err_msun=0.02, mass_upper_3sigma_mjup=330.0)
    v = stress.verdict(_result(phase=heavy))
    assert "mass" in v["failed"] and "a star" in v["reasons"][0]


def test_missing_transit_exposes_a_wrong_period():
    """Two real dips 60 days apart plus nothing in between: a search period of 20 d must be caught."""
    tf = pytest.importorskip("newstars.transitfit")
    pytest.importorskip("batman")
    rng = np.random.default_rng(5)
    true_p, t0 = 60.0, 5010.0
    t = np.concatenate([5000.0 + np.arange(0, 25.0, 10.0 / 1440.0), 5025.0 + np.arange(0, 25.0, 10.0 / 1440.0),
                        5060.0 + np.arange(0, 25.0, 10.0 / 1440.0)])
    dt = np.full(len(t), 10.0 / 1440.0)
    truth = dict(t0=t0, period=true_p, k=0.08, b=0.2, rho=1.0, u1=0.35, u2=0.25)
    f = tf.TransitData(t, t * 0, t * 0, dt).model(**truth) + rng.normal(0, 1.2e-3, len(t))
    z = np.zeros(len(t))
    lc = LightCurve(t=t, f=f, e=np.full(len(t), 1.2e-3), fs=f, fl=f, x=z, y=z, sector=np.ones(len(t), int), dt=dt, edge=z + 5)
    t14 = 24.0 * 0.0758 * true_p ** (1 / 3) * 1.08
    # the (wrong) fitted ephemeris: a third of the true period, with the density that keeps the same duration
    wrong = dict(truth, period=20.0, rho=1.0 / 3.0)
    fit = dict(best=wrong, beta=1.0, t14_hours=dict(median=t14), rho=dict(median=1.0 / 3.0), rho_catalog=1.0, rho_catalog_ln_sigma=0.3)
    out = tf.missing_transits(lc, fit)
    assert out["n_seen"] == 2 and len(out["missing"]) >= 1
    assert abs(out["aliases"]["interval_days"] - 60.0) < 0.05
    assert any(abs(p - 60.0) < 0.05 for p in out["aliases"]["allowed"])
    assert not any(abs(p - 20.0) < 0.05 for p in out["aliases"]["allowed"])
    # with the right period nothing is missing
    right = dict(fit, best=truth, rho=dict(median=1.0))
    assert tf.missing_transits(lc, right)["missing"] == []
