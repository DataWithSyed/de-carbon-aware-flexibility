import numpy as np
import pandas as pd
import pytest

from carbonflex import intensity, mef
from carbonflex.conditional_mef import (BinnedMEF, ConditionalMEF, adjusted, contiguous,
                                        prepare, training_before)


@pytest.fixture(scope="module")
def raw():
    idx = pd.date_range("2025-10-01", periods=24 * 60, freq="h", tz="UTC")
    rng = np.random.default_rng(4)
    n = len(idx)
    d = pd.DataFrame(0.0, index=idx, columns=intensity.GEN + [
        "pumped_cons", "net_import", "load", "residual_load", "price",
        "fc_load", "fc_solar", "fc_wind_onshore", "fc_wind_offshore"])
    dr = rng.normal(0, 1500, n)
    d["residual_load"] = 30000 + dr
    d["fc_load"] = rng.uniform(10000, 50000, n)
    d["price"] = rng.normal(80, 40, n)
    change = d.residual_load.diff().fillna(0)
    # linear domestic emissions and imports
    mef_true = .1 + .2 * (d.fc_load - 10000) / 40000
    d["net_import"] = (.3 * change).cumsum()
    co2 = (mef_true * change).cumsum()
    d["gas"] = (co2 + 100000.0) / intensity.FACTORS["gas"].t_per_mwh
    d["solar"] = 10000.0
    return d


def test_global_recovers_constant_import_slope(raw):
    df = prepare(raw)
    m = ConditionalMEF(alpha=0, conditional=False).fit(df)
    s = m.slopes(df)
    assert np.allclose(s.net_import, .3, atol=1e-8)
    assert np.allclose(s.hydro_storage, 0, atol=1e-8)


def test_conditional_recovers_state_dependence(raw):
    df = prepare(raw).dropna()
    m = ConditionalMEF(alpha=1e-6).fit(df)
    truth = .1 + .2 * (df.fc_load - 10000) / 40000
    assert np.mean(np.abs(m.slopes(df).co2_t - truth)) < .01
    assert np.max(np.abs(m.predict(df).co2_t - df.d_co2_t)) < 100


def test_slopes_use_only_day_ahead_state(raw):
    df = prepare(raw)
    m = ConditionalMEF().fit(df)
    changed = df.copy()
    for c in ["dr", "residual_load", "co2_t", "net_import", "d_co2_t", "aef"]:
        changed[c] = 123456.0
    pd.testing.assert_frame_equal(m.slopes(df), m.slopes(changed))


def test_gaps_and_training_cutoff(raw):
    r = raw.drop(raw.index[100])
    df = prepare(r)
    assert pd.isna(df.loc[raw.index[101], "dr"])
    assert pd.isna(df.loc[raw.index[101], "d_co2_t"])
    tr = training_before(df, "2025-11-01")
    assert tr.d.max() == pd.Timestamp("2025-10-30")
    with pytest.raises(ValueError):
        prepare(raw.iloc[::-1])


def test_binned_matches_original(raw):
    df = prepare(raw)
    m = BinnedMEF().fit(df)
    orig = mef.fit_mef(df.co2_t, df.residual_load, df.season, df.hour)
    expected = mef.lookup(orig, df.season, df.hour)
    assert np.allclose(m.slopes(df).co2_t, expected)


@pytest.mark.parametrize("n", [23, 24, 25])
def test_contiguous_matches_brute_force(n):
    s = np.random.default_rng(n).normal(size=n)
    x = contiguous(s, 6)
    best = min(s[i:i + 6].sum() for i in range(n - 5))
    assert x.sum() == 6
    assert x @ s == pytest.approx(best)
    nz = np.flatnonzero(x)
    assert nz[-1] - nz[0] == 5
    with pytest.raises(ValueError):
        contiguous(s, n + 1)


def test_import_adjustment_and_invalid_inputs(raw):
    assert np.allclose(adjusted([.2, .1], [.5, -.2], .4), [.4, .02])
    with pytest.raises(ValueError):
        ConditionalMEF(alpha=-1)
    with pytest.raises(ValueError):
        ConditionalMEF().fit(prepare(raw).iloc[:50])
