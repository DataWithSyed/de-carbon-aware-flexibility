"""Day-ahead state-conditioned marginal emission factors (varying-coefficient ridge).

Delta y_t = Z_t a + Delta residual_t * (Z_t b) + error.
Z_t contains only information available after the day-ahead auction on D-1.
The coefficient vector Z_t b is the estimated response of y to a change in
residual load. It is a regression association, not a causal dispatch estimate.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import intensity, mef

TARGETS = ["co2_t", "net_import", "hydro_storage"]


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    """Prepare hourly series; differences across missing hourly steps are NaN."""
    if not isinstance(raw.index, pd.DatetimeIndex) or raw.index.tz is None:
        raise ValueError("a timezone-aware hourly DatetimeIndex is required")
    if not raw.index.is_monotonic_increasing or raw.index.has_duplicates:
        raise ValueError("timestamps must be unique and sorted")
    df = mef.add_local_calendar(raw)
    df["d"] = pd.to_datetime(df["date"])
    df["co2_t"] = intensity.emissions_t(df)
    df["aef"] = intensity.intensity_g_per_kwh(df)
    df["hydro_storage"] = df["hydro_ror"] + df["hydro_res"] + df["pumped_gen"] + df["pumped_cons"]
    df["fc_res"] = df["fc_load"] - df["fc_solar"] - df["fc_wind_onshore"] - df["fc_wind_offshore"]
    consecutive = pd.Series(df.index, index=df.index).diff() == pd.Timedelta(hours=1)
    df["dr"] = df["residual_load"].diff().where(consecutive)
    for t in TARGETS:
        df["d_" + t] = df[t].diff().where(consecutive)
    return df


class ConditionalMEF:
    """Ridge model; basis knots and scaling are learned from training rows only."""

    def __init__(self, alpha: float = 0.01, conditional: bool = True):
        if alpha < 0:
            raise ValueError("alpha must be non-negative")
        self.alpha = float(alpha)
        self.conditional = conditional

    def _basis(self, df: pd.DataFrame) -> np.ndarray:
        n = len(df)
        if not self.conditional:
            return np.ones((n, 1))
        r = df["fc_res"].to_numpy(float) / 1000.0
        cols = [r]
        for k in self.knots_:
            cols.append(np.maximum(r - k, 0.0))
        price = df["price"].to_numpy(float)
        cols += [np.clip(price, *self.price_bounds_), (price < 0).astype(float)]
        h = 2 * np.pi * df["hour"].to_numpy(float) / 24
        y = 2 * np.pi * pd.DatetimeIndex(df["d"]).dayofyear.to_numpy(float) / 365.25
        cols += [np.sin(h), np.cos(h), np.sin(2 * h), np.cos(2 * h),
                 np.sin(y), np.cos(y), (df["dow"].to_numpy() >= 5).astype(float)]
        m = np.column_stack(cols)
        return np.column_stack([np.ones(n), (m - self.mean_) / self.scale_])

    def fit(self, df: pd.DataFrame, targets: list[str] | None = None) -> "ConditionalMEF":
        self.targets_ = list(TARGETS if targets is None else targets)
        cols = ["dr", "fc_res", "price", "hour", "d", "dow"] + ["d_" + t for t in self.targets_]
        tr = df[cols].replace([np.inf, -np.inf], np.nan).dropna()
        if len(tr) < 100:
            raise ValueError("need at least 100 complete training hours")
        r = tr["fc_res"].to_numpy(float) / 1000.0
        self.knots_ = np.quantile(r, [0.2, 0.5, 0.8])
        self.price_bounds_ = tuple(np.quantile(tr["price"].to_numpy(float), [0.01, 0.99]))
        self.mean_ = 0.0
        self.scale_ = 1.0
        raw = self._basis(tr)
        self.mean_ = raw[:, 1:].mean(axis=0)
        sd = raw[:, 1:].std(axis=0)
        self.scale_ = np.where(sd > 1e-12, sd, 1.0)
        z = self._basis(tr)
        x = np.hstack([z, tr["dr"].to_numpy(float)[:, None] / 1000.0 * z])
        y = tr[["d_" + t for t in self.targets_]].to_numpy(float)
        n, p = x.shape
        k = z.shape[1]
        pen = np.full(p, self.alpha * n)
        pen[0] = 0.0
        pen[k] = 0.0
        gram = x.T @ x + np.diag(pen)
        rhs = x.T @ y
        try:
            self.coef_ = np.linalg.solve(gram, rhs)
        except np.linalg.LinAlgError:
            self.coef_ = np.linalg.lstsq(gram, rhs, rcond=None)[0]
        self.k_ = k
        self.n_train_ = n
        return self

    def slopes(self, df: pd.DataFrame) -> pd.DataFrame:
        """Response per additional MWh of residual load (t/MWh or MWh/MWh)."""
        return pd.DataFrame(self._basis(df) @ self.coef_[self.k_:] / 1000.0,
                            index=df.index, columns=self.targets_)

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Diagnostic reconstruction of hourly changes given the realised change in residual load."""
        z = self._basis(df)
        base = z @ self.coef_[:self.k_]
        return pd.DataFrame(base + df["dr"].to_numpy(float)[:, None] * self.slopes(df).to_numpy(),
                            index=df.index, columns=self.targets_)


class BinnedMEF:
    """Original season x local-hour OLS, retaining intercepts for fair prediction."""

    def fit(self, df: pd.DataFrame, targets: list[str] | None = None) -> "BinnedMEF":
        self.targets_ = list(TARGETS if targets is None else targets)
        self.glob_ = ConditionalMEF(alpha=0.0, conditional=False).fit(df, self.targets_)
        self.tables_ = {}
        for t in self.targets_:
            rows = []
            d = df[["season", "hour", "dr", "d_" + t]].dropna()
            for (s, h), g in d.groupby(["season", "hour"]):
                if len(g) < 30:
                    continue
                x = g["dr"].to_numpy(float)
                y = g["d_" + t].to_numpy(float)
                xc = x - x.mean()
                sxx = xc @ xc
                if sxx <= 0:
                    continue
                b = float(xc @ (y - y.mean()) / sxx)
                rows.append((s, h, float(y.mean() - b * x.mean()), b))
            self.tables_[t] = pd.DataFrame(rows, columns=["season", "hour", "a", "b"]).set_index(["season", "hour"])
        return self

    def _params(self, df: pd.DataFrame, which: str) -> pd.DataFrame:
        idx = pd.MultiIndex.from_arrays([df["season"], df["hour"]])
        out = pd.DataFrame(index=df.index, columns=self.targets_, dtype=float)
        fallback = (self.glob_.coef_[0] if which == "a" else self.glob_.coef_[1] / 1000.0)
        for j, t in enumerate(self.targets_):
            v = self.tables_[t][which].reindex(idx).to_numpy(float)
            out[t] = np.where(np.isfinite(v), v, fallback[j])
        return out

    def slopes(self, df: pd.DataFrame) -> pd.DataFrame:
        return self._params(df, "b")

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        return self._params(df, "a").add(self.slopes(df).mul(df["dr"], axis=0))


def training_before(df: pd.DataFrame, month_start) -> pd.DataFrame:
    """Leave out the day before the month so the D-1 18:00 issue on every day is safe."""
    cutoff = pd.Timestamp(month_start) - pd.Timedelta(days=1)
    return df[df["d"] < cutoff]


def contiguous(signal: np.ndarray, duration: int, p_mw: float = 1.0) -> np.ndarray:
    """Exact cheapest contiguous block of duration actual hours (DST-safe)."""
    s = np.asarray(signal, float)
    if not isinstance(duration, (int, np.integer)) or duration < 1 or duration > len(s):
        raise ValueError("duration must be an integer between 1 and the number of hours")
    if not np.isfinite(s).all() or p_mw <= 0:
        raise ValueError("signal must be finite and p_mw positive")
    c = np.concatenate([[0.0], np.cumsum(s)])
    sums = c[duration:] - c[:-duration]
    start = int(np.argmin(sums))
    out = np.zeros(len(s))
    out[start:start + duration] = p_mw
    return out


def adjusted(domestic, imports, import_factor: float):
    """ASSUMED symmetric foreign emission factor applied to marginal net-import change."""
    return np.asarray(domestic, float) + float(import_factor) * np.asarray(imports, float)
