"""Offline backtest of state-conditioned marginal emissions over two test years.

python scripts/run_conditional_mef.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from carbonflex import bess, intensity, schedule  # noqa: E402
from carbonflex.conditional_mef import (BinnedMEF, ConditionalMEF, TARGETS, adjusted,  # noqa: E402
                                        contiguous, prepare, training_before)

RES, FIG = ROOT / "results", ROOT / "figures"
ALPHAS = [0.0, 0.00003, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3]
IMPORT_FACTORS = {"domestic_only": 0.0, "import_gas": intensity.FACTORS["gas"].t_per_mwh,
                  "import_lignite": intensity.FACTORS["lignite"].t_per_mwh}


def block_ci(values: pd.Series, draws: int = 2000, block: int = 7, seed: int = 2027):
    """Moving-block bootstrap CI of the mean of a daily series."""
    a = np.asarray(values, float)
    n = len(a)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(draws, nb))
    idx = (starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n]
    means = a[idx].mean(axis=1)
    return [float(a.mean()), float(np.quantile(means, .025)), float(np.quantile(means, .975))]


def main():
    raw = pd.read_csv(ROOT / "data/processed/hourly_de.csv.gz", index_col="utc", parse_dates=["utc"])
    raw.index = pd.to_datetime(raw.index, utc=True)
    df = prepare(raw)

    # Tune once, entirely before the first test year, and keep the penalty fixed.
    tune_tr = training_before(df, "2024-08-01")
    tune_va = df[(df.d >= "2024-08-01") & (df.d < "2024-11-01")]
    tuning = []
    for a in ALPHAS:
        m = ConditionalMEF(alpha=a).fit(tune_tr)
        err = m.predict(tune_va)["co2_t"] - tune_va["d_co2_t"]
        tuning.append({"alpha": a, "validation_rmse_t": float(np.sqrt(np.mean(err ** 2)))})
    alpha = min(tuning, key=lambda r: r["validation_rmse_t"])["alpha"]
    pd.DataFrame(tuning).to_csv(RES / "conditional_mef_tuning.csv", index=False)

    outputs = []
    months = pd.date_range("2024-11-01", "2026-11-01", freq="MS")
    for m0, m1 in zip(months[:-1], months[1:]):
        if m0.month == 11:
            year_start = m0
            frozen = BinnedMEF().fit(training_before(df, m0))
        tr = training_before(df, m0)
        te = df[(df.d >= m0) & (df.d < m1)].copy()
        models = {
            "frozen_binned": frozen,
            "rolling_binned": BinnedMEF().fit(tr),
            "rolling_global": ConditionalMEF(alpha=0, conditional=False).fit(tr),
            "conditional": ConditionalMEF(alpha=alpha).fit(tr),
        }
        for name, model in models.items():
            p, s = model.predict(te), model.slopes(te)
            for t in TARGETS:
                te[f"pred_{name}_{t}"] = p[t]
                te[f"slope_{name}_{t}"] = s[t]
        te["test_year"] = f"Nov{year_start.year}-Oct{year_start.year + 1}"
        outputs.append(te)
    # Independent ex-post evaluation factors, fitted on each whole test year.
    # These never enter a scheduling decision.
    eval_parts = []
    all_te = pd.concat(outputs)
    for _, g in all_te.groupby("test_year", sort=False):
        g = g.copy()
        ev = BinnedMEF().fit(g).slopes(g)
        for t in TARGETS:
            g[f"eval_{t}"] = ev[t]
        # Second ex-post evaluator with different bins, so the comparison does not
        # rely only on the same binning as the baseline models.
        q = pd.qcut(g["fc_res"], 5, labels=False)
        g["eval_state_co2_t"] = np.nan
        for _, h in g.groupby([g["season"], q]):
            ok = h[["dr", "d_co2_t"]].dropna()
            g.loc[h.index, "eval_state_co2_t"] = float(np.polyfit(ok.dr, ok.d_co2_t, 1)[0])
        eval_parts.append(g)
    te = pd.concat(eval_parts)

    metrics, cis = [], {}
    groups = list(te.groupby("test_year", sort=False)) + [("both", te)]
    for year, g in groups:
        g = g.dropna(subset=["dr"] + ["d_" + t for t in TARGETS])
        for t in TARGETS:
            y = g["d_" + t]
            for name in ["frozen_binned", "rolling_binned", "rolling_global", "conditional"]:
                e = g[f"pred_{name}_{t}"] - y
                metrics.append({"test_year": year, "target": t, "model": name, "hours": len(g),
                                "rmse": float(np.sqrt((e ** 2).mean())), "mae": float(e.abs().mean()),
                                "r2": float(1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum())})
        for base in ["frozen_binned", "rolling_binned", "rolling_global"]:
            diff = ((g["pred_conditional_co2_t"] - g["d_co2_t"]).abs()
                    - (g[f"pred_{base}_co2_t"] - g["d_co2_t"]).abs())
            cis[f"{year}|conditional-{base}"] = block_ci(diff.groupby(g.d).mean())
    met = pd.DataFrame(metrics)
    met.to_csv(RES / "conditional_mef_metrics.csv", index=False)

    # State comparison: ex-post OLS within forecast residual-load quintiles.
    states = []
    for year, g in te.groupby("test_year", sort=False):
        q = pd.qcut(g["fc_res"], 5, labels=["Q1 lowest", "Q2", "Q3", "Q4", "Q5 highest"])
        for lab, h in g.groupby(q, observed=True):
            h = h.dropna(subset=["dr"] + ["d_" + t for t in TARGETS])
            row = {"test_year": year, "state": str(lab), "hours": len(h),
                   "fc_residual_mean_gw": float(h.fc_res.mean() / 1000),
                   "price_mean_eur_mwh": float(h.price.mean())}
            for t in TARGETS:
                row[f"expost_{t}"] = float(np.polyfit(h.dr, h["d_" + t], 1)[0])
                row[f"conditional_{t}"] = float(h[f"slope_conditional_{t}"].mean())
                row[f"rolling_binned_{t}"] = float(h[f"slope_rolling_binned_{t}"].mean())
            states.append(row)
    st = pd.DataFrame(states)
    st.to_csv(RES / "conditional_mef_states.csv", index=False)

    # Scheduling: 6 MWh/day at 1 MW, interruptible or one contiguous block.
    rows, brows = [], []
    day_count = {}
    for year, gyear in te.groupby("test_year", sort=False):
        days = []
        for day, g in gyear.groupby("d"):
            expected = int((pd.Timestamp(day + pd.Timedelta(days=1)).tz_localize("Europe/Berlin")
                            - pd.Timestamp(day).tz_localize("Europe/Berlin")) / pd.Timedelta(hours=1))
            need = ["price", "aef", "slope_conditional_co2_t", "slope_conditional_net_import",
                    "slope_rolling_binned_co2_t", "slope_frozen_binned_co2_t", "eval_co2_t", "eval_net_import"]
            if len(g) == expected and g[need].notna().all().all():
                days.append((day, g))
        day_count[year] = len(days)
        for day, g in days:
            p = g.price.to_numpy(float)
            cond = g.slope_conditional_co2_t.to_numpy(float)
            signals = {
                "price": p,
                "frozen_binned": g.slope_frozen_binned_co2_t.to_numpy(float),
                "rolling_binned": g.slope_rolling_binned_co2_t.to_numpy(float),
                "conditional": cond,
                "conditional_gas_imports": adjusted(cond, g.slope_conditional_net_import, IMPORT_FACTORS["import_gas"]),
                "price_plus_100": p + 100 * cond,
                "aef_oracle": g.aef.to_numpy(float),
            }
            for case in ["interruptible", "contiguous"]:
                for name in ["asap"] + list(signals):
                    if name == "asap":
                        x = schedule.asap(len(g), 6, 1)
                    elif case == "interruptible":
                        x = schedule.fill_lowest(signals[name], 6, 1)
                    else:
                        x = contiguous(signals[name], 6, 1)
                    row = {"test_year": year, "date": day, "case": case, "strategy": name,
                           "cost_eur": float(p @ x), "aef_t": float(g.aef.to_numpy() @ x / 1000),
                           "expost_mef_t": float(g.eval_co2_t.to_numpy() @ x),
                           "conditional_self_t": float(cond @ x),
                           "expost_state_mef_t": float(g.eval_state_co2_t.to_numpy() @ x)}
                    for lab, f in IMPORT_FACTORS.items():
                        row[f"expost_{lab}_t"] = float(adjusted(g.eval_co2_t, g.eval_net_import, f) @ x)
                    rows.append(row)
            for name in ["price", "frozen_binned", "conditional"]:
                ef = None if name == "price" else signals[name]
                r = bess.bess_day(p, ef=ef, carbon_price=0 if name == "price" else 100)
                net = r["charge"] - r["discharge"]
                row = {"test_year": year, "date": day, "strategy": name, "revenue_eur": r["revenue"],
                       "aef_t": float(g.aef.to_numpy() @ net / 1000),
                       "expost_state_mef_t": float(g.eval_state_co2_t.to_numpy() @ net)}
                for lab, f in IMPORT_FACTORS.items():
                    row[f"expost_{lab}_t"] = float(adjusted(g.eval_co2_t, g.eval_net_import, f) @ net)
                brows.append(row)

    daily = pd.DataFrame(rows)
    sums = [c for c in daily.columns if c not in ["test_year", "date", "case", "strategy"]]
    agg = daily.groupby(["test_year", "case", "strategy"], sort=False)[sums].sum().reset_index()
    agg.to_csv(RES / "conditional_mef_schedule.csv", index=False)
    batt = pd.DataFrame(brows)
    bagg = batt.groupby(["test_year", "strategy"], sort=False)[
        [c for c in batt.columns if c not in ["test_year", "date", "strategy"]]].sum().reset_index()
    bagg.to_csv(RES / "conditional_mef_bess.csv", index=False)

    for (year, case), g in daily.groupby(["test_year", "case"], sort=False):
        piv = g.pivot(index="date", columns="strategy", values="expost_mef_t")
        cis[f"{year}|{case}|conditional-rolling_binned|expost_mef_t_per_day"] = block_ci(
            piv["conditional"] - piv["rolling_binned"])

    s = te.slope_conditional_co2_t
    summary = {
        "selected_alpha": alpha, "tuning": tuning, "schedule_days": day_count,
        "test_hours": int(len(te)),
        "conditional_slope_quantiles": {str(k): float(v) for k, v in s.quantile([0, .05, .5, .95, 1]).items()},
        "conditional_negative_share": float((s < 0).mean()),
        "import_factors_assumed_t_per_mwh": IMPORT_FACTORS,
        "bootstrap_7day": cis,
    }
    (RES / "conditional_mef_summary.json").write_text(json.dumps(summary, indent=2))

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    years = list(dict.fromkeys(te.test_year))
    ax = axes[0, 0]
    mm = met[(met.target == "co2_t") & (met.test_year != "both")]
    names = ["frozen_binned", "rolling_binned", "rolling_global", "conditional"]
    for i, year in enumerate(years):
        v = mm[mm.test_year == year].set_index("model").loc[names, "rmse"]
        ax.bar(np.arange(4) + (i - .5) * .36, v, width=.36, label=year)
    ax.set_xticks(range(4), ["frozen\nbinned", "rolling\nbinned", "rolling\nglobal", "state-\nconditioned"])
    ax.set_ylabel("RMSE, t CO2 per hourly change")
    ax.set_title("Out-of-sample reconstruction of emission changes")
    ax.set_ylim(0, mm.rmse.max() * 1.25)
    ax.legend(fontsize=8, ncol=2, loc='upper left')

    last = st[st.test_year == years[-1]]
    ax = axes[0, 1]
    for col, label, style in [("expost_co2_t", "ex-post fit in quintile", "ko-"),
                              ("conditional_co2_t", "state-conditioned (ex ante)", "C0s--"),
                              ("rolling_binned_co2_t", "rolling binned (ex ante)", "C1^--")]:
        ax.plot(range(5), last[col], style, label=label)
    ax.set_xticks(range(5), last.state)
    ax.set_ylabel("t CO2 / MWh")
    ax.set_xlabel("forecast residual-load quintile")
    ax.set_title(f"Domestic marginal response, {years[-1]}")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    ax.plot(range(5), last.conditional_net_import, "o-", label="net imports")
    ax.plot(range(5), last.conditional_hydro_storage, "s-", label="hydro + pumped storage")
    ax.plot(range(5), last.expost_net_import, "o--", color="C0", alpha=.5, label="net imports, ex post")
    ax.set_xticks(range(5), last.state)
    ax.set_xlabel("forecast residual-load quintile")
    ax.set_ylabel("MWh per MWh residual-load change")
    ax.set_title(f"Non-fossil and cross-border response, {years[-1]}")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    a = agg[(agg.test_year == years[-1])]
    show = ["asap", "price", "rolling_binned", "conditional", "conditional_gas_imports"]
    for i, case in enumerate(["interruptible", "contiguous"]):
        v = a[a.case == case].set_index("strategy").loc[show, "expost_mef_t"]
        ax.bar(np.arange(len(show)) + (i - .5) * .36, v, width=.36, label=case)
    ax.set_xticks(range(len(show)), ["ASAP", "price", "rolling\nbinned", "state-\nconditioned", "state +\ngas imports"])
    ax.set_ylabel("t CO2 / year, ex-post binned MEF")
    ax.set_title(f"6 MWh/day load, {years[-1]}")
    ax.legend(fontsize=8)
    fig.suptitle("Germany: Energy-Charts / Fraunhofer ISE (CC BY 4.0); regression-based estimates")
    fig.tight_layout()
    fig.savefig(FIG / "conditional_mef.png", dpi=130)
    plt.close(fig)
    print(json.dumps(summary, indent=2))
    print(met.round(3).to_string(index=False))
    print(st[st.test_year == years[-1]].round(3).to_string(index=False))
    print(agg.round(1).to_string(index=False))
    print(bagg.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
