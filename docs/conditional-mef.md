# State-conditioned marginal emissions and cross-border response

Run offline on the bundled Energy-Charts / Fraunhofer ISE data (CC BY 4.0):

```bash
python scripts/run_conditional_mef.py
```

![conditional MEF](../figures/conditional_mef.png)

## Method

The original marginal emission factor (MEF) is a separate regression for each season and local hour. This analysis
pools all hours into one varying-coefficient model:

`Δy_t = Z_t a + Δ residual load_t × (Z_t b) + error`

Z contains an intercept, the TSO day-ahead forecast of load minus solar and wind (linear term plus hinges at the
training 20th, 50th and 80th percentiles), the day-ahead price (clipped to training 1st–99th percentiles), a
negative-price indicator, daily and annual harmonics, and a weekend indicator. The scheduling signal is Z b, so it
uses only day-ahead information. Three targets are fitted: domestic direct CO2, net imports, and net hydro plus
pumped storage.

- **Backtest:** two years, 1 Nov 2024 – 31 Oct 2026, 17,520 hours; all 730 local days are complete, including DST days.
- **Timing:** rolling models are refitted monthly on an expanding window. Each fit excludes the local day immediately
  before the month, because the decision for the first day of a month is made at 18:00 on the preceding day.
- **Baselines:** the original season × hour bins frozen at the start of each test year; the same bins refitted monthly;
  and a single global slope refitted monthly. All prediction comparisons retain each model's intercept.
- **Penalty:** optional ridge, tuned only on August–October 2024 after training on earlier data. The selected penalty
  is **0** (ordinary least squares); validation RMSE differs by less than 0.01 t across penalties up to 0.01
  ([tuning table](../results/conditional_mef_tuning.csv)).

## Reconstruction of hourly changes

This diagnostic multiplies the ex-ante slope by the **realised** hourly change in residual load. It is therefore not a
stand-alone day-ahead forecast of emissions. Domestic CO2:

| test year | model | RMSE t | MAE t | R² |
|---|---|---|---|---|
| Nov2024-Oct2025 | frozen_binned | 523.1 | 367.6 | 0.669 |
| Nov2024-Oct2025 | rolling_binned | 516.0 | 362.4 | 0.678 |
| Nov2024-Oct2025 | rolling_global | 517.6 | 372.4 | 0.676 |
| Nov2024-Oct2025 | conditional | 480.4 | 339.4 | 0.721 |
| Nov2025-Oct2026 | frozen_binned | 511.3 | 369.1 | 0.726 |
| Nov2025-Oct2026 | rolling_binned | 508.4 | 366.4 | 0.729 |
| Nov2025-Oct2026 | rolling_global | 541.9 | 396.6 | 0.692 |
| Nov2025-Oct2026 | conditional | 510.6 | 357.9 | 0.726 |


Across both years, domestic CO2 RMSE falls from 512.2 t (rolling bins) to 495.7 t. The paired difference in absolute
error is -15.7 [-22.9, -7.7] t per hour (95 % moving-block bootstrap, 7-day blocks,
2,000 draws). Nearly all of the gain is in the first test year. In Nov 2025 – Oct 2026 the difference is
-8.5 [-19.1, 4.0] t, and the RMSE is slightly **worse** than rolling bins.

Cross-border and storage reconstruction is mixed. Net-import RMSE improves over rolling bins in Nov 2024 – Oct 2025
(1,078.6 vs 1,126.9 MWh) but worsens in Nov 2025 – Oct 2026 (1,105.5 vs 1,045.3 MWh). Hydro and storage RMSE is worse
than rolling bins in both years. All targets and models are in
[conditional_mef_metrics.csv](../results/conditional_mef_metrics.csv).

In the lowest forecast residual-load quintile of Nov 2025 – Oct 2026, the state-conditioned model estimates a domestic
response of 0.075 t/MWh, whereas a separate ex-post fit in that quintile gives
0.174 t/MWh. The model underestimates the low-residual-load response in that year.
See [state comparison](../results/conditional_mef_states.csv). Across both test years, 3.4 % of its hourly domestic
slopes are negative; negative slopes are retained, not clipped.

## Scheduling interruptible and uninterruptible loads

A 1 MW load needs 6 MWh per day. It can either use any six hours (**interruptible**) or must run six consecutive hours
(**contiguous**). The contiguous schedule is found exactly by scanning all blocks of actual elapsed hours, including
23- and 25-hour DST days. `conditional_gas_imports` adds the estimated import response at the gas factor.
`price_plus_100` adds 100 EUR/t on the state-conditioned domestic factor to the price. `aef_oracle` knows the actual
average emission factor.

Schedules are scored three ways for domestic marginal emissions:

1. **Ex-post season × hour:** original bins fitted to the whole test year. This favours the binned scheduling models.
2. **Ex-post season × residual load:** separate OLS fits for each season and forecast residual-load quintile of the
   whole test year. This is closer to the state-conditioned model.
3. **Self-estimated:** the state-conditioned ex-ante model itself, which favours its own schedules.

Neither ex-post evaluator is used for scheduling. Both are regression estimates; neither is measured counterfactual
emissions.

### Nov 2025 – Oct 2026, interruptible

| strategy | cost EUR | AEF t | ex-post season×hour MEF t | ex-post season×residual MEF t | self-estimated MEF t | season×hour + gas imports t |
|---|---|---|---|---|---|---|
| asap | 241,252 | 771.5 | 347.7 | 424.0 | 404.1 | 738.9 |
| price | 121,988 | 433.7 | 425.9 | 439.3 | 312.7 | 813.4 |
| frozen_binned | 236,690 | 589.0 | 300.3 | 387.2 | 321.6 | 688.2 |
| rolling_binned | 258,797 | 623.7 | 271.0 | 386.0 | 326.4 | 658.2 |
| conditional | 226,607 | 579.5 | 366.5 | 347.7 | 217.6 | 750.8 |
| conditional_gas_imports | 322,965 | 702.3 | 335.9 | 341.0 | 310.6 | 685.6 |
| price_plus_100 | 122,206 | 436.3 | 427.3 | 436.9 | 308.3 | 815.9 |
| aef_oracle | 134,709 | 407.7 | 432.0 | 430.3 | 310.8 | 826.3 |

### Nov 2025 – Oct 2026, contiguous

| strategy | cost EUR | AEF t | ex-post season×hour MEF t | ex-post season×residual MEF t | self-estimated MEF t | season×hour + gas imports t |
|---|---|---|---|---|---|---|
| asap | 241,252 | 771.5 | 347.7 | 424.0 | 404.1 | 738.9 |
| price | 123,904 | 435.2 | 425.4 | 438.1 | 315.0 | 812.2 |
| frozen_binned | 258,824 | 608.3 | 317.5 | 391.0 | 315.1 | 707.4 |
| rolling_binned | 282,871 | 640.6 | 311.7 | 381.0 | 327.5 | 699.5 |
| conditional | 210,558 | 562.2 | 377.7 | 358.9 | 231.1 | 763.8 |
| conditional_gas_imports | 313,669 | 712.1 | 346.0 | 347.7 | 316.5 | 712.2 |
| price_plus_100 | 124,049 | 437.4 | 424.3 | 437.4 | 312.0 | 812.4 |
| aef_oracle | 135,230 | 410.3 | 428.6 | 430.0 | 313.0 | 820.7 |

The two ex-post evaluators **reverse the ranking**. When evaluated with season × hour factors, the rolling binned
schedule has lower emissions than the state-conditioned schedule in every year and load type. When evaluated with
season × residual-load factors, the state-conditioned schedule is lower in both interruptible and contiguous cases
of Nov 2025 – Oct 2026. The state-conditioned model is also very optimistic about its own schedule
(217.6 t self-estimated vs 347.7–366.5 t under the two ex-post evaluators for the interruptible load).
Therefore the original default models remain unchanged. Results for both years are in
[conditional_mef_schedule.csv](../results/conditional_mef_schedule.csv).

## Battery

Same 1 MW / 2 MWh battery as the main analysis (88 % round trip, no wear cost, ASSUMED). The two carbon-aware cases use
an internal carbon price of 100 EUR/t.

| test year | strategy | revenue EUR | AEF t | season×hour MEF t | season×residual MEF t | season×hour + gas imports t |
|---|---|---|---|---|---|---|
| Nov2024-Oct2025 | price | 89,730 | -24.2 | 49.8 | 43.8 | 135.9 |
| Nov2024-Oct2025 | frozen_binned | 85,611 | -26.0 | 12.4 | 37.6 | 99.6 |
| Nov2024-Oct2025 | conditional | 89,403 | -30.7 | 41.4 | 36.6 | 123.2 |
| Nov2025-Oct2026 | price | 94,370 | -48.2 | 60.1 | 82.4 | 127.9 |
| Nov2025-Oct2026 | frozen_binned | 91,568 | -50.8 | 10.2 | 74.4 | 72.1 |
| Nov2025-Oct2026 | conditional | 93,900 | -52.5 | 56.9 | 75.1 | 120.6 |

## Import sensitivity and limitations

The adjusted factor is domestic MEF + marginal net-import response × an **ASSUMED** foreign factor:
0, 0.404 (gas) or 0.957 (lignite) t/MWh. The same factor applies symmetrically when net imports fall or exports rise.
These are sensitivity scenarios, not a flow-tracing calculation of neighbouring countries' emissions; country-specific
cross-border flows are not in the bundled data. Hydro and storage responses are reported as energy only.

All slopes are associations between short-run hourly changes. Prices and residual load are jointly determined by the
market, and a 1 MW consumer is assumed not to change them. This is a historical study, not a real trading result.
