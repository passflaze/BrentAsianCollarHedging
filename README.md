# BrentAsianCollarHedging

> **Pricing, FFT calibration, and dynamic minimum-cost Delta-Vega hedging of a two-leg ICE Brent Crude Asian collar under GBM, Heston, and Bates jump-diffusion models.**

## Overview

This project implements an end-to-end quantitative framework for pricing, calibrating, and dynamically hedging an over-the-counter (OTC) **zero-cost Asian collar** on **ICE Brent Crude Oil futures** (`1,000,000 bbl` notional).

From the perspective of a market-making desk on the short side of the contract, the payoff averages arithmetically across February 2021 business days, tracking the front-month **April 2021 (`COJ21`)** contract before rolling onto the **May 2021 (`COK21`)** contract near expiry. The goal is to evaluate how different stochastic pricing models perform in an historical backtest (January 2020 – February 2021) when accounting for realistic market frictions such as bid-ask spreads, SOFR financing rates, contract rounding, and computational latency.

## Models & Calibration

Because ICE Brent options are futures-style margined, implied volatilities are extracted using the undiscounted **Black-76** model. We compare three underlying dynamics across the two futures legs:

* **Geometric Brownian Motion (GBM):** Constant-volatility benchmark priced via Moment Matching and Monte Carlo.
* **Heston Model:** Captures stochastic volatility and implied smile dynamics.
* **Bates Model (SVJ):** Extends Heston with jump-diffusion dynamics to model sudden oil price shocks.

**Calibration Pipeline:** Each futures leg is calibrated daily against out-of-the-money market option quotes using a **Fast Fourier Transform (`FFTEngine`)** pricer and non-linear least squares (`lsqnonlin`), anchored to market ATM volatility and warm-started from previous trading days for stability.

## 4D Monte Carlo & Numerical Optimization

To price the rolling two-leg Asian payoff, we built a **4-dimensional correlated Monte Carlo engine** simulating the joint evolution of both futures contracts and their stochastic variance processes on a daily grid:

* **Variance Reduction:** Combines **Control Variates** (exploiting the analytical martingale expectation of the arithmetic futures average) and **Antithetic Variates** to sharply reduce estimator variance and standard errors.
* **Validation & Sanity Checks:** Before backtesting, the characteristic functions, FFT inversion, and Monte Carlo engines were benchmarked against closed-form analytical solutions (Black-76, Merton, Kou) and martingale checks to confirm numerical accuracy and parameter stability.
* **Runtime Speed-Up:** Decoupling single-leg calibrations, pre-computing shifted volatility models, using warm-starts, and applying Common Random Numbers for finite-difference Greeks accelerated the rebalancing pipeline by more than **14x**, bringing daily sensitivity computation down to ~3.4 seconds.

## Hedging Strategy & Backtest

On each rebalancing date, the engine (`hedgePortfolio`) neutralizes directional (Delta) and volatility (Vega) exposures across both futures legs. Alongside standard Delta and Delta-Vega hedging, we implement a **Minimum-Cost Delta-Vega strategy (`DeltaVegaMinCost`)** that uses **Linear Programming** across 2 futures and 4 listed European options to minimize bid-ask transaction costs, subject to no-trade tolerance bands and integer contract rounding.

The backtest tracks daily mark-to-market **Net PnL** (including transaction costs and SOFR interest accrual) separately from physical **Cash Net Balance** (futures variation margin and option cash flows).

## Key Results

| Model | Rebalancing Cadence | Hedging MSE ($10^8$) | Contract Turnover | Hedge Effectiveness |
| :--- | :--- | :---: | :---: | :---: |
| **GBM (Moment Matching)** | Every 2 days | **5.71** | **5,945** | **99.8%** |
| **Bates (Monte Carlo)** | Every 2 days | 19.06 | 16,430 | 99.4% |
| **Heston (Monte Carlo)** | Every 2 days | 91.59 | 11,355 | 97.2% |

* **Simplicity Outperforms Complexity:** While Heston and Bates fit the daily volatility smiles well, re-estimating complex stochastic parameters daily introduces Greek instability and higher turnover under bid-ask spreads. **GBM with Moment Matching** delivered the lowest hedging MSE and cleanest hedge trajectories.
* **Rebalancing Frequency:** Rebalancing every **2 days** with a tight Delta tolerance and a wider Vega tolerance provided the best trade-off between hedging precision and transaction costs.

## Repository Structure & How to Navigate

```text
BrentAsianCollarHedging/
├── config.m                     # Global settings: paths, calendars, liquidity filters, and model parameters
├── MainCleanDatasetTrain.m      # Data preprocessing script to build the clean market dataset
├── data/
│   ├── raw/                     # Raw ICE Brent futures/options quotes and SOFR rates
│   └── processed/               # Cleaned market snapshots ready for calibration and backtesting
├── src/
│   ├── calibration/             # FFT pricing engine, characteristic functions, and daily calibrators
│   ├── pricing/                 # 4D Monte Carlo engines, Moment Matching pricer, and variance reduction
│   ├── greeks/                  # Delta/Vega sensitivity routines and shifted-model builders
│   ├── hedging/                 # Portfolio rebalancing logic and minimum-cost LP solver
│   └── backtest/                # Main backtest runner, PnL/cash accounting, and plotting tools
└── report/                      # Full technical report and diagnostic plots
```

## Quickstart

1. **Configure Global Settings (`config.m`):** Inspect `config.m` to review or adjust market filters (e.g., bid-ask spread thresholds), calendar conventions, Monte Carlo simulation counts, and solver bounds.
2. **Generate Clean Data:** Run `MainCleanDatasetTrain.m` from the root folder to filter raw quotes, align the `COJ21`/`COK21` roll schedule, and save the processed dataset.
3. **Run the Backtest (`src/backtest`):** Open the main backtest script inside `src/backtest` (the core execution hub of the project). Select your desired **valuation dates**, **pricing model** (`GBM`, `Heston`, or `Bates`), and **hedging/rebalancing rules** (`Delta`, `DeltaVega`, or `DeltaVegaMinCost`, rebalancing frequency, and tolerance bands), then run the simulation to generate PnL metrics and diagnostic plots.
