import csv
import json
import math
import statistics
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np


PROJECT_DIR = Path(__file__).resolve().parent
HOUR = timedelta(hours=1)
HOURS_PER_YEAR = 365 * 24
CALIBRATION_START = datetime(2025, 5, 26, tzinfo=timezone.utc)
VALIDATION_START = datetime(2025, 11, 22, tzinfo=timezone.utc)
TEST_START = datetime(2026, 2, 20, tzinfo=timezone.utc)
TEST_END = datetime(2026, 8, 1, tzinfo=timezone.utc)

STRESS_MULTIPLIER = 1.5
HALF_LIVES_HOURS = (6, 12, 24, 48, 72, 168, 336)
QLIKE_HORIZONS_HOURS = (1, 3, 24)
CARRY_HOURS = 14 * 24
LIQUIDATION_HORIZON_HOURS = 3
LIQUIDATION_RISK_BUDGET = 1e-4
STATIC_HORIZON_HOURS = 24
STATIC_RISK_BUDGET = 1e-3
DIAGNOSTIC_GAPS = (0, 0.001, 0.005, 0.01, 0.02)
PROTECTIVE_GAP = 0.005
REBALANCE_BUDGETS_BPS = (5, 10, 20)
BOOTSTRAP_PATHS = 5_000_000
BOOTSTRAP_SEED = 42


def read_csv(filename):
    with (PROJECT_DIR / filename).open(encoding="utf-8", newline="") as file:
        yield from csv.DictReader(file)


def parse_utc(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def hour_grid(start, end):
    return [start + i * HOUR for i in range((end - start) // HOUR)]


def read_prices(filename, column, timestamps):
    values = {}
    for row in read_csv(filename):
        timestamp = parse_utc(row["timestamp_utc"])
        if timestamp in timestamps:
            if timestamp in values:
                raise ValueError(f"{filename}: повторяющаяся метка {timestamp}")
            values[timestamp] = row[column]
    missing = timestamps - values.keys()
    if missing:
        raise ValueError(f"{filename}: нет строки для {min(missing)}")
    return values


def prepare_returns():
    calibration_hours = hour_grid(CALIBRATION_START, VALIDATION_START)
    validation_hours = hour_grid(VALIDATION_START, TEST_START)

    anchor = CALIBRATION_START - HOUR
    hours = [anchor, *calibration_hours, *validation_hours]
    timestamps = set(hours)
    mark = read_prices("hyperliquid_sol_mark_1h.csv", "mark_price", timestamps)
    close = read_prices("hyperliquid_sol_perpetual_1h.csv", "close", timestamps)

    prices = {t: float(mark[t] or close[t]) for t in hours}
    for timestamp, price in prices.items():
        if not math.isfinite(price) or price <= 0:
            raise ValueError(f"Некорректная цена за час {timestamp}: {price}")
    returns = {t: math.log(prices[t] / prices[t - HOUR]) for t in hours[1:]}

    validation_imputed = [not (mark[t] and mark[t - HOUR]) for t in validation_hours]
    imputed_counts = [
        sum(not mark[t] for t in period)
        for period in (calibration_hours, validation_hours)
    ]
    return (
        [returns[t] for t in calibration_hours],
        [returns[t] for t in validation_hours],
        validation_imputed,
        imputed_counts,
        prices[anchor],
    )


def evaluate_ewma(initial_variance, squared_returns, imputed):
    results = []
    end_states = {}

    for half_life in (None, *HALF_LIVES_HOURS):
        decay = 1 if half_life is None else 2 ** (-1 / half_life)
        states = [initial_variance]
        for squared_return in squared_returns:
            states.append(decay * states[-1] + (1 - decay) * squared_return)

        result = {
            "half": half_life,
            "lambda": decay,
            "qlike": {},
            "clean": {},
            "windows": {},
            "state": states[-1],
        }
        for horizon in QLIKE_HORIZONS_HOURS:
            losses = []
            clean_losses = []
            for i in range(len(squared_returns) - horizon + 1):

                future = slice(i, i + horizon)
                forecast_variance = horizon * states[i]
                realized_variance = math.fsum(squared_returns[future])
                loss = math.log(forecast_variance) + realized_variance / forecast_variance
                losses.append(loss)

                if not any(imputed[future]):
                    clean_losses.append(loss)
            result["qlike"][horizon] = statistics.mean(losses)
            result["clean"][horizon] = (
                statistics.mean(clean_losses) if clean_losses else None
            )
            result["windows"][horizon] = [len(losses), len(clean_losses)]
        results.append(result)
        end_states[half_life] = states[1:]
    return results, end_states


def funding_statistics():
    events = []
    for row in read_csv("hyperliquid_sol_funding_1h.csv"):
        timestamp = parse_utc(row["funding_timestamp_utc_raw"])
        if CALIBRATION_START <= timestamp < VALIDATION_START:
            events.append((timestamp, float(row["funding_rate"])))
    events.sort()
    payment_hours = [t.replace(minute=0, second=0, microsecond=0) for t, _ in events]
    if payment_hours != hour_grid(CALIBRATION_START, VALIDATION_START):
        raise ValueError("Funding должен содержать одно начисление на каждый час калибровки")

    rates = [rate for _, rate in events]
    windows = [
        math.fsum(rates[i:i + CARRY_HOURS])
        for i in range(len(rates) - CARRY_HOURS + 1)
    ]
    return {
        "count": len(windows),
        "mean": statistics.mean(windows),
        "median": statistics.median(windows),
        "min": min(windows),
        "max": max(windows),
        "negative": sum(rate < 0 for rate in windows),
        "hourly": statistics.mean(rates),
    }


def execution_costs():

    rows = list(read_csv("sol_slippage_sample_2026-11-01.csv"))
    costs = []
    for venue in ("OKX", "Hyperliquid"):
        sample = [
            row for row in rows
            if row["exchange"] == venue and float(row["requested_notional_at_mid"]) == 1000
        ]
        if len(sample) != 46 or any(row["fully_filled_in_top5"] != "1" for row in sample):
            raise ValueError(f"{venue}: ожидалось 46 полностью исполненных сценариев")
        taker_fees = {float(row["base_taker_fee_bps"]) for row in sample}
        if len(taker_fees) != 1:
            raise ValueError(f"{venue}: комиссии внутри выборки расходятся")
        slippage = statistics.median(float(row["slippage_vs_mid_bps"]) for row in sample)
        costs.append((venue, taker_fees.pop(), slippage))
    return costs


def liquidation_probability(collateral, hours, sigma, drift, maintenance_rate):
    years = hours / HOURS_PER_YEAR
    log_barrier = -math.log((1 + maintenance_rate) * (1 - collateral))
    if log_barrier <= 0:
        return 1.0
    log_drift = drift - sigma ** 2 / 2
    scale = sigma * math.sqrt(2 * years)
    first = math.erfc((log_barrier - log_drift * years) / scale)
    second = math.exp(2 * log_drift * log_barrier / sigma ** 2) * math.erfc(
        (log_barrier + log_drift * years) / scale
    )
    return (first + second) / 2


def collateral_bound(hours, risk_budget, sigma, drift, maintenance_rate, floor=0):
    if liquidation_probability(floor, hours, sigma, drift, maintenance_rate) <= risk_budget:
        return floor
    lower, upper = floor, 1 - 1e-12
    for _ in range(52):
        midpoint = (lower + upper) / 2
        risk = liquidation_probability(midpoint, hours, sigma, drift, maintenance_rate)
        if risk > risk_budget:
            lower = midpoint
        else:
            upper = midpoint
    return upper


def controller_bounds(sigma, drift, max_leverage, maintenance_rate):
    lower = collateral_bound(
        LIQUIDATION_HORIZON_HOURS, LIQUIDATION_RISK_BUDGET, sigma, drift, maintenance_rate
    )
    target = collateral_bound(
        STATIC_HORIZON_HOURS, STATIC_RISK_BUDGET, sigma, drift, maintenance_rate,
        floor=1 / (1 + max_leverage),
    )
    return lower, target


def gap_diagnostics(states, static_target, drift, max_leverage, maintenance_rate):
    sigmas = [STRESS_MULTIPLIER * math.sqrt(HOURS_PER_YEAR * state) for state in states]
    bounds = [
        controller_bounds(sigma, drift, max_leverage, maintenance_rate)
        for sigma in sigmas
    ]

    separations = {
        "M1": [static_target - lower for lower, _ in bounds],
        "M2": [target - lower for lower, target in bounds],
    }
    diagnostics = {}
    for model, gaps in separations.items():
        diagnostics[model] = {
            "min": min(gaps),
            "median": statistics.median(gaps),
            "max": max(gaps),
            "triggers": {delta: sum(gap < delta for gap in gaps) for delta in DIAGNOSTIC_GAPS},
        }
    return diagnostics, bounds[-1], [min(sigmas), statistics.median(sigmas), max(sigmas)]


def daily_funding_statistics():
    events = []
    for row in read_csv("hyperliquid_sol_funding_1h.csv"):
        timestamp = parse_utc(row["funding_timestamp_utc_raw"])
        if CALIBRATION_START <= timestamp < VALIDATION_START:
            events.append((timestamp, float(row["funding_rate"])))
    events.sort()
    hours = [t.replace(minute=0, second=0, microsecond=0) for t, _ in events]
    if hours != hour_grid(CALIBRATION_START, VALIDATION_START):
        raise ValueError("Неполная часовая история funding")
    rates = [rate for _, rate in events]
    windows = [
        math.fsum(rates[i:i + STATIC_HORIZON_HOURS])
        for i in range(len(rates) - STATIC_HORIZON_HOURS + 1)
    ]
    return {"count": len(windows), "mean": statistics.mean(windows)}


def bootstrap_lower_bound(returns, maintenance_rate, analytic_lower):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    returns = np.asarray(returns, dtype=float)
    maxima = np.empty(BOOTSTRAP_PATHS)
    batch_size = 100_000
    for start in range(0, BOOTSTRAP_PATHS, batch_size):
        end = min(start + batch_size, BOOTSTRAP_PATHS)
        paths = rng.choice(returns, size=(end - start, LIQUIDATION_HORIZON_HOURS))
        paths *= STRESS_MULTIPLIER
        maxima[start:end] = np.maximum(0, np.cumsum(paths, axis=1).max(axis=1))
    allowed = math.floor(BOOTSTRAP_PATHS * LIQUIDATION_RISK_BUDGET)
    index = BOOTSTRAP_PATHS - allowed - 1
    quantile = float(np.partition(maxima, index)[index])
    lower = 1 - math.exp(-quantile) / (1 + maintenance_rate)
    lower = math.nextafter(lower, 1.0)

    def hit_count(collateral):
        barrier = -math.log((1 + maintenance_rate) * (1 - collateral))
        return int(np.count_nonzero(maxima >= barrier))

    while hit_count(lower) > allowed:
        lower = math.nextafter(lower, 1.0)
    return {
        "paths": BOOTSTRAP_PATHS,
        "seed": BOOTSTRAP_SEED,
        "numpy_version": np.__version__,
        "horizon_hours": LIQUIDATION_HORIZON_HOURS,
        "stress_multiplier": STRESS_MULTIPLIER,
        "lower": lower,
        "hits_at_lower": hit_count(lower),
        "risk_at_lower": hit_count(lower) / BOOTSTRAP_PATHS,
        "hits_at_analytic_lower": hit_count(analytic_lower),
        "risk_at_analytic_lower": hit_count(analytic_lower) / BOOTSTRAP_PATHS,
    }


def budget_scenarios(lower, target, bootstrap_lower, last_bounds, carry):
    dynamic_lower, dynamic_target = last_bounds
    model_bounds = {
        "B2": (lower, target),
        "B2-bootstrap": (bootstrap_lower, target),
        "M1": (dynamic_lower, target),
        "M2": (dynamic_lower, dynamic_target),
    }
    scenarios = []
    for bps in REBALANCE_BUDGETS_BPS:
        fraction = bps / 10_000
        models = {}
        for model, (model_lower, nominal_target) in model_bounds.items():
            adjusted_target = max(nominal_target, model_lower + PROTECTIVE_GAP)
            upper = adjusted_target + fraction / carry if carry > 0 else None
            models[model] = {
                "lower": model_lower,
                "target": adjusted_target,
                "upper": upper,
                "upper_active": upper is not None and upper < 1,
                "dynamic": model in ("M1", "M2"),
            }
        scenarios.append({
            "budget_bps_of_capital": bps,
            "budget_fraction": fraction,
            "bounds_at_test_start": models,
        })
    return scenarios


def main():
    calibration, validation, imputed, imputed_counts, anchor_price = prepare_returns()
    mean = statistics.mean(calibration)
    variance = statistics.variance(calibration)
    annual_sigma = math.sqrt(HOURS_PER_YEAR * variance)

    drift = HOURS_PER_YEAR * mean + annual_sigma ** 2 / 2

    centered_squares = [(value - mean) ** 2 for value in validation]
    rows, states = evaluate_ewma(variance, centered_squares, imputed)

    selected = min(rows[1:], key=lambda row: row["qlike"][LIQUIDATION_HORIZON_HOURS])
    half_life = selected["half"]

    with (PROJECT_DIR / "hyperliquid_sol_margin_parameters.json").open(encoding="utf-8") as file:
        tiers = json.load(file)["tiers"]
    tier = next(tier for tier in tiers if tier["lower_bound_notional_usdc"] == 0)
    max_leverage = tier["max_leverage"]
    maintenance_rate = tier["maintenance_margin_rate"]
    lower, target = controller_bounds(
        STRESS_MULTIPLIER * annual_sigma, drift, max_leverage, maintenance_rate
    )
    risk, last_bounds, sigma_range = gap_diagnostics(
        states[half_life], target, drift, max_leverage, maintenance_rate
    )
    selected.update(risk=risk, last_bounds=last_bounds, sigma_range=sigma_range)

    funding = funding_statistics()
    result = {
        "mean": mean,
        "var": variance,
        "sigma": annual_sigma,
        "mu": drift,
        "mark_anchor": anchor_price,
        "imputed": imputed_counts,
        "costs": execution_costs(),
        "funding": funding,
        "bounds": [lower, target],
        "rows": rows,
        "selected_half_life_hours": half_life,
        "selected_lambda": selected["lambda"],

        "b2_upper_trigger_budget_limit_fraction": max(0, (1 - target) * funding["mean"]),
    }
    daily_funding = daily_funding_statistics()
    bootstrap = bootstrap_lower_bound(calibration, maintenance_rate, lower)
    result.update({
        "funding_24h": daily_funding,
        "bootstrap": bootstrap,
        "risk_parameters": {
            "stress_multiplier": STRESS_MULTIPLIER,
            "hours_per_year": HOURS_PER_YEAR,
            "liquidation_horizon_hours": LIQUIDATION_HORIZON_HOURS,
            "liquidation_risk_budget": LIQUIDATION_RISK_BUDGET,
            "static_horizon_hours": STATIC_HORIZON_HOURS,
            "static_risk_budget": STATIC_RISK_BUDGET,
            "carry_horizon_hours": CARRY_HOURS,
            "max_leverage": max_leverage,
            "maintenance_rate": maintenance_rate,
            "protective_gap": PROTECTIVE_GAP,
        },
        "periods_utc_end_exclusive": {
            "calibration": [CALIBRATION_START.isoformat(), VALIDATION_START.isoformat()],
            "validation": [VALIDATION_START.isoformat(), TEST_START.isoformat()],
            "test": [TEST_START.isoformat(), TEST_END.isoformat()],
        },
        "ewma_variance_at_test_start": selected["state"],
        "execution_cost_pair_rate_equal_notionals": sum(fee + slip for _, fee, slip in result["costs"]) / 10_000,
        "rebalance_budget_scenarios": budget_scenarios(
            lower, target, bootstrap["lower"], last_bounds, funding["mean"]
        ),
    })
    output = PROJECT_DIR / "calibration_results.json"
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Результаты сохранены: {output}")


if __name__ == "__main__":
    main()
