import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import log_ndtr


HOURS_PER_YEAR = 8760
CALIBRATION_START = '2024-11-29'
VALIDATION_START = '2025-05-28'
TEST_START = '2025-08-26'
TEST_END = '2026-08-01'
STRESS = 1.5
HALF_LIVES = (6, 12, 24, 48, 72, 168, 336)
H_LIQ = 3
EPS_LIQ = 1e-4
BOOTSTRAP_PATHS = 5_000_000
BOOTSTRAP_SEED = 42
H_STAT = 24
EPS_STAT = 1e-3
H_CARRY = 336
DELTA = 0.005
CAPITAL = 10000
COST_NOTIONAL = 1000
BUDGETS_BPS = (5, 10, 20)


FILES = {
    'mark': ('hyperliquid_mark_price_1h.csv', 'hyperliquid_mark_price_1h (4)(2).csv'),
    'trade': ('hyperliquid_perpetual_1h.csv', 'hyperliquid_perpetual_1h (3)(2).csv'),
    'funding': ('hyperliquid_funding_1h.csv', 'hyperliquid_funding_1h (4)(2).csv'),
    'margin': ('hyperliquid_margin_parameters.json', 'hyperliquid_margin_parameters (3)(2).json'),
    'spot_cost': ('arbitrum_uniswap_v3_execution_sample_2026-11-01.csv', 'arbitrum_uniswap_v3_execution_sample_2026-11-01 (2)(2).csv'),
    'perp_cost': ('hyperliquid_execution_sample_2026-11-01.csv', 'hyperliquid_execution_sample_2026-11-01 (2)(2).csv'),
    'gas': ('arbitrum_uniswap_v3_gas_sample_2026-11-01.csv', 'arbitrum_uniswap_v3_gas_sample_2026-11-01 (2)(2).csv'),
}


def input_path(directory, key):
    for name in reversed(FILES[key]):
        path = directory / name
        if path.is_file():
            return path
    path = directory / FILES[key][1].replace(')(2).', ')(1).')
    if path.is_file():
        return path
    raise FileNotFoundError(FILES[key][0])


def read_series(path, column, grid):
    frame = pd.read_csv(path, usecols=['instrument', 'timestamp_utc', column])
    frame['timestamp_utc'] = pd.to_datetime(frame['timestamp_utc'], utc=True)
    if frame.duplicated(['instrument', 'timestamp_utc']).any():
        raise ValueError(f'Duplicate timestamps: {path.name}')
    return frame.pivot(index='timestamp_utc', columns='instrument', values=column).reindex(grid)


def liquidation_probability(alpha, hours, sigma, mu, theta):
    if alpha >= 1:
        return 0.0
    b = -math.log((1 + theta) * (1 - alpha))
    if b <= 0:
        return 1.0
    h = hours / HOURS_PER_YEAR
    m = mu - sigma ** 2 / 2
    scale = sigma * math.sqrt(h)
    first = log_ndtr((m * h - b) / scale)
    second = 2 * m * b / sigma ** 2 + log_ndtr((-m * h - b) / scale)
    return min(1.0, math.exp(first) + math.exp(second))


def bound(hours, epsilon, sigma, mu, theta, floor=0.0):
    if liquidation_probability(floor, hours, sigma, mu, theta) <= epsilon:
        return floor
    lo, hi = floor, 1.0
    for _ in range(52):
        mid = (lo + hi) / 2
        if liquidation_probability(mid, hours, sigma, mu, theta) > epsilon:
            lo = mid
        else:
            hi = mid
    return hi


def bounds(sigma, mu, theta, max_leverage):
    return (
        bound(H_LIQ, EPS_LIQ, sigma, mu, theta),
        bound(H_STAT, EPS_STAT, sigma, mu, theta, 1 / (1 + max_leverage)),
    )


def bootstrap_lower(cal, theta, analytic_lower):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    paths = rng.choice(cal, size=(BOOTSTRAP_PATHS, H_LIQ), replace=True)
    paths *= STRESS
    np.cumsum(paths, axis=1, out=paths)
    maxima = np.maximum(0, paths.max(axis=1))
    del paths
    maxima.sort()

    def risk(alpha):
        if alpha >= 1:
            return 0.0
        barrier = -math.log((1 + theta) * (1 - alpha))
        count = BOOTSTRAP_PATHS - np.searchsorted(maxima, barrier, side='left')
        return float(count / BOOTSTRAP_PATHS)

    lo, hi = 0.0, 1.0
    for _ in range(52):
        mid = (lo + hi) / 2
        if risk(mid) > EPS_LIQ:
            lo = mid
        else:
            hi = mid
    return {'alpha_lower_bootstrap': hi,
            'bootstrap_lower_risk': risk(hi),
            'bootstrap_risk_at_analytic_lower': risk(analytic_lower),
            'bootstrap_minus_analytic_lower': hi - analytic_lower}


def ewma(initial, squares):
    scores = []
    for half_life in (None, *HALF_LIVES):
        decay = 1.0 if half_life is None else 2 ** (-1 / half_life)
        state = initial
        forecasts = []
        for value in squares:
            forecasts.append(state)
            state = decay * state + (1 - decay) * value
        losses = {}
        for horizon in (1, 3, 24):
            predicted = horizon * np.array(forecasts[:len(squares) - horizon + 1])
            realized = np.convolve(squares, np.ones(horizon), mode='valid')
            losses[str(horizon)] = float(np.mean(np.log(predicted) + realized / predicted))
        scores.append({'half_life_hours': half_life, 'lambda': decay, 'qlike': losses, 'end_variance': state})
    return scores, min(scores[1:], key=lambda row: row['qlike']['3'])


def costs(asset, spot, perp, gas):
    rows = {}
    gas_sample = gas.loc[gas['asset'] == asset, 'gas_cost_usdc_estimated']
    gas_median = float(gas_sample.median())
    for q in (100, 1000, 10000):
        s = spot[(spot['asset'] == asset) & (spot['notional_usdc'] == q)]
        p = perp[(perp['market'] == asset + '-PERP') & (perp['requested_notional_at_mid'] == q)]
        filled = p[p['fully_filled_in_top5'] == 1]
        if len(s) != 8 or len(p) != 46 or filled.empty or gas_sample.empty:
            raise ValueError(f'Incomplete cost sample: {asset}, {q}')
        spot_bps = float(s['total_fee_and_impact_bps'].median())
        perp_bps = float(filled['slippage_vs_mid_bps'].median())
        fee_bps = float(filled['base_taker_fee_bps'].median())
        rate = (spot_bps + perp_bps + fee_bps) / 10000 + gas_median / q
        rows[str(q)] = {'rate': rate, 'bps': rate * 10000, 'spot_total_bps': spot_bps,
                        'perp_slippage_bps': perp_bps, 'perp_fee_bps': fee_bps,
                        'gas_usdc': gas_median, 'gas_count': len(gas_sample), 'filled': len(filled), 'total': len(p)}
    return rows


def funding_stats(rates, horizon):
    windows = np.convolve(rates, np.ones(horizon), mode='valid')
    return {'mean': float(windows.mean()), 'windows': len(windows),
            'negative_windows': int((windows < 0).sum())}


def calibrate(asset, mark, trade, funding, margin, spot_cost, perp_cost, gas):
    name = asset + '-PERP'
    prices = mark[name].fillna(trade[name])
    if (prices.dropna() <= 0).any():
        raise ValueError(f'Nonpositive price: {asset}')
    returns = np.log(prices / prices.shift(1))
    is_cal = prices.index < pd.Timestamp(VALIDATION_START, tz='UTC')
    cal = returns[is_cal].dropna().to_numpy()
    val = returns[~is_cal].to_numpy()
    rates = funding.loc[is_cal, name].to_numpy()
    if len(rates) != 4320 or len(val) != 2160 or not np.isfinite(rates).all() or not np.isfinite(val).all():
        raise ValueError(f'Incomplete funding or validation returns: {asset}')
    mean = float(cal.mean())
    variance = float(cal.var(ddof=1))
    sigma = math.sqrt(HOURS_PER_YEAR * variance)
    mu = HOURS_PER_YEAR * mean + sigma ** 2 / 2
    sigma0 = STRESS * sigma
    scores, selected = ewma(variance, (val - mean) ** 2)
    sigma_test = STRESS * math.sqrt(HOURS_PER_YEAR * selected['end_variance'])
    instrument = margin['instruments'][name]
    tier = instrument['tiers'][0]
    theta = tier['maintenance_margin_rate']
    max_leverage = tier['max_leverage']
    lower, target = bounds(sigma0, mu, theta, max_leverage)
    dynamic_lower, dynamic_target = bounds(sigma_test, mu, theta, max_leverage)
    carry = funding_stats(rates, H_CARRY)
    daily = funding_stats(rates, H_STAT)
    cost_rows = costs(asset, spot_cost, perp_cost, gas)
    c = cost_rows[str(COST_NOTIONAL)]['rate']
    bootstrap = bootstrap_lower(cal, theta, lower)
    scenarios = {}
    for bps in BUDGETS_BPS:
        budget = CAPITAL * bps / 10000
        models = {}
        for model, low, nominal in [('B2', lower, target),
                                    ('B2-bootstrap', bootstrap['alpha_lower_bootstrap'], target),
                                    ('M1', dynamic_lower, target), ('M2', dynamic_lower, dynamic_target)]:
            adjusted = max(nominal, low + DELTA)
            upper = adjusted + budget / (CAPITAL * carry['mean']) if carry['mean'] > 0 else None
            models[model] = {'lower': low, 'nominal_target': nominal, 'target': adjusted,
                             'upper': upper, 'upper_active': upper is not None and upper < 1 and adjusted < 1}
        scenarios[str(bps)] = {'budget_usdc': budget, 'max_rebalance_notional_usdc': budget / c, 'models': models}
    return {'calibration_returns': len(cal), 'validation_returns': len(val),
            'calibration_missing_mark': int(mark.loc[is_cal, name].isna().sum()),
            'calibration_missing_after_fallback': int(prices[is_cal].isna().sum()),
            'validation_missing_mark': int(mark.loc[~is_cal, name].isna().sum()),
            'mean_hourly_log_return': mean, 'variance_hourly': variance, 'sigma_annual': sigma,
            'sigma_stressed': sigma0, 'mu_annual': mu, 'ewma_candidates': scores,
            'ewma_selected': selected, 'sigma_stressed_at_test_start': sigma_test,
            'funding_hourly_mean': float(rates.mean()), 'funding_24h': daily, 'funding_336h': carry,
            'static_target_is_carry_optimum': daily['mean'] > 0, 'maintenance_margin': theta,
            'max_leverage': max_leverage, 'size_decimals': instrument['size_decimals'],
            'alpha_min': 1 / (1 + max_leverage), 'alpha_lower': lower, 'alpha_target': target,
            'analytic_lower_risk': liquidation_probability(lower, H_LIQ, sigma0, mu, theta),
            **bootstrap,
            'analytic_target_risk': liquidation_probability(target, H_STAT, sigma0, mu, theta),
            'dynamic_lower_at_test_start': dynamic_lower,
            'dynamic_nominal_target_at_test_start': dynamic_target, 'execution_cost_rate': c,
            'execution_cost_samples': cost_rows, 'rebalance_scenarios': scenarios}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('data_dir', nargs='?', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent / 'calibration_results_eth_link.json')
    args = parser.parse_args()
    paths = {key: input_path(args.data_dir, key) for key in FILES}
    grid = pd.date_range(CALIBRATION_START, TEST_START, freq='h', inclusive='left', tz='UTC')
    mark = read_series(paths['mark'], 'mark_price', grid)
    trade = read_series(paths['trade'], 'close', grid)
    funding = read_series(paths['funding'], 'funding_rate', grid)
    margin = json.loads(paths['margin'].read_text(encoding='utf-8'))
    spot_cost = pd.read_csv(paths['spot_cost'])
    perp_cost = pd.read_csv(paths['perp_cost'])
    gas = pd.read_csv(paths['gas'])
    result = {'periods_utc_end_exclusive': {'calibration': [CALIBRATION_START, VALIDATION_START],
                                           'validation': [VALIDATION_START, TEST_START], 'test': [TEST_START, TEST_END]},
              'settings': {'hours_per_year': HOURS_PER_YEAR, 'stress': STRESS, 'h_liq': H_LIQ, 'eps_liq': EPS_LIQ,
                           'bootstrap_paths_per_asset': BOOTSTRAP_PATHS, 'bootstrap_seed': BOOTSTRAP_SEED,
                            'h_stat': H_STAT, 'eps_stat': EPS_STAT, 'h_carry': H_CARRY, 'delta': DELTA,
                           'initial_capital_usdc': CAPITAL, 'cost_reference_notional_usdc': COST_NOTIONAL,
                           'budget_bps': BUDGETS_BPS, 'numpy_version': np.__version__, 'cost_sample_date': '2026-11-01'},
              'input_files': {key: path.name for key, path in paths.items()}, 'assets': {}}
    for asset in ('ETH', 'LINK'):
        result['assets'][asset] = calibrate(asset, mark, trade, funding, margin, spot_cost, perp_cost, gas)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(args.output)


if __name__ == '__main__':
    main()
