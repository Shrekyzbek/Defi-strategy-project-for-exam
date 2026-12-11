import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from fractal.core.base import Action, ActionToTake, BaseStrategy, NamedEntity, Observation
from fractal.core.base.entity import BaseEntity, GlobalState, InternalState
from fractal.core.entities import (
    AaveEntity, AaveGlobalState, HyperliquidEntity, HyperliquidGlobalState,
    UniswapV3SpotEntity, UniswapV3SpotGlobalState,
)
from calibrate import bounds

HOUR = pd.Timedelta(hours=1)
TOL = 1e-8
MODELS = ('B1', 'B2', 'B2-bootstrap', 'M1', 'M2')
ROOT = Path(__file__).resolve().parent


def locate(directory, name, alternatives=()):
    for filename in (name, *alternatives):
        path = directory / filename
        if path.is_file():
            return path
    raise FileNotFoundError(name)


def series(path, instrument, columns, grid):
    data = pd.read_csv(path, usecols=['instrument', 'timestamp_utc', *columns])
    data = data.loc[data.instrument == instrument].copy()
    data.index = pd.to_datetime(data.pop('timestamp_utc'), utc=True, format='mixed')
    if not data.index.is_unique or not data.index.equals(data.index.floor('h')):
        raise ValueError(f'Invalid timestamps: {path.name}, {instrument}')
    return data[columns].sort_index().reindex(grid)


def market(directory, config, asset):
    cfg = config['assets'][asset]
    files = config['input_files']
    periods = config['periods_utc_end_exclusive']
    cal_start, cal_end = pd.to_datetime(periods['calibration'], utc=True)
    start, end = pd.to_datetime(periods['test'], utc=True)
    grid = pd.date_range(cal_start, end - HOUR, freq='h')
    test = grid[grid >= start]
    instrument = asset + '-PERP'
    trade = series(locate(directory, files['trade'], ('hyperliquid_perpetual_1h (3).csv', 'hyperliquid_perpetual_1h.csv')), instrument, ['open', 'high', 'close'], grid)
    mark = series(locate(directory, files['mark'], ('hyperliquid_mark_price_1h (4).csv', 'hyperliquid_mark_price_1h.csv')), instrument, ['mark_price'], grid).mark_price
    oracle = series(locate(directory, 'hyperliquid_oracle_price_1h (4)(2).csv', ('hyperliquid_oracle_price_1h (4).csv', 'hyperliquid_oracle_price_1h.csv')), instrument, ['oracle_price'], grid).oracle_price
    funding = series(locate(directory, files['funding'], ('hyperliquid_funding_1h (4).csv', 'hyperliquid_funding_1h.csv')), instrument, ['funding_rate', 'funding_timestamp_utc_raw'], grid)
    graph = locate(directory, 'arbitrum_uniswap_v3_spot_the_graph_1h.csv', ('arbitrum_uniswap_v3_spot_the_graph_1h(2).csv',))
    gecko = locate(directory, 'arbitrum_uniswap_v3_spot_1h (3)(2).csv', ('arbitrum_uniswap_v3_spot_1h (3).csv', 'arbitrum_uniswap_v3_spot_1h.csv'))
    switch = pd.Timestamp('2026-05-05', tz='UTC')

    def pool(instrument):
        first = series(graph, instrument, ['open', 'close'], grid)
        second = series(gecko, instrument, ['open', 'close'], grid)
        return pd.concat([first.loc[first.index < switch], second.loc[second.index >= switch]])

    weth = pool('WETH/USDC')
    if asset == 'LINK':
        link = pool('LINK/WETH')
        open_filled = link.open.isna()
        close_filled = link.close.isna()
        link_open = link.open.fillna(link.close.ffill().shift())
        link_close = link.close.ffill()
        spot_open = weth.open * link_open
        spot_close = weth.close * link_close
    else:
        open_filled = close_filled = pd.Series(False, index=grid)
        spot_open, spot_close = weth.open, weth.close

    price = mark.fillna(trade.close)
    returns = np.log(price / price.shift())
    rv = np.sqrt(8760 * returns.pow(2).rolling(24, min_periods=24).mean()).shift()
    past = rv.loc[(rv.index > cal_start) & (rv.index <= cal_end)].dropna()
    q1, q2 = past.quantile([1 / 3, 2 / 3])
    carry24 = funding.funding_rate.rolling(24, min_periods=24).sum().shift()
    apy_frame = pd.read_csv(locate(directory, 'aave_v3_usdc_supply_apy_1d.csv'))
    apy_frame.index = pd.to_datetime(apy_frame.observation_timestamp_utc, utc=True, format='mixed')
    if not apy_frame.index.is_unique:
        raise ValueError('Duplicate Aave observations')
    apy = apy_frame.supply_apy_base.sort_index().reindex(grid, method='ffill')
    frame = pd.DataFrame({
        'spot_open': spot_open, 'spot_close': spot_close,
        'spot_open_filled': open_filled, 'spot_close_filled': close_filled,
        'perp_open': trade.open, 'perp_close': trade.close, 'perp_high': trade.high,
        'mark': price, 'mark_filled': mark.isna(),
        'oracle_previous': oracle.fillna(trade.close).shift(),
        'oracle_previous_filled': oracle.isna().shift(1, fill_value=False),
        'funding_rate': funding.funding_rate,
        'funding_raw': pd.to_datetime(funding.funding_timestamp_utc_raw, utc=True, format='mixed'),
        'return_mark': returns, 'rv24': rv, 'funding24': carry24, 'apy': apy,
    }).loc[test].copy()
    frame['volatility_regime'] = np.select([frame.rv24 <= q1, frame.rv24 <= q2], ['low', 'medium'], default='high')
    frame['funding_regime'] = np.where(frame.funding24 > 0, 'positive', 'nonpositive')
    frame['regime'] = frame.volatility_regime + '_' + frame.funding_regime
    if len(frame) != 8160 or frame.isna().any().any():
        raise ValueError(f'Incomplete test grid: {asset}')
    if (frame[['spot_open', 'spot_close', 'perp_open', 'perp_close', 'perp_high', 'mark', 'oracle_previous']] <= 0).any().any():
        raise ValueError(f'Nonpositive price: {asset}')
    if (frame.perp_high < frame[['perp_open', 'perp_close']].max(axis=1)).any():
        raise ValueError(f'Invalid trade high: {asset}')
    if int(frame.mark_filled.sum()) != 65 or int(frame.spot_close_filled.sum()) != (656 if asset == 'LINK' else 0):
        raise ValueError(f'Unexpected missing-price counts: {asset}, check input version')
    deviation = (frame.funding_raw - frame.index).dt.total_seconds()
    if (deviation.abs() > 0.261001).any():
        raise ValueError(f'Unexpected funding timestamp: {asset}')
    if not np.isfinite(frame.select_dtypes(include='number').to_numpy()).all():
        raise ValueError(f'Nonfinite input: {asset}')
    frame.attrs['rv_terciles'] = [float(q1), float(q2)]
    missing = frame.spot_close_filled
    gap_lengths = missing.groupby((missing != missing.shift()).cumsum()).sum()
    frame.attrs['max_consecutive_spot_close_fill'] = int(gap_lengths.max())
    frame.attrs['oracle_raw_missing'] = int(oracle.loc[test].isna().sum())
    frame.attrs['oracle_used_fallback'] = int(frame.oracle_previous_filled.sum())
    if frame.attrs['max_consecutive_spot_close_fill'] != (5 if asset == 'LINK' else 0):
        raise ValueError(f'Unexpected spot gap length: {asset}')
    if frame.attrs['oracle_raw_missing'] != 41 or frame.attrs['oracle_used_fallback'] != 41:
        raise ValueError(f'Unexpected oracle coverage: {asset}')
    return frame


@dataclass
class Bar(GlobalState):
    phase: str
    spot: float
    perp: float
    high: float = 0.0
    trade_close: float = 0.0
    rate: float = 0.0
    oracle: float = 0.0
    filled: bool = False
    last: bool = False
    variance: float = 0.0
    sigma: float = 0.0
    lower: float = 0.0
    target: float = 0.0


@dataclass
class Account(InternalState):
    qty: float = 0.0
    short_qty: float = 0.0
    margin: float = 0.0
    cash: float = 0.0
    equity: float = 0.0
    alpha: float = 0.0
    leverage: float = 0.0
    liquidation_price: float = float('nan')
    lower: float = float('nan')
    target: float = float('nan')
    upper: float = float('nan')
    variance: float = float('nan')
    sigma: float = float('nan')
    pending: str = ''
    halted: bool = False
    unhedged: bool = False
    event: str = 'hold'
    funding: float = 0.0
    cost: float = 0.0
    spot_turnover: float = 0.0
    perp_turnover: float = 0.0
    partial: int = 0
    full: int = 0
    lower_violation: int = 0
    liquidation: int = 0
    protective_exit: int = 0
    imputed_trade: int = 0
    isolated_floor: float = 0.0
    exit_price: float = float('nan')


class ProtocolPerp(HyperliquidEntity):
    def _check_liquidation(self):
        return False


class BasisBook(BaseEntity):
    def __init__(self, cfg, settings, model, budget):
        self.cfg = cfg
        self.settings = settings
        self.model = model
        self.budget = budget
        self.capital = float(settings['initial_capital_usdc'])
        self.c = cfg['execution_cost_rate']
        self.lmax = cfg['max_leverage']
        self.step_size = 10 ** -cfg['size_decimals']
        self.carry = cfg['funding_336h']['mean']
        self.spot = UniswapV3SpotEntity(trading_fee=0.0)
        self.hedge = ProtocolPerp(trading_fee=0.0, max_leverage=self.lmax)
        super().__init__()

    def _initialize_states(self):
        self._global_state = None
        self._internal_state = Account(cash=self.capital, equity=self.capital)
        self.spot.action_deposit(self.capital)

    @property
    def balance(self):
        return self.spot.balance + self.hedge.balance

    def sync(self):
        a = self.internal_state
        a.qty = self.spot.internal_state.amount
        a.short_qty = -self.hedge.size
        a.margin = self.hedge.balance
        a.cash = self.spot.internal_state.cash
        a.equity = self.balance
        a.alpha = a.margin / a.equity if a.equity > 0 else float('nan')
        a.leverage = self.hedge.leverage
        a.liquidation_price = self.hedge.liquidation_price
        if not a.unhedged and abs(a.qty - a.short_qty) > TOL:
            raise AssertionError('Unequal spot and short quantities')
        if a.cash < -TOL or a.qty < -TOL or a.short_qty < -TOL:
            raise AssertionError('Invalid portfolio balance')

    def update_state(self, state):
        a = self.internal_state
        self._global_state = state
        for key in ('funding', 'cost', 'spot_turnover', 'perp_turnover', 'partial', 'full',
                    'lower_violation', 'liquidation', 'protective_exit', 'imputed_trade', 'isolated_floor'):
            setattr(a, key, 0)
        a.event, a.exit_price = 'hold', float('nan')
        self.spot.update_state(UniswapV3SpotGlobalState(price=state.spot))
        a.funding = -self.hedge.size * state.oracle * state.rate
        self.hedge.update_state(HyperliquidGlobalState(mark_price=state.perp, funding_rate=state.rate * state.oracle / state.perp))
        if self.model in ('M1', 'M2'):
            a.variance, a.sigma = state.variance, state.sigma
        else:
            a.variance, a.sigma = self.cfg['variance_hourly'], self.cfg['sigma_stressed']
        if self.model == 'B1':
            a.lower, a.target, a.upper = float('nan'), self.cfg['alpha_target'], float('nan')
        else:
            a.lower = {'B2': self.cfg['alpha_lower'], 'B2-bootstrap': self.cfg['alpha_lower_bootstrap'],
                       'M1': state.lower, 'M2': state.lower}[self.model]
            nominal = state.target if self.model == 'M2' else self.cfg['alpha_target']
            a.target = max(nominal, a.lower + self.settings['delta'])
            a.upper = a.target + self.budget / (self.capital * self.carry) if self.carry > 0 else float('inf')
        self.sync()

    def rounded(self, quantity):
        return round(math.floor(max(0.0, quantity) / self.step_size + 1e-10) * self.step_size,
                     self.cfg['size_decimals'])

    def trade_log(self, spot_q, perp_q, perp_price, cost, event):
        a, b = self.internal_state, self.global_state
        a.spot_turnover += abs(spot_q) * b.spot
        a.perp_turnover += abs(perp_q) * perp_price
        a.cost += cost
        a.imputed_trade += int(bool(spot_q) and b.filled)
        a.event = event if a.event == 'hold' else a.event + '+' + event
        self.record_execution(event, abs(spot_q) * b.spot + abs(perp_q) * perp_price, cost)

    def action_open(self):
        a, b = self.internal_state, self.global_state
        if a.target >= 1:
            a.halted = True
            a.protective_exit = 1
            a.event = 'protective_exit'
            return
        share = 1 - a.target
        desired = share * self.capital / (b.spot * (1 + share * self.c))
        cap = (self.capital - TOL) / (b.spot * (1 + self.c) + b.perp / self.lmax)
        qty = self.rounded(min(desired, cap))
        if qty <= 0:
            raise ValueError('Initial position is below the quantity step')
        q = qty * b.spot
        cost = self.c * q
        equity = self.capital - cost
        margin = max(a.target * equity, qty * b.perp / self.lmax + TOL)
        margin = min(margin, equity - q)
        self.spot.action_buy(q)
        self.spot.action_withdraw(cost)
        margin = min(margin, self.spot.internal_state.cash)
        self.spot.action_withdraw(margin)
        self.hedge.action_deposit(margin)
        self.hedge.action_open_position(-qty)
        self.trade_log(qty, qty, b.perp, cost, 'open')
        self.sync()
        if abs(self.balance - equity) > 1e-6:
            raise AssertionError('Opening accounting mismatch')

    def trigger(self):
        a = self.internal_state
        if self.model == 'B1' or a.halted or a.short_qty <= 0:
            return ''
        if a.target >= 1:
            return 'protective_exit'
        if a.alpha < a.lower:
            return 'lower'
        if a.upper < 1 and a.alpha > a.upper:
            return 'upper'
        return ''

    def action_rebalance(self, reason):
        a, b = self.internal_state, self.global_state
        before = self.balance
        qty = a.short_qty
        share = 1 - a.target
        numerator = share * before - qty * b.spot - a.cash
        sign = 1 if numerator > 0 else -1
        if sign != (1 if reason == 'upper' else -1):
            return
        desired = abs(numerator) / (b.spot * (1 + sign * share * self.c))
        cap = self.budget / (self.c * b.spot)
        if sign > 0:
            feasible = max(0.0, (a.margin - qty * b.perp / self.lmax - TOL) /
                           (b.spot * (1 + self.c) + b.perp / self.lmax))
        else:
            feasible = qty
        amount = self.rounded(min(desired, cap, feasible))
        while amount > 0 and (self.c * b.spot * amount > self.budget + 1e-10 or amount > feasible + 1e-10):
            amount = self.rounded(amount - self.step_size)
        if amount <= 0:
            a.event = 'blocked_' + reason
            return
        q = b.spot * amount
        cost = self.c * q
        if sign > 0:
            if a.margin - q - cost < (qty + amount) * b.perp / self.lmax:
                raise AssertionError('Initial margin constraint')
            self.hedge.action_withdraw(q + cost)
            self.spot.action_deposit(q)
            self.spot.action_buy(q)
            self.hedge.action_open_position(-amount)
        else:
            self.hedge.action_open_position(amount)
            sold = min(amount, self.spot.internal_state.amount)
            self.spot.action_sell(sold)
            proceeds = min(sold * b.spot, self.spot.internal_state.cash)
            self.spot.action_withdraw(proceeds)
            self.hedge.action_deposit(proceeds - cost)
        self.trade_log(amount, amount, b.perp, cost, reason)
        a.partial = int(amount + self.step_size + 1e-9 < desired)
        a.full = 1 - a.partial
        self.sync()
        if abs(self.balance - (before - cost)) > 1e-6 or abs(a.cost - cost) > TOL:
            raise AssertionError('Rebalance accounting mismatch')
        if a.short_qty > 0 and a.margin <= self.hedge.maintenance_margin:
            raise AssertionError('Rebalance violated maintenance margin')
        if a.short_qty <= 0:
            self.release_margin()
            a.halted = True
            self.sync()

    def release_margin(self):
        amount = self.hedge.balance
        if amount < 0:
            self.internal_state.isolated_floor += -amount
            self.hedge.action_deposit(-amount)
            amount = self.hedge.balance
        if amount > 0:
            self.hedge.action_withdraw(amount)
            self.spot.action_deposit(amount)

    def action_liquidate(self, exit_price):
        a, b = self.internal_state, self.global_state
        qty = -self.hedge.size
        self.hedge.update_state(HyperliquidGlobalState(mark_price=exit_price, funding_rate=0.0))
        self.hedge.action_open_position(qty)
        self.release_margin()
        self.hedge.update_state(HyperliquidGlobalState(mark_price=b.perp, funding_rate=0.0))
        a.halted, a.unhedged, a.pending = True, True, ''
        a.liquidation, a.exit_price = 1, exit_price
        self.trade_log(0, qty, exit_price, 0, 'liquidation')
        self.sync()

    def action_sell_unhedged(self):
        a, b = self.internal_state, self.global_state
        qty = self.spot.internal_state.amount
        cost = qty * b.spot * self.c
        self.spot.action_sell(qty)
        self.spot.action_withdraw(cost)
        a.unhedged = False
        self.trade_log(qty, 0, b.perp, cost, 'liquidation_spot_close')
        self.sync()

    def action_close(self, reason):
        a, b = self.internal_state, self.global_state
        before = self.balance
        qty = self.spot.internal_state.amount
        short = -self.hedge.size
        cost = qty * b.spot * self.c
        execution = b.trade_close if b.phase == 'close' else b.perp
        fill_pnl = short * (b.perp - execution)
        self.hedge.update_state(HyperliquidGlobalState(mark_price=execution, funding_rate=0.0))
        self.hedge.action_open_position(short)
        self.hedge.update_state(HyperliquidGlobalState(mark_price=b.perp, funding_rate=0.0))
        self.release_margin()
        self.spot.action_sell(qty)
        self.spot.action_withdraw(cost)
        a.halted, a.pending = True, ''
        a.protective_exit = int(reason == 'protective_exit')
        self.trade_log(qty, short, execution, cost, reason)
        self.sync()
        if abs(self.balance - (before + fill_pnl - cost + a.isolated_floor)) > 1e-6:
            raise AssertionError('Closing accounting mismatch')


class Controller(BaseStrategy):
    def __init__(self, cfg, settings, model, budget):
        self.cfg, self.settings, self.model, self.budget = cfg, settings, model, budget
        super().__init__()

    def set_up(self):
        self.book = BasisBook(self.cfg, self.settings, self.model, self.budget)
        self.register_entity(NamedEntity('basis', self.book))
        self.started = False

    def action(self, name, **args):
        return ActionToTake('basis', Action(name, args))

    def predict(self):
        book = self.book
        a, b = book.internal_state, book.global_state
        if b.phase == 'open':
            if a.unhedged:
                return [self.action('sell_unhedged')]
            if a.halted:
                return []
            if not self.started:
                self.started = True
                return [self.action('open')]
            if a.short_qty > 0 and a.margin <= book.hedge.maintenance_margin:
                return [self.action('liquidate', exit_price=b.perp)]
            reason = a.pending
            a.pending = ''
            if reason and book.trigger() == reason:
                if reason == 'protective_exit':
                    return [self.action('close', reason=reason)]
                return [self.action('rebalance', reason=reason)]
            if reason:
                a.event = 'cancelled_' + reason
            return []
        if a.unhedged:
            return [self.action('sell_unhedged')] if b.last else []
        if a.halted:
            return []
        if a.short_qty > 0 and max(b.high, b.perp) >= a.liquidation_price:
            actions = [self.action('liquidate', exit_price=a.liquidation_price)]
            if b.last:
                actions.append(self.action('sell_unhedged'))
            return actions
        a.lower_violation = int(self.model != 'B1' and a.alpha < a.lower)
        if b.last:
            return [self.action('close', reason='final_close')] if a.short_qty > 0 else []
        a.pending = book.trigger()
        return []


class Lender(BaseStrategy):
    def __init__(self, capital):
        self.capital = capital
        super().__init__()

    def set_up(self):
        self.register_entity(NamedEntity('aave', AaveEntity()))
        self.opened = False

    def predict(self):
        if self.opened:
            return []
        self.opened = True
        return [ActionToTake('aave', Action('deposit', {'amount_in_notional': self.capital}))]


def observations(frame, cfg, settings):
    variance = cfg['ewma_selected']['end_variance']
    decay = cfg['ewma_selected']['lambda']
    mean = cfg['mean_hourly_log_return']
    sigma = cfg['sigma_stressed_at_test_start']
    lower, target = cfg['dynamic_lower_at_test_start'], cfg['dynamic_nominal_target_at_test_start']
    result = []
    for i, row in enumerate(frame.itertuples()):
        end = row.Index + HOUR
        opening = Bar('open', row.spot_open, row.perp_open, rate=row.funding_rate,
                      oracle=row.oracle_previous, filled=row.spot_open_filled,
                      variance=variance, sigma=sigma, lower=lower, target=target)
        result.append(Observation(row.Index.to_pydatetime(), {'basis': opening}))
        variance = decay * variance + (1 - decay) * (row.return_mark - mean) ** 2
        sigma = settings['stress'] * math.sqrt(settings['hours_per_year'] * variance)
        lower, target = bounds(sigma, cfg['mu_annual'], cfg['maintenance_margin'], cfg['max_leverage'])
        closing = Bar('close', row.spot_close, row.mark, high=row.perp_high, trade_close=row.perp_close,
                      filled=row.spot_close_filled, last=i == len(frame) - 1,
                      variance=variance, sigma=sigma, lower=lower, target=target)
        result.append(Observation(end.to_pydatetime(), {'basis': closing}))
    return result


def lending(frame, capital, hours_per_year):
    states = [Observation(frame.index[0].to_pydatetime(), {'aave': AaveGlobalState(collateral_price=1.0, debt_price=1.0)})]
    for t, apy in frame.apy.items():
        rate = math.expm1(math.log1p(apy) / hours_per_year)
        states.append(Observation((t + HOUR).to_pydatetime(), {'aave': AaveGlobalState(collateral_price=1.0, debt_price=1.0, lending_rate=rate)}))
    lender = Lender(capital)
    result = lender.run(states)
    equity = np.array([b['aave'] for b in result.balances])
    np.testing.assert_allclose(equity[1:] / equity[:-1], (1 + frame.apy.to_numpy()) ** (1 / hours_per_year), atol=1e-12, rtol=0)
    lender.get_entity('aave').execute(Action('withdraw', {'amount_in_notional': float(equity[-1])}))
    if abs(lender.total_balance) > TOL:
        raise AssertionError('Aave withdrawal mismatch')
    log = pd.DataFrame({'equity': equity[1:], 'interest': np.diff(equity), 'cash': 0.0}, index=frame.index)
    for key in ('qty', 'short_qty', 'margin', 'leverage', 'funding', 'cost', 'spot_turnover',
                'perp_turnover', 'partial', 'full', 'lower_violation', 'liquidation',
                'protective_exit', 'imputed_trade', 'isolated_floor'):
        log[key] = 0.0
    log['event_time_utc'] = frame.index + HOUR
    log['event'] = 'hold'
    log.iloc[0, log.columns.get_loc('event')] = 'deposit'
    log.iloc[-1, log.columns.get_loc('event')] = 'withdraw'
    log.iloc[-1, log.columns.get_loc('cash')] = equity[-1]
    return log


def history(result, frame):
    records = pd.DataFrame([asdict(s['basis']) for s in result.internal_states])
    records['event_time_utc'] = pd.to_datetime(result.timestamps, utc=True)
    records['phase'] = np.tile(['open', 'close'], len(frame))
    records['bar_start_utc'] = frame.index.repeat(2)
    records['regime'] = frame.regime.to_numpy().repeat(2)
    np.testing.assert_allclose(records.equity, [b['basis'] for b in result.balances], atol=1e-7, rtol=0)
    opened, closed = records.iloc[::2].copy(), records.iloc[1::2].copy()
    opened.index = closed.index = frame.index
    for key in ('funding', 'cost', 'spot_turnover', 'perp_turnover', 'partial', 'full', 'liquidation',
                'protective_exit', 'imputed_trade', 'isolated_floor'):
        closed[key] += opened[key]
    closed['open_event'], closed['close_event'] = opened.event, closed.event
    closed['event'] = np.where(opened.event == 'hold', closed.event,
                               np.where(closed.event == 'hold', opened.event, opened.event + '+' + closed.event))
    closed['open_exit_price'] = opened.exit_price
    closed['interest'] = 0.0
    if closed.qty.iloc[-1] > TOL or closed.short_qty.iloc[-1] > TOL:
        raise AssertionError('Unclosed terminal position')
    return closed.drop(columns=['phase', 'bar_start_utc']), records


def run(directory, calibration, out):
    config = json.loads(calibration.read_text(encoding='utf-8'))
    settings = config['settings']
    capital = settings['initial_capital_usdc']
    out.mkdir(parents=True, exist_ok=True)
    audit = {}
    aave = None
    for asset, cfg in config['assets'].items():
        frame = market(directory, config, asset)
        frame.to_csv(out / f'{asset}_market.csv.gz', index_label='bar_start_utc')
        audit[asset] = {**frame.attrs, 'hours': len(frame), 'spot_open_filled': int(frame.spot_open_filled.sum()),
                        'spot_close_filled': int(frame.spot_close_filled.sum()), 'mark_filled': int(frame.mark_filled.sum())}
        feed = observations(frame, cfg, settings)
        if aave is None:
            aave = lending(frame, capital, settings['hours_per_year'])
        b0 = aave.copy()
        b0['regime'] = frame.regime
        runs = {'B0': b0}
        events = []
        for model in MODELS:
            for bps in ([0] if model == 'B1' else settings['budget_bps']):
                budget = capital * bps / 10000
                name = model if bps == 0 else f'{model}-{bps}'
                result = Controller(cfg, settings, model, budget).run(feed)
                log, ledger = history(result, frame)
                ledger.insert(0, 'scenario', name)
                events.append(ledger.loc[ledger.event != 'hold'])
                runs[name] = log
                print(asset, name, 'done')
        combined = pd.concat(runs, names=['scenario', 'bar_start_utc'])
        combined.insert(0, 'asset', asset)
        combined.to_csv(out / f'{asset}_hourly.csv.gz')
        pd.concat(events, ignore_index=True).to_csv(out / f'{asset}_events.csv', index=False)
        if len(runs) != 14:
            raise AssertionError('Unexpected scenario count')
    (out / 'data_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('data', nargs='?', type=Path, default=ROOT / 'data')
    parser.add_argument('--calibration', type=Path, default=ROOT / 'calibration_results_eth_link.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'results')
    args = parser.parse_args()
    run(args.data, args.calibration, args.output)
