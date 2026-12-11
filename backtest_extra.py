
import json
from pathlib import Path

import pandas as pd

from backtest import market, observations, Controller, history

ROOT = Path(__file__).resolve().parent

config = json.loads(
    (ROOT / 'calibration_results_eth_link.json').read_text()
)

settings = config['settings']
cfg = config['assets']['LINK']

frame = market(ROOT / 'Data_for_backtest', config, 'LINK')
feed = observations(frame, cfg, settings)

timestamp = pd.Timestamp('2026-01-05 20:00:00', tz='UTC')

i = frame.index.get_loc(timestamp)
bar = feed[2 * i + 1].states['basis']

bar.high = max(bar.perp, 14.086)

name = 'M2-10-sensitivity'

result = Controller(cfg, settings, 'M2', 10).run(feed)

log, ledger = history(result, frame)

out = ROOT / 'results_sensitivity'
out.mkdir(parents=True, exist_ok=True)

combined = pd.concat(
    {name: log},
    names=['scenario', 'bar_start_utc']
)

combined.insert(0, 'asset', 'LINK')
ledger.insert(0, 'scenario', name)

combined.to_csv(out / 'LINK_hourly.csv.gz')

ledger.loc[ledger.event != 'hold'].to_csv(
    out / 'LINK_events.csv',
    index=False
)

print('Initial capital:', settings['initial_capital_usdc'])
print('Final capital:', log.equity.iloc[-1])
print('Net PnL:', log.equity.iloc[-1] - settings['initial_capital_usdc'])
print('Liquidations:', int(log.liquidation.sum()))
print('Funding:', log.funding.sum())
print('Execution costs:', log.cost.sum())
print('Rebalances:', int(log.full.sum() + log.partial.sum()))
