import numpy as np
import pandas as pd
from engine import clean_prices, weekly_prices, run_date, reconstruct_bimonthly

# Lightweight synthetic smoke test.
idx = pd.date_range('2021-08-27', '2026-08-21', freq='W-FRI')
rng = np.random.default_rng(7)
cols = [f'Fondo {i}' for i in range(1, 7)] + ['MSCI World']
levels = {}
for j, c in enumerate(cols):
    r = rng.normal(0.001 + 0.00015*j, 0.025, len(idx))
    levels[c] = 100 * np.cumprod(1+r)
df = pd.DataFrame(levels, index=idx)
params = dict(coverage=.90, momentum_mix=.70, w12=.10, w6=.45, w3=.35, wrs=.10,
              ret_shrink=.20, min_const=3, max_const=5, max_w=.40,
              corr_threshold=.90, corr_max_relax=.97, candidate_cap=8, conviction_alpha=3.0)
r = run_date(weekly_prices(df), 'MSCI World', idx[-1], params)
assert 3 <= r['selected_k'] <= 5
assert abs(r['weights'].sum()-1) < 1e-8
assert r['weights'].max() <= .400001
bt = reconstruct_bimonthly(df, 'MSCI World', '2024-09-01', idx[-1], params)
assert len(bt['rebalances']) >= 10
assert not bt['portfolio_index'].empty
print('TEST OK')
