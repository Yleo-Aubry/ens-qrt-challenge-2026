"""Korea: every KRX stock (KOSPI + KOSDAQ, delisted included), 2005-2025, from the FinanceData/marcap GitHub repository
(one parquet file per year). Resumable (a year already in cache/marcap/ is skipped). make_panel() -> data/ext/kr_panel.npz
(dates, codes, kosdaq flag, r, Open, High, Low, Close, Volume, Amount, Marcap) exactly as v47's kr_panel.py."""
import time
import urllib.request

import numpy as np
import pandas as pd

from ..config import CACHE, EXT

URL = 'https://raw.githubusercontent.com/FinanceData/marcap/master/data/marcap-{y}.parquet'
YEARS = range(2005, 2026)


def download(force=False):
    d = CACHE / 'marcap'; d.mkdir(parents=True, exist_ok=True); t0 = time.time()
    for y in YEARS:
        f = d / f'marcap-{y}.parquet'
        if f.exists() and not force: continue
        for k in range(3):
            try:
                req = urllib.request.Request(URL.format(y=y), headers={'User-Agent': 'Mozilla/5.0'})
                with urllib.request.urlopen(req, timeout=300) as r: raw = r.read()
                tmp = f.with_suffix('.part'); tmp.write_bytes(raw); tmp.replace(f)
                print(f'marcap {y}: {len(raw) / 1e6:.1f} MB ({time.time() - t0:.0f}s)', flush=True); break
            except Exception as e:
                print(f'  marcap {y}: {e}, retry', flush=True); time.sleep(10 * (k + 1))
        else:
            print(f'marcap {y}: FAILED (re-run to retry)', flush=True)


def make_panel():
    cols = ['Date', 'Code', 'Open', 'High', 'Low', 'Close', 'ChangesRatio', 'Volume', 'Amount', 'Marcap', 'Market']
    parts = []
    for f in sorted((CACHE / 'marcap').glob('marcap-*.parquet')):
        x = pd.read_parquet(f, columns=cols); x = x[x.Market.isin(['KOSPI', 'KOSDAQ'])]
        for c in cols[2:-1]: x[c] = x[c].astype('float32')
        parts.append(x)
    d = pd.concat(parts, ignore_index=True); del parts; d['Date'] = pd.to_datetime(d.Date)
    d['r'] = (d.ChangesRatio.astype('float64') / 100.0).where(lambda x: x.abs() < 0.35)
    mk = d.drop_duplicates('Code', keep='last').set_index('Code').Market
    d = d.groupby(['Date', 'Code'])[['r', 'Open', 'High', 'Low', 'Close', 'Volume', 'Amount', 'Marcap']].mean()   # = pivot_table
    out = {c: d[c].unstack('Code') for c in d.columns}; del d
    idx = out['r'].index; codes = out['r'].columns
    for c in out: out[c] = out[c].reindex(index=idx, columns=codes)
    np.savez_compressed(EXT / 'kr_panel.npz', dates=np.array([x.date() for x in idx]), codes=np.array(codes),
                        kosdaq=np.array([mk.get(c, 'KOSPI') == 'KOSDAQ' for c in codes]), **{c: out[c].values.astype(np.float32) for c in out})
    print('kr_panel', out['r'].shape, idx.min().date(), '->', idx.max().date(), flush=True)
