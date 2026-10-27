"""Yahoo Finance daily bars (yfinance): Open, High, Low, Close, Adj Close, Volume, 2005-01-01 -> 2025-09-30.
Resumable: tickers are fetched in batches, each batch saved to cache/yahoo/<mk>/b<NNN>.parquet (long format) and
skipped on the next run; a final pass retries the tickers that came back empty, one small batch at a time.
Yahoo revises adjusted prices and drops delisted names: a new download is close to, not identical with, the original."""
import time

import numpy as np
import pandas as pd

from ..config import CACHE

START, END = '2005-01-01', '2025-10-01'
FIELDS = ['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume']


def _fetch(tickers, tries=5):
    import yfinance as yf
    for k in range(tries):
        try:
            d = yf.download(tickers, start=START, end=END, auto_adjust=False, actions=False, group_by='column',
                            threads=True, progress=False, timeout=60)
            if d is None or len(d) == 0: raise RuntimeError('empty frame')
            d = d.stack(level=1, future_stack=True) if isinstance(d.columns, pd.MultiIndex) else d.assign(Ticker=tickers[0]).set_index('Ticker', append=True)
            d.index.names = ['Date', 'Ticker']; d = d[[c for c in FIELDS if c in d.columns]].dropna(how='all')
            return d.astype('float32')
        except Exception as e:                                    # rate limit / network: back off and retry
            wait = 30 * (k + 1); print(f'  yahoo error ({type(e).__name__}: {str(e)[:80]}), retry in {wait}s', flush=True); time.sleep(wait)
    return None


def download(mk, tickers, batch=80, force=False):
    d = CACHE / 'yahoo' / mk; d.mkdir(parents=True, exist_ok=True); tickers = sorted(set(tickers)); t0 = time.time()
    nb = (len(tickers) + batch - 1) // batch
    for b in range(nb):
        f = d / f'b{b:03d}.parquet'
        if f.exists() and not force: continue
        x = _fetch(tickers[b * batch:(b + 1) * batch])
        if x is None: print(f'{mk} batch {b + 1}/{nb}: FAILED (will be retried on the next run)', flush=True); continue
        x.to_parquet(f); print(f'{mk} batch {b + 1}/{nb}: {x.index.get_level_values(1).nunique()} tickers ({time.time() - t0:.0f}s)', flush=True)
        time.sleep(2)
    got = set()
    for f in sorted(d.glob('*.parquet')): got |= set(pd.read_parquet(f, columns=['Close']).index.get_level_values(1))
    miss = [t for t in tickers if t not in got]; rf = d / 'retry.parquet'
    if miss and not rf.exists():
        print(f'{mk}: {len(miss)} tickers empty, retry pass', flush=True); parts = []
        for i in range(0, len(miss), 20):
            x = _fetch(miss[i:i + 20], tries=2)
            if x is not None: parts.append(x)
            time.sleep(2)
        (pd.concat(parts) if parts else pd.DataFrame(columns=FIELDS, dtype='float32')).to_parquet(rf)
    print(f'{mk}: done ({time.time() - t0:.0f}s)', flush=True)


def load_wide(mk):
    """{field: DataFrame dates x tickers} from the cache (duplicates: first occurrence kept)."""
    parts = [pd.read_parquet(f) for f in sorted((CACHE / 'yahoo' / mk).glob('*.parquet'))]
    x = pd.concat([p for p in parts if len(p)]); x = x[~x.index.duplicated()]
    return {fld: x[fld].unstack('Ticker').sort_index().astype('float32') for fld in FIELDS if fld in x.columns}
