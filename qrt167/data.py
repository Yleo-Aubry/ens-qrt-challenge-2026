"""Challenge data: raw CSVs -> work/tensor.npz (date x allocation x lag arrays), and the derived quantities every
other module uses (allocation groups, allocation scale, daily allocations)."""
import functools
import time

import numpy as np
import pandas as pd

from .config import WORK, challenge_file, ensure_dirs

ND, NA = 2642, 278                       # DATE_1..2642 (train + test), ALLOCATION_1..278
RET = [f'RET_{k}' for k in range(1, 21)]
SVC = [f'SIGNED_VOLUME_{k}' for k in range(1, 21)]


def _read(path, chunks=200_000):
    usecols = ['ROW_ID', 'TS', 'ALLOCATION', 'MEDIAN_DAILY_TURNOVER', 'GROUP'] + RET + SVC
    for df in pd.read_csv(path, dtype={'TS': str, 'ALLOCATION': str}, usecols=usecols, chunksize=chunks):
        df['d'] = df.TS.str[5:].astype(int)
        df['a'] = df.ALLOCATION.str[11:].astype(int)
        yield df


def prepare(cfg):
    """X_train / y_train / X_test CSVs -> work/tensor.npz (T, SV, Y, TO, G with a leading dummy index, as in v47)
    and work/xte_index.npz (ROW_ID, d, a of the test rows, in file order). Reads the CSVs in chunks (low memory)."""
    ensure_dirs(); t0 = time.time()
    T = np.full((ND + 1, NA + 1, 20), np.nan); SV = np.full((ND + 1, NA + 1, 20), np.nan)
    Y = np.full((ND + 1, NA + 1), np.nan); TO = np.full((ND + 1, NA + 1), np.nan); G = np.zeros(NA + 1, dtype=int)
    ytr = pd.read_csv(challenge_file(cfg, 'y_train.csv'))
    off = 0
    for df in _read(challenge_file(cfg, 'X_train.csv')):
        assert (df.ROW_ID.values == ytr.ROW_ID.values[off:off + len(df)]).all(), 'X_train / y_train ROW_ID mismatch'
        d, a = df.d.values, df.a.values
        T[d, a, :] = df[RET].values; SV[d, a, :] = df[SVC].values; TO[d, a] = df.MEDIAN_DAILY_TURNOVER.values
        G[a] = df.GROUP.values; Y[d, a] = ytr.target.values[off:off + len(df)]; off += len(df)
    assert off == len(ytr)
    rid, dd, aa = [], [], []
    for df in _read(challenge_file(cfg, 'X_test.csv')):
        d, a = df.d.values, df.a.values
        T[d, a, :] = df[RET].values; SV[d, a, :] = df[SVC].values; TO[d, a] = df.MEDIAN_DAILY_TURNOVER.values
        G[a] = df.GROUP.values; rid.append(df.ROW_ID.values); dd.append(d); aa.append(a)
    np.savez_compressed(WORK / 'tensor.npz', T=T, SV=SV, Y=Y, TO=TO, G=G)
    np.savez(WORK / 'xte_index.npz', row_id=np.concatenate(rid), d=np.concatenate(dd), a=np.concatenate(aa))
    print(f'prepare: train rows {off}, test rows {sum(len(x) for x in rid)} -> work/tensor.npz ({time.time() - t0:.0f}s)', flush=True)


@functools.lru_cache(maxsize=1)
def tensor():
    """(T, SV, Y, G, asd) without the dummy index: T[date, allocation, lag], allocations 0-indexed."""
    z = np.load(WORK / 'tensor.npz')
    T = z['T'][1:, 1:, :]; SV = z['SV'][1:, 1:, :]; Y = z['Y'][1:, 1:]; G = z['G'][1:]
    asd = np.nanstd(T, axis=(0, 2))
    return T, SV, Y, G, asd


def groups():
    return tensor()[3]


@functools.lru_cache(maxsize=1)
def daily_allocations():
    """The 24 'daily' allocations: SV_1 published on > 90 % of their train days (0-indexed)."""
    z = np.load(WORK / 'tensor.npz'); SVT = z['SV'][1:, 1:, :]; T = z['T'][1:, 1:, :]
    ex = ~np.isnan(T[:2523]).all(2); sv1 = ~np.isnan(SVT[:2523, :, 0]); frac = (sv1 & ex).sum(0) / np.maximum(ex.sum(0), 1)
    return np.where(frac > 0.9)[0]


def xte_index():
    z = np.load(WORK / 'xte_index.npz'); return z['row_id'], z['d'], z['a']
