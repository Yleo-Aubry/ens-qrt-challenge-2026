"""Market data loaders (data/ext/) and the factor libraries, per place. Index conventions: price frames have a
DatetimeIndex; return / library frames are indexed by datetime.date (like the union calendar U)."""
import functools
import gc
import os

import numpy as np
import pandas as pd

from .config import EXT, WORK


def returns_from_close(C, clip=0.35):
    """log close-to-close returns, |r| < clip (else NaN), index as datetime.date."""
    C = C.where(C > 0); R = np.log(C).diff().where(lambda x: x.abs() < clip)
    R.index = [d.date() if hasattr(d, 'date') else d for d in R.index]; return R


def _read(name):
    x = pd.read_parquet(EXT / name).astype('float64'); x.index = pd.to_datetime(x.index); return x


# ------------------------------------------------------------------ Tokyo ------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def jp_frames(start='2014-06-01'):
    """(C raw close, AC adjusted close, V volume, O open, meta) on Tokyo trading days, every Prime / Standard / Growth
    stock of the current JPX list (ETF / REIT / PRO Market excluded at download)."""
    C, AC, V, O = (_read(f'jp_{k}.parquet').loc[start:] for k in ('close', 'adjclose', 'volume', 'open'))
    meta = pd.read_csv(EXT / 'jp_meta.csv', dtype=str).set_index('ticker')
    return C.where(C > 0), AC, V, O, meta


def jp_topix():
    meta = jp_frames()[4]; return set(meta.index[meta.topix == 'True'])


# ------------------------------------------------------------------ Hong Kong --------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def hk_frames():
    """(C adjusted close, V volume, O open, Craw raw close) for the HK Main Board, HK trading days."""
    return tuple(_read(f'hk_{k}.parquet') for k in ('adjclose', 'volume', 'open', 'close'))


# ------------------------------------------------------------------ Korea -----------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def kr_panel():
    z = np.load(EXT / 'kr_panel.npz', allow_pickle=True); d = pd.to_datetime(z['dates']); codes = [str(c) for c in z['codes']]
    out = {k: pd.DataFrame(z[k].astype(float), index=d, columns=codes) for k in ('r', 'Open', 'Close', 'Amount', 'Marcap')}
    out['kosdaq'] = np.asarray(z['kosdaq']).astype(bool); return out


def k200_members():
    M = pd.read_parquet(EXT / 'k200' / 'members_daily.parquet'); M.index = pd.to_datetime(M.index); return M


# ------------------------------------------------------------------ Shanghai --------------------------------------------------------------
def cn_index_members():
    cm = pd.read_csv(EXT / 'cn_index_members.csv', dtype=str)
    cm['tk'] = cm.code.str.replace('sh.', '').str.replace('sz.', '') + np.where(cm.code.str.startswith('sh.'), '.SS', '.SZ')
    cm['date'] = pd.to_datetime(cm.date); return cm


def cn_close(tickers):
    C = _read('cn_close.parquet'); C = C[[c for c in tickers if c in C.columns]]
    return C.dropna(how='all')


# ------------------------------------------------------------------ libraries -------------------------------------------------------------
def pc_factors(C, V, prefix, npc=10, universe=400, win=500, step='Q', min_cov=0.9):
    """Market factors + PC factors refitted every quarter on the previous `win` days and rotated (Procrustes) onto the
    previous fit, so that a factor keeps its meaning across refits."""
    C = C.where(C > 0); R = np.log(C).diff().where(lambda x: x.abs() < 0.35)
    DV = (C * V).rolling(20, min_periods=10).mean()
    univ = R.notna() & (DV.shift(1).rank(axis=1, ascending=False) <= universe)
    Z = R.where(univ); w = DV.shift(1).where(univ); w = w.div(w.sum(axis=1), axis=0)
    F = pd.DataFrame({f'{prefix}_f_mkt_dw': (R * w).sum(axis=1, min_count=1), f'{prefix}_f_mkt_ew': Z.mean(axis=1)})
    idx = Z.index; per = pd.PeriodIndex(pd.to_datetime(idx), freq=step)
    starts = np.r_[0, np.where(per[1:] != per[:-1])[0] + 1]; ends = np.r_[starts[1:], len(idx)]; prev = None; out = []
    for s, e in zip(starts, ends):
        if s < win // 2: continue
        tr = Z.iloc[max(0, s - win):s]; cols = tr.columns[tr.notna().mean() > min_cov]
        if len(cols) < 30: continue
        A = tr[cols].fillna(0).values; mu, sd = A.mean(0), A.std(0) + 1e-9
        _, _, Vt = np.linalg.svd((A - mu) / sd, full_matrices=False); k = min(npc, Vt.shape[0])
        Lv = np.zeros((npc, len(cols))); Lv[:k] = Vt[:k]; L = pd.DataFrame(Lv, columns=cols)
        if prev is not None:
            common = L.columns.intersection(prev.columns)
            if len(common) >= 30:
                u_, _, wt = np.linalg.svd(prev[common].values @ L[common].values.T); L = pd.DataFrame((u_ @ wt) @ L.values, columns=cols)
        prev = L; B = (Z.iloc[s:e][cols].fillna(0).values - mu) / sd
        out.append(pd.DataFrame(B @ L.values.T, index=Z.index[s:e], columns=[f'{prefix}_f_pc{i}' for i in range(npc)]))
    if out: F = F.join(pd.concat(out).sort_index(), how='left')
    return F


def alpha_library(C, V, prefix, universes=((100, 'top'), (500, 'broad')), min_names=30):
    """Rank-weighted long-short returns of 19 classic signals (reversal, momentum, volatility, liquidity, ...) on the top
    100 / 500 names by traded value, plus market legs; value at day t = return earned on t."""
    C = C.where(C > 0); R = np.log(C).diff().where(lambda x: x.abs() < 0.35).astype(np.float32)
    DV = (C * V).rolling(20, min_periods=10).mean(); lC = np.log(C); mkt = R.mean(axis=1)
    rank_dv = DV.rank(axis=1, ascending=False); Rn = R.shift(-1).values
    uni = {name: (rank_dv <= n).values for n, name in universes}; out = {}

    def strat(name, S):
        Sv = np.asarray(S, dtype=np.float32)
        for un, Uv in uni.items():
            ok = Uv & ~np.isnan(Sv) & ~np.isnan(Rn); cnt = ok.sum(1, keepdims=True)
            rk = pd.DataFrame(np.where(ok, Sv, np.nan)).rank(axis=1, pct=True).values.astype(np.float32)
            w = np.where(ok, rk - 0.5, 0.0).astype(np.float32)
            w = w - np.where(ok, 1.0, 0.0) * (w.sum(1, keepdims=True) / np.maximum(cnt, 1))
            w = w / np.maximum(np.abs(w).sum(1, keepdims=True), 1e-12)
            r = (w * np.nan_to_num(Rn)).sum(1); r[cnt[:, 0] < min_names] = np.nan; out[f'{prefix}_{un}_{name}'] = r
    vs = V / V.rolling(20, min_periods=10).mean()
    defs = [('ret1', lambda: R), ('ret2', lambda: R.rolling(2).sum()), ('ret5', lambda: R.rolling(5).sum()), ('ret10', lambda: R.rolling(10).sum()),
            ('ret20', lambda: R.rolling(20).sum()), ('mom60s5', lambda: R.shift(5).rolling(55).sum()),
            ('mom250s20', lambda: R.shift(20).rolling(230, min_periods=150).sum()),
            ('vol20', lambda: R.rolling(20).std()), ('vol60', lambda: R.rolling(60, min_periods=40).std()), ('volsurp', lambda: np.log(vs.where(vs > 0))),
            ('dv', lambda: np.log(DV.where(DV > 0))), ('dvrel', lambda: np.log((DV / DV.rolling(250, min_periods=60).mean()).where(lambda x: x > 0))),
            ('price', lambda: lC), ('dist52', lambda: C / C.rolling(250, min_periods=120).max()), ('max20', lambda: R.rolling(20).max()),
            ('min20', lambda: R.rolling(20).min()),
            ('amihud', lambda: np.log((R.abs() / DV.where(DV > 0)).rolling(20, min_periods=10).mean().where(lambda x: x > 0))),
            ('rev_vol', lambda: R * np.log(vs.where(vs > 0))),
            ('beta60', lambda: (R.mul(mkt, axis=0).rolling(60, min_periods=40).mean() - R.rolling(60, min_periods=40).mean().mul(mkt.rolling(60, min_periods=40).mean(), axis=0)).div(mkt.rolling(60, min_periods=40).var(), axis=0))]
    for name, f in defs:
        S = f(); strat(name, S.values if hasattr(S, 'values') else S); del S; gc.collect()
    for n, un in universes:
        ok = uni[un] & ~np.isnan(Rn); w = np.where(ok, np.nan_to_num(DV.values), 0.0)
        out[f'{prefix}_{un}_mkt_dw'] = (w * np.nan_to_num(Rn)).sum(1) / np.maximum(w.sum(1), 1e-12)
        out[f'{prefix}_{un}_mkt_ew'] = np.where(ok, np.nan_to_num(Rn), 0).sum(1) / np.maximum(ok.sum(1), 1)
    return pd.DataFrame(out, index=R.index).shift(1).iloc[1:]


def wide_library(mk):
    """Tokyo (TOPIX Core30..Small1) / HK (Main Board) factor library, adjusted closes 2005 -> : alphas + 20 aligned PCs on
    the top 500. Cached in work/widelib_<mk>.parquet."""
    f = WORK / f'widelib_{mk}.parquet'
    if os.path.exists(f): return pd.read_parquet(f)
    if mk == 'jp':
        meta = pd.read_csv(EXT / 'jp_meta.csv', dtype=str); names = list(meta.ticker[meta['size'].isin(['Core30', 'Large70', 'Mid400', 'Small1'])])
        C = _read('jp_adjclose.parquet'); V = _read('jp_volume.parquet'); names = [c for c in names if c in C.columns]; C, V = C[names], V[names]
    else:
        C, V = hk_frames()[:2]
    C = C.dropna(how='all'); V = V.reindex(C.index); C = C.loc[:, C.notna().sum() > 250]; V = V[C.columns]
    L = alpha_library(C, V, mk).join(pc_factors(C, V, mk, npc=20, universe=500), how='left')
    L.index = [x.date() for x in L.index]; L.to_parquet(f); return L


def factor_table():
    """Daily log returns of the index set (Kaggle 'Stock Exchange Data' + asia_indices.csv overrides) and KRX factors."""
    E = pd.read_csv(EXT / 'indexProcessed.csv', parse_dates=['Date']); cols = {}
    for ix in ['N225', 'HSI', '000001.SS', '399001.SZ', 'TWII']:
        s = E[E.Index == ix].set_index('Date')['Adj Close'].sort_index(); s = s[~s.index.duplicated()]; cols[ix] = np.log(s).diff()
    F = pd.DataFrame(cols)
    X = pd.read_csv(EXT / 'asia_indices.csv', parse_dates=['Date']).set_index('Date').sort_index()
    X = X.rename(columns={'^N225': 'N225', '^HSI': 'HSI', '^TWII': 'TWII'})
    for c in ['N225', 'HSI', '000001.SS', '399001.SZ', 'TWII']:
        if c in X:
            r = np.log(X[c].dropna()).diff(); F = F.reindex(F.index.union(r.index)); F.loc[r.index, c] = r.values
    KR = pd.read_parquet(EXT / 'kr_factors.parquet'); F = F.join(np.log1p(KR[['kospi_cw', 'kosdaq_cw', 'size']]), how='outer')
    F.index = [d.date() for d in F.index]; F = F[~F.index.duplicated()]
    return F.sort_index()


def cn_library():
    """Shanghai factor library of v47 (FL4): the cn_ alphas of asia_alphas.csv + Shanghai / Shenzhen / HSI index returns."""
    A = pd.read_csv(EXT / 'asia_alphas.csv', parse_dates=['Date']).set_index('Date'); A.index = [d.date() for d in A.index]
    return A[[c for c in A.columns if c.startswith('cn_')]].join(factor_table()[['000001.SS', '399001.SZ', 'HSI']], how='left')


def kr_library():
    return pd.read_parquet(EXT / 'kr_lib_kospi.parquet')
