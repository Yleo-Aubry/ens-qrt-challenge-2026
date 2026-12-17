"""Test-period calendar: real dates of the 120 test windows (reconstructed with the exchange calendars, shipped as
artefacts), the per-group series of 'known days' published inside the windows, and the target day of every test row.

Group g = 1 Tokyo, 2 Hong Kong, 3 Korea, 4 Shanghai. A group's known series Rn[q, j] is the value of allocation m[j] on
group trading day gdays[q] (union-calendar index), in units of the allocation's standard deviation; LAG[q, j] is the
position (0 = RET_1) of the earliest publication of that day (99 = never published)."""
import functools
import os
import pickle

import numpy as np
import pandas as pd

from .config import ART, WORK
from .data import tensor


def _pk(name):
    with open(ART / name, 'rb') as f:
        return pickle.load(f)


@functools.lru_cache(maxsize=1)
def cal():
    U, Uopen, _ = _pk('union_cal.pkl')                    # union trading days of the 4 places, open flags (n, 4)
    _, _, _, idx = _pk('test_calendar.pkl')                # idx[k] = union index of test window k's date
    path = _pk('testdates_scan.pkl')[0]                   # path[k] = challenge DATE (0-indexed) of window k
    return U, Uopen, idx, path


@functools.lru_cache(maxsize=1)
def testrows():
    """v4_testrows: per test row t (date), a (allocation), cat (vis_h1 / vis_h2+ / invisible / no_succ), hc (h), xt (leak,
    allocation-sd units), key[(date, allocation)] -> row."""
    return _pk('v4_testrows.pkl')


# QRT data quirks found by window alignment: days missing from QRT's data, and holidays QRT treats as trading days
QRT_CLOSED = {2: {pd.Timestamp('2023-09-01'), pd.Timestamp('2023-09-08')}, 1: {pd.Timestamp('2016-09-28')}}
QRT_EXTRA = {2: {pd.Timestamp('2016-03-28'), pd.Timestamp('2016-12-27'), pd.Timestamp('2017-01-02')},
             3: {pd.Timestamp('2015-12-25'), pd.Timestamp('2018-02-16')}}
SKIP_WINDOWS = {(2, 0)}                                    # HK first window: its extra day is not a union day


def is_open(j, g):
    U, Uopen, _, _ = cal(); ut = pd.Timestamp(U[j])
    return (bool(Uopen[j, g - 1]) and ut not in QRT_CLOSED.get(g, ())) or ut in QRT_EXTRA.get(g, ())


def wdays(k, g):
    """union indices of the 20 days of test window k for group g (RET_1 first)."""
    _, _, idx, _ = cal(); j = idx[k]; days = []
    while len(days) < 20 and j >= 0:
        if is_open(j, g): days.append(j)
        j -= 1
    return days


@functools.lru_cache(maxsize=4)
def known_series(g):
    """(gdays, m, Rn, LAG) for group g, cached in work/known_g{g}.npz."""
    f = WORK / f'known_g{g}.npz'
    if os.path.exists(f):
        z = np.load(f, allow_pickle=True); return list(z['gdays']), z['m'], z['Rn'], z['LAG']
    T, _, _, G, asd = tensor(); U, Uopen, idx, path = cal()
    lo_u, hi_u = idx[0] - 40, idx[-1] + 25
    gdays = [j for j in range(lo_u, hi_u) if Uopen[j, g - 1]]; gpos = {j: i for i, j in enumerate(gdays)}; nd = len(gdays)
    m = np.where(G == g)[0]; Rk = np.full((nd, len(m)), np.nan); LAG = np.full((nd, len(m)), 99)
    for jj, a in enumerate(m):
        for k in range(120):
            if (g, k) in SKIP_WINDOWS: continue
            v = T[path[k], a, 0:20]
            if np.isnan(v).all(): continue
            for l, j in enumerate(wdays(k, g)):
                q = gpos.get(j)
                if q is not None and not np.isnan(v[l]) and l < LAG[q, jj]: Rk[q, jj] = v[l]; LAG[q, jj] = l
    Rn = Rk / asd[m][None, :]
    np.savez(f, gdays=np.array(gdays), m=m, Rn=Rn, LAG=LAG)
    return gdays, m, Rn, LAG


def group_dates(g):
    U = cal()[0]; return [U[j] for j in known_series(g)[0]]


def target_q(g, rows):
    """group-day index of the target day (first group trading day after the window date) of test rows `rows`."""
    U, Uopen, idx, path = cal(); R4 = testrows(); tt = R4['t']
    gdays = known_series(g)[0]; gpos = {j: i for i, j in enumerate(gdays)}; kpos = {int(d): k for k, d in enumerate(path)}
    q = np.full(len(rows), -1)
    for n_, i in enumerate(rows):
        j = idx[kpos[int(tt[i])]] + 1
        while j < len(U) and not Uopen[j, g - 1]: j += 1
        q[n_] = gpos.get(j, -1)
    return q


def need_targets(g):
    """(rows, q): test rows of group g whose target is not published later (invisible / no successor), and target day."""
    R4 = testrows(); G = tensor()[3]
    rows = np.where(np.isin(R4['cat'], ['invisible', 'no_succ']) & (G[R4['a']] == g))[0]
    return rows, target_q(g, rows)


def sel_days(g, mode):
    """Days a member predicts. build: the test target days (shipped build_sel_g{g}.npy); lag0: the window dates
    themselves, whose published value (lag 0) is the internal evaluation label (same hole structure as the targets)."""
    if mode == 'build': return np.load(ART / f'build_sel_g{g}.npy')
    if mode == 'lag0':
        LAG = known_series(g)[3]; return np.where(np.min(LAG, 1) == 0)[0]
    if mode == 'lag1':                     # confirmation days: the day before each window date (label = RET_2)
        LAG = known_series(g)[3]; return np.where(np.min(LAG, 1) == 1)[0]
    raise ValueError(mode)
