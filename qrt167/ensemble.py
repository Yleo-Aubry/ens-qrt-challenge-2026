"""Submission builder (merges v47's build_ens.py and build_daily.py; same arithmetic, so the shipped member predictions
give v47 bit for bit).

Rows are processed in three stages, each re-predicting part of the rows and keeping the others:
  weekly   the weekly allocations of each group
  daily    the 24 daily allocations
  signal   the weekly 'signal' allocations (production members + signal-library model)
Within a stage, for group g with member predictions P_k (days x allocations, z-scored per allocation):
  need rows (invisible / no successor)   -> sign( sum_k w_k z(P_k) )
  visible rows with h <= hmax            -> sign( z(leak) + c * z(sum_k w_k z(P_k)) )

Fallback (missing members): a group/stage combines the members that exist. When none exists, its visible rows take
the sign of the leak and its need rows the sign of the allocation's mean train target (documented in README)."""
import json
import time

import numpy as np
import pandas as pd

from . import store
from .calendar import cal, known_series, need_targets, target_q, testrows
from .config import ART, OUT, ensure_dirs
from .data import daily_allocations, tensor, xte_index

VIS = ['vis_h1', 'vis_h2+']


def zc(P):
    return P / np.nanstd(P, 0, keepdims=True)


def _aligned(ref, sel, mode, log):
    r = store.load(ref, mode)
    if r is None:
        log(f'   MISSING member {ref} ({mode}) -> skipped'); return None
    P0, s0 = r; pos = {int(x): i for i, x in enumerate(s0)}; P = np.full((len(sel), P0.shape[1]), np.nan)
    for i, q in enumerate(sel):
        if int(q) in pos: P[i] = P0[pos[int(q)]]
    return P


def _fetch(P, rows, q, sel, m, aa):
    sp = {int(s): i for i, s in enumerate(sel)}; col = {int(a): jj for jj, a in enumerate(m)}; out = np.full(len(rows), np.nan)
    for n_, (i, qq) in enumerate(zip(rows, q)):
        if qq >= 0 and int(qq) in sp: out[n_] = P[sp[int(qq)], col[int(aa[i])]]
    return out


def _train_sign(m):
    Y = tensor()[2]; return np.nanmean(Y[:, m], 0) > 0


def combine(c, kind, g, sel, mode, log=lambda s: None):
    """(Pc, amask): combined prediction of group g's members on days sel (members' `mode` predictions), and the mask of
    the allocations the stage re-predicts. Pc is None when no member is available."""
    m = known_series(g)[1]; DA = daily_allocations()
    if kind == 'weekly':                         # strict combination: NaN if any member is NaN
        Pc = None
        for ref, w in c['members'].items():
            P = _aligned(ref, sel, mode, log)
            if P is None: continue
            Q = w * zc(P); Pc = Q if Pc is None else np.where(np.isnan(Pc) | np.isnan(Q), np.nan, Pc + Q)
            log(f'group {g}: member {ref} weight {w} (days {np.sum(~np.isnan(P).all(1))}/{len(sel)})')
        return Pc, ~np.isin(m, DA)
    parts = c.get('parts', {'all': {'w': 1.0, 'members': c.get('members', {})}})      # parts, each a NaN-tolerant sum
    S = np.zeros((len(sel), len(m))); NC = np.zeros((len(sel), len(m)))
    for pname, part in parts.items():
        Sp = np.zeros((len(sel), len(m))); Np = np.zeros((len(sel), len(m)))
        for ref, w in part['members'].items():
            P = _aligned(ref, sel, mode, log)
            if P is None: continue
            Q = w * zc(P); ok = ~np.isnan(Q); Sp += np.where(ok, Q, 0.0); Np += ok * (w > 0)
            log(f'group {g}: part {pname} member {ref} weight {w} (days {np.sum(~np.isnan(P).all(1))}/{len(sel)})')
        Sp = np.where(Np > 0, Sp, np.nan)
        if len(parts) > 1: Sp = zc(Sp)
        okp = ~np.isnan(Sp); S += np.where(okp, part['w'] * Sp, 0.0); NC += okp * (Np if len(parts) == 1 else 1)
    Pc = np.where(NC >= c.get('min_comp', 2), S, np.nan) if np.any(NC > 0) else None
    return Pc, (np.isin(m, DA) if c.get('allocs', 'daily') == 'daily' else np.isin(m, c['allocs']))


class State:
    """pred: 0/1 per test row (v4_testrows order); prob: 0.25 / 0.75 marks of the rows predicted by a model."""
    def __init__(self, n):
        self.pred = np.zeros(n, int); self.prob = np.full(n, 0.25)


def _stage(state, gcfgs, kind, mode, log, fixed_intervals=()):
    R4 = testrows(); cat, xt, hc, aa, tt = R4['cat'], R4['xt'], R4['hc'], R4['a'], R4['t']
    G = tensor()[3]; DA = daily_allocations(); base = state.prob; newp = base.copy(); vis_pred = np.full(len(cat), np.nan)
    for gs_, c in gcfgs.items():
        g = int(gs_); m = known_series(g)[1]; sel = np.load(ART / f'build_sel_g{g}.npy')
        Pc, amask = combine(c, kind, g, sel, mode, log)
        rows_n, q_n = need_targets(g); kn = np.isin(aa[rows_n], m[amask]); rows_n, q_n = rows_n[kn], q_n[kn]
        HMAX = c.get('hmax', 3); VISC = c.get('visc', 0.15 if kind == 'weekly' else 0.3)
        rows_v = np.where(np.isin(cat, VIS) & (G[aa] == g) & (hc <= HMAX) & np.isin(aa, m[amask]))[0]
        x = xt[rows_v].copy()
        if c.get('debias', 0):                   # remove the train-estimated version bias of the leak (version K = 21 - h)
            BT = json.load(open(ART / 'version_bias_daily.json')); K = np.clip(21 - hc[rows_v], 1, 20).astype(int)
            b = np.array([BT.get(str(int(aa[i])), [0.0] * 20)[k - 1] for i, k in zip(rows_v, K)]); x = x - c['debias'] * b
            log(f'group {g}: leak de-bias x{c["debias"]}')
        zx = x / np.nanstd(x)
        if Pc is None:                           # fallback: no member available for this group / stage
            sgn = dict(zip(m.tolist(), _train_sign(m))); newp[rows_n] = np.where([sgn[int(a)] for a in aa[rows_n]], 0.75, 0.25)
            okv = ~np.isnan(zx); vis_pred[rows_v[okv]] = zx[okv] > 0
            log(f'group {g}: FALLBACK (no member) -> need rows {len(rows_n)} train sign, visible rows {okv.sum()} sign of the leak'); continue
        p = _fetch(Pc, rows_n, q_n, sel, m, aa); ok = ~np.isnan(p)
        old = base[rows_n[ok]] > 0.5; newp[rows_n[ok]] = np.where(p[ok] > 0, 0.75, 0.25)
        log(f'group {g}: {kind} need rows {ok.sum()}/{len(rows_n)} predicted, changed {int(np.sum(old != (p[ok] > 0)))}')
        q_v = target_q(g, rows_v); zp = _fetch(zc(Pc), rows_v, q_v, sel, m, aa); okv = ~np.isnan(zp) & ~np.isnan(zx)
        vis_pred[rows_v[okv]] = (zx[okv] + VISC * zp[okv]) > 0
        log(f'group {g}: {kind} visible rows h<={HMAX} re-predicted {okv.sum()}/{len(rows_v)} (c={VISC})')
    path = cal()[3]; kpos = {int(d): k for k, d in enumerate(path)}
    for g_, k_ in fixed_intervals:              # windows re-classified by the QRT calendar fixes: daily visible rows -> sign(leak)
        rr = np.where((G[aa] == g_) & np.array([kpos[int(t_)] == k_ for t_ in tt]) & np.isin(aa, DA) & np.isin(cat, VIS))[0]
        vis_pred[rr] = xt[rr] > 0; log(f'fixed interval g{g_} k{k_}: {len(rr)} daily visible rows set to sign(leak)')
    basepred = state.pred
    pred = np.where(np.isin(cat, VIS), np.where(np.isnan(vis_pred), basepred == 1, vis_pred == 1), newp > 0.5).astype(int)
    untouched = np.isnan(vis_pred) & (newp == base); pred = np.where(untouched, basepred, pred)
    log(f'stage {kind}: rows changed {int(np.sum(pred != basepred))}')
    state.pred = pred; state.prob = newp


def build(cfg, tag, mode='build', verbose=True):
    """Runs the three stages on the members of cfg['ensemble'] and writes out/submission_<tag>.csv (LF line ends)."""
    ensure_dirs(); t0 = time.time(); log = (lambda s: print(s, flush=True)) if verbose else (lambda s: None)
    E = cfg['ensemble']; R4 = testrows(); st = State(len(R4['cat']))
    _stage(st, E['weekly']['groups'], 'weekly', mode, log, [tuple(x) for x in E['weekly'].get('fixed_intervals', [])])
    _stage(st, E['daily']['groups'], 'daily', mode, log)
    _stage(st, E['signal']['groups'], 'signal', mode, log)
    rid, d, a = xte_index(); key = R4['key']
    outp = np.array([st.pred[key[(int(dd) - 1, int(x) - 1)]] for dd, x in zip(d, a)])
    f = OUT / f'submission_{tag}.csv'
    pd.DataFrame({'ROW_ID': rid, 'prediction': outp}).to_csv(f, index=False, lineterminator='\n')
    log(f'{f.name}: {len(outp)} rows, share of 1 = {outp.mean():.4f} ({time.time() - t0:.0f}s)')
    return f
