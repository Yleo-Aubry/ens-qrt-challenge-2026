"""Internal evaluation, without the public LB.

eval-lag0: on the window dates of the test (lag 0: the value published in RET_1 is the label; same hole structure as
the invisible targets), sign accuracy of each stage's combination per group, and of every member alone. Standard error
by a bootstrap over days (all allocations of a day resampled together; window dates are 21 trading days apart).
compare: agreement of a submission with optional reference submissions (total, and per group x visible / invisible), plus the lag-0 table
against the README references."""
import numpy as np
import pandas as pd

from .calendar import known_series, sel_days, testrows
from .config import OUT, ROOT
from .data import tensor, xte_index
from .ensemble import _aligned, combine

REF_LAG0 = {'weekly': {1: 0.750, 2: 0.749, 3: 0.763, 4: 0.809}, 'daily': {1: 0.77, 2: 0.79, 3: 0.80, 4: 0.87}}
PLACE = {1: 'Tokyo', 2: 'HK', 3: 'Korea', 4: 'Shanghai'}


def _acc(P, Y, mask, B=1000, seed=0):
    ok = ~np.isnan(P) & ~np.isnan(Y) & mask[None, :]; hit = (np.sign(P) == np.sign(Y)) & ok
    n_d = ok.sum(1); h_d = hit.sum(1); keep = n_d > 0; n_d, h_d = n_d[keep], h_d[keep]
    if n_d.sum() == 0: return np.nan, np.nan, 0
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(n_d), (B, len(n_d)))
    bs = h_d[idx].sum(1) / n_d[idx].sum(1)
    return h_d.sum() / n_d.sum(), bs.std(), int(n_d.sum())


def lag0_table(cfg, with_members=True):
    E = cfg['ensemble']; rows = []
    for kind, stage in (('weekly', 'weekly'), ('daily', 'daily'), ('signal', 'signal')):
        for gs_, c in E[stage]['groups'].items():
            g = int(gs_); Rn = known_series(g)[2]; sel = sel_days(g, 'lag0'); Y = Rn[sel]
            Pc, amask = combine(c, kind, g, sel, 'lag0')
            a, se, n = _acc(Pc, Y, amask) if Pc is not None else (np.nan, np.nan, 0)
            rows.append(dict(stage=kind, group=g, place=PLACE[g], item='ENSEMBLE', acc=a, se=se, n=n, ref=REF_LAG0.get(kind, {}).get(g, np.nan)))
            if with_members:
                refs = c.get('members') or {r: w for p in c['parts'].values() for r, w in p['members'].items()}
                for r in refs:
                    P = _aligned(r, sel, 'lag0', lambda s: None)
                    a, se, n = _acc(P, Y, amask) if P is not None else (np.nan, np.nan, 0)
                    rows.append(dict(stage=kind, group=g, place=PLACE[g], item=r, acc=a, se=se, n=n, ref=np.nan))
    return pd.DataFrame(rows)


def eval_lag0(cfg):
    T = lag0_table(cfg); pd.set_option('display.width', 200); pd.set_option('display.max_rows', 300)
    print(T.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    T.to_csv(OUT / 'lag0_eval.csv', index=False, lineterminator='\n'); return T


def md(df, index=True, fmt='{:.4f}'):
    """DataFrame -> markdown table (no extra dependency)."""
    d = df.reset_index() if index else df
    cell = lambda v: fmt.format(v) if isinstance(v, (float, np.floating)) and not np.isnan(v) else ('' if isinstance(v, float) else str(v))
    out = ['| ' + ' | '.join(map(str, d.columns)) + ' |', '|' + '---|' * len(d.columns)]
    return '\n'.join(out + ['| ' + ' | '.join(cell(v) for v in r) + ' |' for r in d.itertuples(index=False)])


def member_check(cfg):
    """regenerated member (members/) vs the shipped v47 member (members_legacy/) on the build days: sign agreement and
    correlation over the allocations they both predict."""
    from . import store
    from .config import MEMBERS
    from .legacy import MAP
    rows = []
    for name, (_, key) in MAP.items():
        for out in (key if isinstance(key, tuple) else ('P',)):
            ref = name if out == 'P' else f'{name}:{out}'
            store.set_root(MEMBERS); a = store.load(ref, 'build'); store.set_root(ROOT / 'members_legacy'); b = store.load(ref, 'build')
            if a is None or b is None: rows.append(dict(member=ref, sign_agree=np.nan, corr=np.nan, n=0)); continue
            A, sa = a; B, sb = b; assert np.array_equal(sa, sb)
            ok = ~np.isnan(A) & ~np.isnan(B)
            rows.append(dict(member=ref, sign_agree=np.mean(np.sign(A[ok]) == np.sign(B[ok])), corr=np.corrcoef(A[ok], B[ok])[0, 1], n=int(ok.sum())))
    store.set_root(MEMBERS); return pd.DataFrame(rows)


def _cats():
    R4 = testrows(); rid, d, a = xte_index(); key = R4['key']; G = tensor()[3]
    i = np.array([key[(int(dd) - 1, int(x) - 1)] for dd, x in zip(d, a)])
    cat = np.where(np.isin(R4['cat'][i], ['vis_h1', 'vis_h2+']), 'visible', 'invisible')
    return rid, G[a - 1], cat


def compare(cfg, tag):
    rid, grp, cat = _cats(); sub = pd.read_csv(OUT / f'submission_{tag}.csv')
    assert (sub.ROW_ID.values == rid).all(); p = sub.prediction.values
    refs = {'v31': ROOT / cfg['paths']['ref_v31'], 'v47': ROOT / cfg['paths']['ref_v47']}; lines = [f'# Comparison of submission_{tag}.csv', '']
    refs = {k: f for k, f in refs.items() if f.exists()}                  # references are optional (v47: written by test-a)
    tab = []
    for nm, f in refs.items():
        r = pd.read_csv(f); assert (r.ROW_ID.values == rid).all(), f'{nm}: ROW_ID order differs'; q = r.prediction.values
        tab.append(dict(ref=nm, place='TOTAL', cat='all', n=len(p), agree=np.mean(p == q)))
        for g in (1, 2, 3, 4):
            for c in ('visible', 'invisible'):
                k = (grp == g) & (cat == c); tab.append(dict(ref=nm, place=PLACE[g], cat=c, n=int(k.sum()), agree=np.mean(p[k] == q[k])))
    if tab:
        A = pd.DataFrame(tab); W = A.pivot_table(index=['place', 'cat'], columns='ref', values='agree', sort=False)
        W['n'] = A[A.ref == list(refs)[0]].set_index(['place', 'cat']).n
        lines += ['## Row-level agreement', '', md(W), '']
    T = lag0_table(cfg, with_members=False); T = T[T.item == 'ENSEMBLE']
    T = T.assign(diff=T.acc - T.ref)[['stage', 'place', 'acc', 'se', 'n', 'ref', 'diff']]
    lines += ['## Lag-0 accuracy (test window dates, label = value published in RET_1)', '',
              md(T, index=False), '', 'se = bootstrap standard error (days resampled, 1000 draws).', '']
    MC = member_check(cfg)
    lines += ['## Regenerated members vs shipped v47 members (test target days)', '', md(MC, index=False), '']
    txt = '\n'.join(lines); (OUT / f'compare_{tag}.md').write_text(txt, encoding='utf-8'); print(txt)
