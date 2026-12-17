"""Members for the 24 daily allocations and the weekly 'signal' allocations: portfolios built like QRT's signal
portfolios (L-day cumulative return / volatility on the place's point-in-time universe, neutralized against
[1, NPC static principal components of market-residual returns], sum |w| = 1).

daily_lib      P_lib: local kernel ridge (tau, adaptive prior, intercept) of each daily allocation on the library;
               P_tpl: the allocation's own template portfolio with a local scale (two-sided kernel 120 days, day left out)
daily_pool     per-stock multipliers m_i(t) shared by the 5 template allocations (kernel 60 days, ridge to m = 1); the odd
               allocation gets a local scale on its own template times the pooled m
weekly_signal  P_lib on a richer library (low vol, low beta, 52-week high, ...) for the 10 weekly signal allocations"""
import numpy as np
import pandas as pd

from . import markets
from .calendar import cal, group_dates, known_series
from .data import daily_allocations
from .kernel import GroupKernel, pen_from, prep2, replicate, solve_prior

TEMPL = {3: {155: 1, 117: 5, 84: 20, 114: 120, 69: 250}, 1: {47: 1, 5: 5, 194: 20, 79: 120, 116: 250},
         2: {184: 1, 167: 5, 85: 20, 221: 120, 171: 250}, 4: {110: 1, 18: 5, 112: 20, 256: 120, 259: 250}}
ODD = {3: (151, 1), 1: (71, 1), 2: (186, 1), 4: (30, 1)}       # allocation (0-indexed) -> lookback L of its template


def universe(g, jp_look=21, hk_univ='m250'):
    """(R, M): cc log returns on the place's trading days (from 2014-06) and point-in-time membership.
    Tokyo top 600 by trailing jp_look-day traded value; HK hk_univ = thrX (63-day mean traded value > X m HKD) or m250
    (monthly top 250); Korea KOSPI 200 PIT; Shanghai CSI 300 PIT (next month's composition)."""
    if g == 1:
        C, AC, V, O, meta = markets.jp_frames(); C = C.copy(); AC = AC.copy(); V = V.copy()
        for x in (C, AC, V): x.columns = [c.replace('.T', '') for c in x.columns]
        R = np.log(AC / AC.shift(1)).where(lambda x: x.abs() < 0.3)
        rk = (C * V).rolling(jp_look, min_periods=max(12, int(0.6 * jp_look))).mean().shift(1).rank(axis=1, ascending=False); M = (rk <= 600).fillna(False)
    elif g == 2:
        C, V = markets.hk_frames()[:2]
        C = C.dropna(how='all'); C = C[C.notna().sum(1) > 50]; C = C.loc[:, C.notna().sum() > 250]; V = V.reindex(index=C.index, columns=C.columns)
        R = markets.returns_from_close(C); R.index = pd.to_datetime(R.index); tv = (C * V).rolling(63, min_periods=40).mean()
        if hk_univ.startswith('thr'):
            M = (tv.shift(1) > float(hk_univ[3:]) * 1e6).reindex(index=R.index, columns=R.columns).fillna(False)
        else:
            M = pd.DataFrame(False, index=R.index, columns=R.columns)
            for y in range(2014, 2026):
                for mo in range(1, 13):
                    rv = pd.Timestamp(y, mo, 1) + pd.offsets.MonthEnd(0); w_ = tv.loc[:rv]
                    if len(w_) < 63: continue
                    top = w_.iloc[-1].dropna().sort_values(ascending=False).index[:250]
                    M.loc[(M.index > rv) & (M.index <= rv + pd.offsets.MonthEnd(1)), top] = True
    elif g == 3:
        P = markets.kr_panel(); R = P['r'].where(P['Close'].notna())
        K = markets.k200_members(); cols = [c for c in K.columns if c in R.columns]; R = R[cols]
        M = K[cols].reindex(R.index).ffill().fillna(False).astype(bool)
    else:
        cm = markets.cn_index_members(); cm3 = cm[cm['index'] == 'hs300']; ever3 = sorted(set(cm3[cm3.date >= '2016-01-01'].tk))
        C = markets.cn_close(ever3); C = C[C.notna().sum(1) > 50]; C = C.loc[:, C.notna().sum() > 250]
        R = markets.returns_from_close(C); R.index = pd.to_datetime(R.index)
        memb = cm3.assign(ym=(cm3.date + pd.offsets.MonthBegin(1)).dt.to_period('M')).groupby('ym').tk.apply(set)
        ym = R.index.to_period('M'); M = pd.DataFrame(False, index=R.index, columns=R.columns)
        for p in sorted(set(ym)):
            s_ = memb.get(p + 1)
            if s_ is None: s_ = memb.get(p)
            if s_ is None: continue
            M.loc[ym == p, [c for c in s_ if c in M.columns]] = True
    R = R.loc['2014-06-01':]; M = M.reindex(R.index).fillna(False).astype(bool)
    ever = list(M.columns[M.loc['2015-06':'2025'].any()]); return R[ever], M[ever]


def loadings(R, npc):
    """[1, static PCA loadings (npc) of standardized market-residual returns 2016-2025] (names x 1+npc)."""
    res_ = R.loc['2016':'2025']; res_ = res_.sub(res_.mean(1), axis=0); okc = res_.notna().sum() > 200
    Z = res_.loc[:, okc].fillna(0.0); Z = Z / (Z.std() + 1e-9)
    B = pd.DataFrame(np.linalg.svd(Z.values - Z.values.mean(0), full_matrices=False)[2].T, index=Z.columns).iloc[:, :npc].reindex(R.columns).fillna(0.0).values
    return np.column_stack([np.ones(R.shape[1]), B])


def neutral_weights(S, Mv, Rv, Bx):
    """per day: weights = residual of the signal on Bx over members with a signal and a return, sum |w| = 1."""
    S = np.where(Mv & ~np.isnan(Rv), S, np.nan); W = np.zeros_like(S)
    for t in range(len(S)):
        o = ~np.isnan(S[t])
        if o.sum() < 30: continue
        Bo = Bx[o]; x = S[t, o]; w = x - Bo @ np.linalg.lstsq(Bo, x, rcond=None)[0]; sw = np.abs(w).sum()
        if sw > 0: W[t, o] = w / sw
    return W


class _Lib:
    """neutralized signal portfolios of a universe; portfolio(sig) = next-day return series (value at t = earned on t)."""
    def __init__(self, R, M, npc, volw):
        self.R = R; self.Rv = R.values; self.Mv = M.values; self.Bx = loadings(R, npc)
        self.Rnext = np.vstack([self.Rv[1:], np.full((1, self.Rv.shape[1]), np.nan)])
        v = R.rolling(volw, min_periods=max(20, volw // 3)).std(); self.vol = v.where(v > 1e-6)

    def portfolio(self, sig):
        S = np.where(self.Mv & ~np.isnan(self.Rv), sig, np.nan); out = np.full(len(S), np.nan)
        for t in range(len(S)):
            o = ~np.isnan(S[t])
            if o.sum() < 30: continue
            Bo = self.Bx[o]; x = S[t, o]; w = x - Bo @ np.linalg.lstsq(Bo, x, rcond=None)[0]; sw = np.abs(w).sum()
            if sw <= 0: continue
            rn = self.Rnext[t, o]; ok = ~np.isnan(rn); out[t] = np.dot(w[ok], rn[ok]) / sw
        return pd.Series(np.r_[np.nan, out[:-1]], index=self.R.index)

    def base_library(self, lookbacks):
        R, v = self.R, self.vol; lib = {}
        for L in sorted(set([1, 2, 3, 5, 10, 20, 40, 60, 120, 250] + list(lookbacks))):
            cr = R.rolling(L, min_periods=max(1, int(0.8 * L))).sum(); lib[f'v_{L}'] = self.portfolio((cr / v).values); lib[f'r_{L}'] = self.portfolio(cr.values)
        for h in (1, 2, 3, 5, 10): lib[f'ew_{h}'] = self.portfolio((R.ewm(halflife=h, min_periods=h).mean() / v).values)
        lib['mom12_1'] = self.portfolio((R.shift(20).rolling(230, min_periods=100).sum() / v).values)
        return lib


def _frame(lib):
    L = pd.DataFrame(lib); L.index = [x.date() for x in L.index]; return L


def _lib_predict(g, LIB, sel, cols, tau, log):
    gdays, m, Rn, LAG = known_series(g); base = np.mean(~np.isnan(Rn), 1) >= 0.5
    X, okX = prep2(LIB, group_dates(g)); X = np.column_stack([X, np.where(okX, 3.0, 0.0)])
    return replicate(X, okX, Rn, sel, base, [1.0], tau=tau, tauL=500.0, chunk=len(sel), cols=cols, log=log)[1.0]


def daily_lib(job, sel, log):
    g = job['group']; gdays, m, Rn, LAG = known_series(g); dm = np.isin(m, daily_allocations())
    tmpl = dict(TEMPL[g]); a_odd, L_odd = ODD[g]; tmpl[a_odd] = L_odd
    R, M = universe(g, job.get('jp_look', 21), job.get('hk_univ', 'm250'))
    lb = _Lib(R, M, job['npc'], job.get('volw', 60)); log(f'universe {R.shape[1]} names, {M.loc["2016":"2025"].sum(1).mean():.0f} members/day')
    LIB = _frame(lb.base_library(tmpl.values())); log(f'library {LIB.shape}')
    P = _lib_predict(g, LIB, sel, np.where(dm)[0], float(job.get('tau', 250)), None)
    P2 = np.full((len(sel), len(m)), np.nan); dd = np.arange(len(gdays)); ds = group_dates(g)
    for a, L in tmpl.items():                          # own template, local scale (kernel 120 days, target day left out)
        jj = list(m).index(a); f_ = LIB[f'v_{L}'].reindex(ds).values; y = Rn[:, jj]; k = ~np.isnan(f_) & ~np.isnan(y)
        for i, q in enumerate(sel):
            if np.isnan(f_[q]): continue
            w = np.exp(-np.abs(dd - q) / 120.0) * k; w[q] = 0
            P2[i, jj] = np.sum(w * np.nan_to_num(f_) * np.nan_to_num(y)) / (np.sum(w * np.nan_to_num(f_) ** 2) + 1e-12) * f_[q]
    return {'P_lib': P, 'P_tpl': P2}


def weekly_signal(job, sel, log):
    g = job['group']; gdays, m, Rn, LAG = known_series(g); cols = np.where(np.isin(m, job['allocs']))[0]
    R, M = universe(g); lb = _Lib(R, M, job['npc'], 60); v = lb.vol; pf = lb.portfolio
    lib = lb.base_library([]); lib['lowvol'] = pf((-v).values)
    v250 = R.rolling(250, min_periods=120).std(); mk = R.mean(1)
    beta = R.rolling(250, min_periods=120).cov(mk).div(mk.rolling(250, min_periods=120).var(), axis=0)
    ivol = R.sub(mk, axis=0).rolling(60, min_periods=30).std()
    lib['lowvol250'] = pf((-v250).values); lib['lowbeta'] = pf((-beta).values); lib['lowivol'] = pf((-ivol).values)
    lib['max20'] = pf((-R.rolling(20, min_periods=15).max()).values); lib['skew60'] = pf((-R.rolling(60, min_periods=40).skew()).values)
    lib['hi52'] = pf((R.cumsum() - R.cumsum().rolling(250, min_periods=120).max()).values)
    lib['trend_sh'] = pf((R.rolling(250, min_periods=200).sum() / v250).values)
    if g == 3:
        P = markets.kr_panel(); MC = P['Marcap'].reindex(index=R.index, columns=R.columns); AM = P['Amount'].reindex(index=R.index, columns=R.columns)
        lib['small'] = pf((-np.log(MC)).values); lib['illiq'] = pf((-np.log(AM.rolling(60, min_periods=30).mean())).values)
    LIB = _frame(lib); log(f'library {LIB.shape}')
    return {'P': _lib_predict(g, LIB, sel, cols, float(job.get('tau', 250)), None)}


def daily_pool(job, sel, log, tau=60.0, lamm=0.3, tauk=120.0):
    g = job['group']; gdays, m, Rn, LAG = known_series(g); nd = len(gdays); gd = pd.to_datetime(group_dates(g))
    R, M = universe(g, job.get('jp_look', 21), job.get('hk_univ', 'm250'))
    share = M.loc['2016':'2025'].mean(); keep = list(share[share >= 0.10].sort_values(ascending=False).index[:1000])
    if job.get('keep') == 'all': keep = list(share[share > 0].sort_values(ascending=False).index)     # lead 20: no full-sample presence filter
    Bx = loadings(R, job['npc']); volw = job.get('volw', 60); v = R.rolling(volw, min_periods=max(20, volw // 3)).std(); v = v.where(v > 1e-6)
    Rv = R.values; Mv = M.values; kpos = [list(R.columns).index(c) for c in keep]; nc = len(keep); log(f'pooled names {nc} of {R.shape[1]}')
    tmpl = TEMPL[g]; odd, Lodd = ODD[g]; Rnext = np.vstack([Rv[1:], np.full((1, Rv.shape[1]), np.nan)])

    def design(L):                                     # row t+1: neutralized weights at t times returns on t+1
        S = (R.rolling(L, min_periods=max(1, int(0.8 * L))).sum() / v).values
        W = neutral_weights(S, Mv, Rv, Bx)[:, kpos]; X = W * np.nan_to_num(Rnext[:, kpos])
        return pd.DataFrame(np.vstack([np.full((1, nc), np.nan), X[:-1]]), index=R.index).reindex(gd).values
    Xs = {a: np.nan_to_num(design(L)) for a, L in tmpl.items()}; Xo = np.nan_to_num(design(Lodd))
    okX = np.abs(Xs[list(tmpl)[0]]).sum(1) > 0; log('designs built')
    jj = {a: list(m).index(a) for a in list(tmpl) + [odd]}; Ys = {a: Rn[:, jj[a]] for a in list(tmpl) + [odd]}; ka = {}
    for a in tmpl:
        y = Ys[a]; k = ~np.isnan(y) & okX; f = Xs[a][k].sum(1); ka[a] = np.dot(f, y[k]) / np.dot(f, f)

    def gram(q):
        Gq = np.zeros((nc, nc)); h = np.zeros(nc)
        for a in tmpl:
            y = Ys[a][q]
            if np.isnan(y) or not okX[q]: continue
            x = Xs[a][q]; Gq += np.outer(x, x); h += x * (y / ka[a])
        return Gq, h
    dec = np.exp(-1.0 / tau); sset = set(np.asarray(sel).tolist()); Fq = {}; Fh = {}; acc = np.zeros((nc, nc)); acch = np.zeros(nc)
    for q in range(nd):
        Gq, h = gram(q); acc = acc * dec + Gq; acch = acch * dec + h
        if q in sset: Fq[q] = (acc - Gq).copy(); Fh[q] = (acch - h).copy()          # strictly before q
    Mq = {}; acc = np.zeros((nc, nc)); acch = np.zeros(nc)
    for q in range(nd - 1, -1, -1):
        Gq, h = gram(q)
        if q in sset:
            A = Fq[q] + acc * dec; b = Fh[q] + acch * dec                         # both sides, day q excluded
            lam = lamm * np.trace(A) / nc; Mq[q] = np.linalg.solve(A + lam * np.eye(nc), b + lam * np.ones(nc))
        acc = acc * dec + Gq; acch = acch * dec + h
    log('multipliers solved'); P = np.full((len(sel), len(m)), np.nan)
    for i, q in enumerate(sel):
        if okX[q]:
            for a in tmpl: P[i, jj[a]] = ka[a] * Xs[a][q] @ Mq[q]
    mq_days = np.array(sorted(Mq)); Mall = np.array([Mq[q] for q in mq_days]); near = np.clip(np.searchsorted(mq_days, np.arange(nd)), 0, len(mq_days) - 1)
    fo = np.einsum('ij,ij->i', Xo, Mall[near]); yo = Ys[odd]; ko = ~np.isnan(yo) & okX; dd = np.arange(nd)
    for i, q in enumerate(sel):
        if okX[q]:
            w = np.exp(-np.abs(dd - q) / tauk) * ko; w[q] = 0
            P[i, jj[odd]] = (np.sum(w * fo * np.nan_to_num(yo)) / (np.sum(w * fo * fo) + 1e-12)) * fo[q]
    return {'P': P}
