"""Local (two-sided exponential kernel) ridge replication, leave-one-day-out.

For a target day q and allocation series r:  b_q = argmin sum_{d != q} e^{-|d-q|/tau} (r_d - x_d b)^2 + lam tr/K sum_i pen_i b_i^2
p(q) = x_q' b_q. The adaptive prior pen_i ∝ 1 / (bL_i^2 + eps mean(bL^2)), with bL the same ridge on a long kernel (tauL)
(the stocks the allocation holds over the long run get a light penalty). The target day never enters its own fit."""
import os
import numpy as np


def prep2(LIB, ds, min_alive=10, min_frac=0.8):
    """Library matrix on dates ds. NaN inside a column's life is missing data; NaN outside it (not listed yet / delisted)
    is a zero return. A day is valid when >= min_frac of the alive columns are observed. Columns standardized."""
    A = LIB.reindex(ds).values.astype(float); obs = ~np.isnan(A)
    alive = np.maximum.accumulate(obs, 0) & np.maximum.accumulate(obs[::-1], 0)[::-1]
    na = alive.sum(1); okX = (na >= min_alive) & (obs.sum(1) >= min_frac * np.maximum(na, 1))
    with np.errstate(all='ignore'):
        mu = np.nanmean(np.where(okX[:, None], A, np.nan), 0); sd = np.nanstd(np.where(okX[:, None], A, np.nan), 0)
    mu = np.nan_to_num(mu); sd = np.where(np.isnan(sd) | (sd < 1e-12), 1.0, sd)
    X = (A - mu) / sd; X[~obs] = 0.0; X[~okX] = 0.0
    return X, okX


def _two_sided_xx(Xa, tau, sel, chunk=8192):
    """XX[i] = sum_{d != sel_i} e^{-|d-sel_i|/tau} x_d x_d' (len(sel), K, K), Gram columns processed in chunks."""
    n, K = Xa.shape; d = np.arange(n, dtype=float); q = np.asarray(sel)
    ef = np.exp((d - d[-1]) / tau); eb = np.exp(-d / tau)
    out = np.zeros((len(q), K * K)); I1, I2 = np.divmod(np.arange(K * K), K); mf = q > 0; mb = q < n - 1
    for s in range(0, K * K, chunk):
        cc = slice(s, min(s + chunk, K * K)); xx = Xa[:, I1[cc]] * Xa[:, I2[cc]]
        Cf = np.cumsum(xx * ef[:, None], 0); out[mf, cc] += Cf[q[mf] - 1] / ef[q[mf]][:, None]; del Cf
        Cb = np.cumsum((xx * eb[:, None])[::-1], 0)[::-1]; out[mb, cc] += Cb[q[mb] + 1] / eb[q[mb]][:, None]; del Cb, xx
    return out.reshape(len(q), K, K)


class GroupKernel:
    """Gram sums over the group's usual known days computed once for all allocations of a group; each allocation only
    corrects the days where its own availability differs (target days, missing data)."""
    def __init__(self, X, okX, tau, sel, base_ok):
        self.X = X; self.okX = okX; n, K = X.shape; self.K = K; self.sel = np.asarray(sel)
        self.base = base_ok & okX
        self.XXb = _two_sided_xx(X * self.base[:, None], tau, self.sel)
        d = np.arange(n); self.W = np.exp(-np.abs(self.sel[:, None] - d[None, :]) / tau); self.W[np.arange(len(self.sel)), self.sel] = 0.0

    def grams(self, r):
        ok = ~np.isnan(r) & self.okX; r0 = np.where(ok, r, 0.0); K = self.K; ns = len(self.sel)
        add = np.where(ok & ~self.base)[0]; sub = np.where(self.base & ~ok)[0]
        XX = self.XXb.copy(); CHK = max(1, int(2.5e8 // (K * K * 8)))
        for idxs, sgn in ((add, 1.0), (sub, -1.0)):
            for c0 in range(0, len(idxs), CHK):
                ii = idxs[c0:c0 + CHK]; Xd = self.X[ii]; Wd = self.W[:, ii]
                XX += sgn * (Wd @ (Xd[:, :, None] * Xd[:, None, :]).reshape(len(ii), K * K)).reshape(ns, K, K)
        return XX, self.W @ (self.X * r0[:, None])


def solve_prior(XX, Xy, lam, pen=None):
    """beta = argmin sum w (r - x b)^2 + lam tr/K sum_i pen_i b_i^2, per selected day."""
    ns, K, _ = XX.shape; tr = np.trace(XX, axis1=1, axis2=2) / K
    P = np.ones((ns, K)) if pen is None else pen
    A = XX.copy(); A[:, np.arange(K), np.arange(K)] += (lam * tr)[:, None] * P + 1e-12
    return np.linalg.solve(A, Xy[:, :, None])[:, :, 0]


def pen_from(v, eps=2.0):
    p = 1.0 / (v + eps * v.mean(1, keepdims=True)); return p / p.mean(1, keepdims=True)


def replicate(X, okX, Rn, sel_all, base, lams, tau=60.0, tauL=500.0, chunk=50, cols=None, log=None, ckpt=None):
    """Leave-one-day-out predictions of the allocations Rn[:, cols] at group days sel_all, one array per ridge lam
    (the Grams and the adaptive prior are shared by the lams). Returns {lam: P (len(sel_all) x Rn.shape[1])}."""
    sel_all = np.asarray(sel_all); cols = range(Rn.shape[1]) if cols is None else cols
    P = {l: np.full((len(sel_all), Rn.shape[1]), np.nan) for l in lams}
    start = 0                                          # ckpt: resume after a crash (chunks are independent -> same result)
    if ckpt is not None and os.path.exists(ckpt):
        with np.load(ckpt) as z:
            if np.array_equal(z['sel_all'], sel_all) and int(z['chunk']) == chunk and all(f'P_{l!r}' in z.files for l in lams):
                start = int(z['next']); P = {l: z[f'P_{l!r}'].copy() for l in lams}
                if log: log(f'  resumed from checkpoint at day {start}/{len(sel_all)}')
    for c0 in range(start, len(sel_all), chunk):
        sel = sel_all[c0:c0 + chunk]; gs = GroupKernel(X, okX, tau, sel, base); gl = GroupKernel(X, okX, tauL, sel, base); xs = X[sel]
        for jj in cols:
            r = np.where(okX, Rn[:, jj], np.nan)
            if np.sum(~np.isnan(r)) < 200: continue
            pen = pen_from(solve_prior(*gl.grams(r), 1.0) ** 2, 2.0); XXs, Xys = gs.grams(r)
            for l in lams:
                p = np.einsum('ij,ij->i', xs, solve_prior(XXs, Xys, l, pen=pen)); p[~okX[sel]] = np.nan; P[l][c0:c0 + len(sel), jj] = p
        del gs, gl
        if log: log(f'  days {min(c0 + chunk, len(sel_all))}/{len(sel_all)}')
        if ckpt is not None:
            tmp = str(ckpt) + '.tmp.npz'
            np.savez(tmp, sel_all=sel_all, chunk=chunk, next=c0 + chunk, **{f'P_{l!r}': P[l] for l in lams}); os.replace(tmp, ckpt)
    return P
