"""Stock universes of the weekly replication members: each returns the stock-return block L (dates x stocks,
datetime.date index, columns s0..sN) of a place, zeroed on the days a stock is outside the point-in-time universe, plus
optional market-level legs. All rankings use information available the previous day (shift(1))."""
import numpy as np
import pandas as pd

from . import markets


def _name(L):
    L = L.copy(); L.columns = [f's{i}' for i in range(L.shape[1])]; return L


def _mask_from(Mframe, R):
    Mframe = Mframe.copy(); Mframe.index = [x.date() for x in Mframe.index]
    return Mframe.reindex(R.index).fillna(False).astype(bool)


# ------------------------------------------------------------------ Tokyo ------------------------------------------------------------------
def tokyo(u, legs=()):
    """static_tv n: top n by mean traded value 2016-2025 (all listed stocks); pit_tv n/look/pool: static top `pool`
    masked each day by the point-in-time top n of the trailing `look`-day mean traded value.
    legs: smallcap (EW non-TOPIX names: all / top 500 by TV, EW TOPIX ranks 500+), overnight (EW close->open and
    open->close of TV ranks 1-500 and 501-1500).
    min_obs (Tokyo, Hong Kong): minimum number of quotes over the whole sample. v47 uses 250; v51 uses 0 for Tokyo,
    because a full-sample count looks ahead and drops recent IPOs from their first trading day.
    pool (Tokyo pit_tv): v47 restricts the daily point-in-time ranking to a static top `pool` by 2016-2025 mean traded
    value, which also looks ahead; 'all' (v52+) keeps every stock the point-in-time rule ever selects."""
    C, AC, V, O, meta = markets.jp_frames(); topix = markets.jp_topix()
    keep = [c for c in C.columns if C[c].notna().sum() > u.get('min_obs', 250)]
    R = np.log(AC[keep] / AC[keep].shift(1)).where(lambda x: x.abs() < 0.35); R.index = [x.date() for x in R.index]
    DVd = C[keep] * V[keep]; dv = DVd.loc['2016':'2025'].mean().fillna(0).sort_values(ascending=False)
    if u['type'] == 'static_tv':
        L = R[list(dv.index[:u['n']])]
    elif u['type'] == 'pit_tv':
        look = u['look']; rk = DVd.rolling(look, min_periods=int(0.6 * look)).mean().shift(1).rank(axis=1, ascending=False)
        cols = list(rk.columns[(rk <= u['n']).any()]) if u['pool'] == 'all' else list(dv.index[:u['pool']])   # 'all': no static pool (lead 14)
        rk = rk[cols]
        L = R[cols].where(_mask_from(rk <= u['n'], R).values, 0.0)
    else:
        raise ValueError(u)
    L = _name(L); X = []
    if 'smallcap' in legs:
        nt = [c for c in keep if c not in topix]; ntt = [c for c in dv.index if c in set(nt)][:500]; tsm = [c for c in dv.index if c in topix][500:]
        X.append(pd.DataFrame({'x_nontopix_all': R[nt].mean(1), 'x_nontopix_top500': R[ntt].mean(1), 'x_topix_small': R[tsm].mean(1)}))
    if 'overnight' in legs:
        A = AC.where(AC > 0); AO = O.where(O > 0) * A / C; lr = lambda a, b: np.log(a / b).where(lambda z: z.abs() < 0.3)
        co = lr(AO, A.shift(1)); oc = lr(A, AO)                 # TOPIX names only, as in v47 (its OHLC file held TOPIX)
        t1 = [c for c in dv.index[:500] if c in topix]; t2 = [c for c in dv.index[500:1500] if c in topix]
        E = pd.DataFrame({'x_co_t500': co[t1].mean(1), 'x_oc_t500': oc[t1].mean(1), 'x_co_t1500': co[t2].mean(1), 'x_oc_t1500': oc[t2].mean(1)})
        E.index = [x.date() for x in E.index]; X.append(E)
    return L, X


# ------------------------------------------------------------------ Hong Kong --------------------------------------------------------------
def hongkong(u, legs=()):
    """static_tv n; monthly_tv n/look/pool (monthly re-selection of the top n by trailing traded value, buffer 1.33 n);
    threshold_daily / threshold_monthly mhkd/look/pool (trailing mean traded value > mhkd million HKD)."""
    C, V = markets.hk_frames()[:2]
    C = C.dropna(how='all'); C = C.loc[:, C.notna().sum() > u.get('min_obs', 250)]; V = V.reindex(index=C.index, columns=C.columns)
    DV = C * V; R = markets.returns_from_close(C)
    st = DV.loc['2016':'2025'].mean().dropna().sort_values(ascending=False)
    t = u['type']
    if t == 'static_tv':
        return _name(R[list(st.index[:u['n']])]), []
    cols = list(st.index[:u['pool']]); look = u['look']; adv = DV.rolling(look, min_periods=int(look * 0.6)).mean()
    if t == 'monthly_tv':
        rk = adv.rank(axis=1, ascending=False).values; M = np.zeros(rk.shape, bool); cur = np.zeros(rk.shape[1], bool)
        for i in range(rk.shape[0]):                       # enter at rank <= n, stay while rank <= 1.33 n
            r = np.nan_to_num(rk[i], nan=1e9)
            if i == 0 or DV.index[i].month != DV.index[i - 1].month: cur = np.where(cur, r <= 1.33 * u['n'], r <= u['n'])
            M[i] = cur
        Mt = pd.DataFrame(M, index=DV.index, columns=DV.columns).shift(1).fillna(False).astype(bool)
    elif t == 'threshold_daily':
        Mt = adv.shift(1) > u['mhkd'] * 1e6
    elif t == 'threshold_monthly':
        Mt = pd.DataFrame(False, index=DV.index, columns=DV.columns); cur = None
        for i_, dt_ in enumerate(DV.index):
            if i_ == 0 or dt_.month != DV.index[i_ - 1].month:
                cur = (adv.iloc[i_ - 1] > u['mhkd'] * 1e6).values if i_ > 0 else np.zeros(DV.shape[1], bool)
            Mt.iloc[i_] = cur
    else:
        raise ValueError(u)
    Mm = Mt.reindex(index=pd.to_datetime(R.index), columns=cols).fillna(False).values
    return _name(R[cols].where(Mm, 0.0)), []


# ------------------------------------------------------------------ Korea -----------------------------------------------------------------
def pick_universe(R, DV, n, y0, y1):
    """top-n columns by mean of DV over years [y0, y1]"""
    yy = np.array([d.year for d in DV.index]); m = (yy >= y0) & (yy <= y1)
    s = DV.iloc[m].mean(0).fillna(0).sort_values(ascending=False); return R[list(s.index[:n])]


def korea(u, legs=()):
    """k200_pit: KOSPI 200 point-in-time members (shipped daily membership); kospi_cap n: static KOSPI top n by mean
    market cap 2016-2025. Returns from the KRX close (marcap)."""
    P = markets.kr_panel(); R = markets.returns_from_close(P['Close']); MC = P['Marcap'].copy(); MC.index = R.index; kq = P['kosdaq']
    if u['type'] == 'k200_pit':
        M = markets.k200_members().reindex(pd.to_datetime(R.index)).fillna(False).astype(bool); ever = [c for c in M.columns if c in R.columns]
        return _name(R[ever].where(M[ever].values, 0.0)), []
    if u['type'] == 'kospi_cap':
        return _name(pick_universe(R.loc[:, ~kq], MC.loc[:, ~kq], u['n'], 2016, 2025)), []
    raise ValueError(u)


# ------------------------------------------------------------------ Shanghai --------------------------------------------------------------
def shanghai(u, legs=()):
    """csi300_pit: every CSI 300 member since 2016, returns zeroed in the months it is not a member; the month-end
    composition is applied from the following month, shifted by shift_months (v47: -1, i.e. one month early)."""
    if u['type'] != 'csi300_pit': raise ValueError(u)
    cm = markets.cn_index_members(); cm3 = cm[cm['index'] == 'hs300']; ever = sorted(set(cm3[cm3.date >= '2016-01-01'].tk))
    C = markets.cn_close(ever); C = C.loc[:, C.notna().sum() > 250]; ever = list(C.columns); R = markets.returns_from_close(C)
    memb = cm3.assign(ym=(cm3.date + pd.offsets.MonthBegin(1)).dt.to_period('M')).groupby('ym').tk.apply(set)
    ym = pd.to_datetime(R.index).to_period('M'); M = np.zeros((len(R), len(ever)), bool); pos = {c: i for i, c in enumerate(ever)}
    for i, p in enumerate(ym):
        for c in memb.get(p, ()):
            j = pos.get(c)
            if j is not None: M[i, j] = True
    sh = int(round(u.get('shift_months', -1) * 21)); Mx = np.zeros_like(M)
    if sh < 0: Mx[:sh] = M[-sh:]
    elif sh > 0: Mx[sh:] = M[:-sh]
    else: Mx = M
    return _name(R.where(Mx, 0.0)), []


BUILDERS = {1: tokyo, 2: hongkong, 3: korea, 4: shanghai}
LIBRARIES = {'jp_wide': lambda: markets.wide_library('jp').add_prefix('w_'), 'hk_wide': lambda: markets.wide_library('hk').add_prefix('w_'),
             'kr_kospi': markets.kr_library, 'cn_fl4': markets.cn_library}
