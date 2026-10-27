"""Shanghai / Shenzhen A-shares from baostock (free, no account): daily post-adjusted close (adjustflag 1) and traded
amount, 2005-01-01 -> 2025-09-30, delisted stocks included. One cache file per stock (cache/baostock/<code>.csv):
re-running resumes where it stopped; failed codes are listed and retried on the next run. The server answers slowly
from Europe (10-20 s per stock), so `workers` sessions run in parallel on disjoint shares of the codes.
Universe: 'csi' = every CSI 300 / CSI 500 member since 2015 (data/ext/cn_index_members.csv; what v47 uses),
'all' = every A-share ever listed (query_stock_basic, ~5 500 codes, several hours)."""
import time

import pandas as pd

from ..config import CACHE, EXT

START, END = '2005-01-01', '2025-09-30'


def universe(which):
    if which == 'csi':                                            # CSI 300 members first (the only ones v47 uses)
        cm = pd.read_csv(EXT / 'cn_index_members.csv', dtype=str); h = sorted(set(cm.code[cm['index'] == 'hs300']))
        return h + sorted(set(cm.code) - set(h))
    import baostock as bs
    rs = bs.query_stock_basic(); rows = []
    while rs.error_code == '0' and rs.next(): rows.append(dict(zip(rs.fields, rs.get_row_data())))
    b = pd.DataFrame(rows); b = b[b.type == '1']                 # type 1 = stock (2 index, 3 other, ...)
    return sorted(set(b.code))


def download(which='csi', force=False, workers=4):
    import multiprocessing as mp
    import baostock as bs
    d = CACHE / 'baostock'; d.mkdir(parents=True, exist_ok=True)
    if which != 'csi': bs.login()
    codes = universe(which)
    if which != 'csi': bs.logout()
    todo = [c for c in codes if force or not (d / f'{c}.csv').exists()]
    print(f'baostock: {len(codes)} codes, {len(todo)} to fetch with {workers} sessions', flush=True)
    with mp.Pool(workers) as pool:
        fails = pool.starmap(_worker, [(todo[i::workers], i) for i in range(workers)])
    fail = sum(fails, [])
    print(f'baostock: done, {len(fail)} failures' + (f' (re-run to retry): {fail[:10]}' if fail else ''), flush=True)


def _worker(todo, wid):
    import baostock as bs
    d = CACHE / 'baostock'; t0 = time.time(); fail = []
    lg = bs.login(); assert lg.error_code == '0', lg.error_msg
    for i, c in enumerate(todo):
        ok = False
        for k in range(3):
            try:
                rs = bs.query_history_k_data_plus(c, 'date,close,amount', start_date=START, end_date=END, frequency='d', adjustflag='1')
                if rs.error_code != '0': raise RuntimeError(rs.error_msg)
                rows = []
                while rs.next(): rows.append(rs.get_row_data())
                pd.DataFrame(rows, columns=['date', 'close', 'amount']).to_csv(d / f'{c}.csv', index=False); ok = True; break
            except Exception as e:
                print(f'  {c}: {e}; relogin', flush=True); time.sleep(5 * (k + 1)); bs.logout(); bs.login()
        if not ok: fail.append(c)
        if (i + 1) % 25 == 0: print(f'baostock session {wid}: {i + 1}/{len(todo)} ({time.time() - t0:.0f}s)', flush=True)
    bs.logout(); return fail


def load_wide():
    """(close, amount) DataFrames dates x tickers ('600000.SS' / '000001.SZ')."""
    C, A = {}, {}
    for f in sorted((CACHE / 'baostock').glob('*.csv')):
        x = pd.read_csv(f)
        if len(x) == 0: continue
        ex, num = f.stem.split('.'); tk = f'{num}.{"SS" if ex == "sh" else "SZ"}'
        x.index = pd.to_datetime(x.date)
        C[tk] = pd.to_numeric(x.close, errors='coerce'); A[tk] = pd.to_numeric(x.amount, errors='coerce')
    return pd.DataFrame(C).sort_index().astype('float32'), pd.DataFrame(A).sort_index().astype('float32')
