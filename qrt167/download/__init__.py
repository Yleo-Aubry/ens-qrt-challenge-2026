"""Public market data. `run` downloads into data/cache/ (resumable); `make_ext` turns the caches into the files the
members read, in data/ext/:
  jp_{open,close,adjclose,volume}.parquet + jp_meta.csv   Tokyo, every Prime / Standard / Growth stock (Yahoo)
  hk_{open,close,adjclose,volume}.parquet + hk_meta.csv   Hong Kong Main Board equities (Yahoo)
  cn_{close,amount}.parquet                               A-shares, post-adjusted close (baostock)
  kr_panel.npz                                            KRX panel (marcap)"""
import shutil

from ..config import CACHE, EXT


def run(sources, force=False):
    from . import lists
    if 'lists' in sources or 'jp' in sources: jl = lists.jpx_list(force)
    if 'lists' in sources or 'hk' in sources: hl = lists.hkex_list(force)
    if 'jp' in sources:
        from .yahoo import download
        download('jp', list(jl[jl.stock.astype(str) == 'True'].ticker), force=force)
    if 'hk' in sources:
        from .yahoo import download
        download('hk', list(hl.ticker), force=force)
    if 'cn' in sources or 'cn-all' in sources:
        from .baostock_cn import download
        download('all' if 'cn-all' in sources else 'csi', force=force)
    if 'kr' in sources:
        from .marcap_kr import download
        download(force=force)


def _save_yahoo(mk):
    from .yahoo import load_wide
    W = load_wide(mk); ok = W['Close'].notna().sum(1) > 50              # the market's own trading days only
    for fld, name in (('Open', 'open'), ('Close', 'close'), ('Adj Close', 'adjclose'), ('Volume', 'volume')):
        x = W[fld][ok]; x.index.name = 'date'; x.to_parquet(EXT / f'{mk}_{name}.parquet', compression='zstd')
    shutil.copy(CACHE / 'lists' / f'{mk}_meta.csv', EXT / f'{mk}_meta.csv')
    print(f'{mk}: {int(ok.sum())} days x {W["Close"].shape[1]} tickers -> data/ext/{mk}_*.parquet', flush=True)


def make_ext(markets):
    for mk in markets:
        if mk in ('jp', 'hk'): _save_yahoo(mk)
        elif mk == 'cn':
            from .baostock_cn import load_wide
            C, A = load_wide(); C.index.name = A.index.name = 'date'
            C.to_parquet(EXT / 'cn_close.parquet', compression='zstd'); A.to_parquet(EXT / 'cn_amount.parquet', compression='zstd')
            print(f'cn: {C.shape} -> data/ext/cn_close.parquet, cn_amount.parquet', flush=True)
        elif mk == 'kr':
            from .marcap_kr import make_panel
            make_panel()
