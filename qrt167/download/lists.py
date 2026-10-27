"""Security lists: JPX listed issues (data_j.xlsx, with TOPIX New Index Series size category) and HKEX list of securities.
Both are the CURRENT lists (delisted names are absent, as in the original data)."""
import io
import urllib.request

import pandas as pd

from ..config import CACHE

JPX_URL = 'https://www.jpx.co.jp/markets/statistics-equities/misc/tvdivq0000001vg2-att/data_j.xlsx'
HKEX_URL = 'https://www.hkex.com.hk/eng/services/trading/securities/securitieslists/ListOfSecurities.xlsx'
UA = {'User-Agent': 'Mozilla/5.0'}


def _get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r: return r.read()


def jpx_list(force=False):
    """cache/lists/jp_meta.csv: ticker (Yahoo), code, name, segment, size (Core30 / Large70 / Mid400 / Small1 / Small2 / -),
    topix (bool), stock (bool: domestic or foreign shares on Prime / Standard / Growth; ETF, REIT, PRO Market... excluded)."""
    f = CACHE / 'lists' / 'jp_meta.csv'; f.parent.mkdir(parents=True, exist_ok=True)
    if f.exists() and not force: return pd.read_csv(f, dtype=str)
    raw = _get(JPX_URL); (CACHE / 'lists' / 'data_j.xlsx').write_bytes(raw)
    d = pd.read_excel(io.BytesIO(raw), dtype=str)
    d.columns = ['date', 'code', 'name', 'segment', 's33c', 's33', 's17c', 's17', 'sizec', 'size'][:len(d.columns)] + list(d.columns[10:])
    size = d['size'].fillna('-').str.replace('TOPIX ', '').str.replace(' ', '')
    out = pd.DataFrame({'ticker': d.code.str.strip() + '.T', 'code': d.code.str.strip(), 'name': d.name, 'segment': d.segment,
                        'sector33': d.s33, 'size': size})
    out['topix'] = out['size'].isin(['Core30', 'Large70', 'Mid400', 'Small1', 'Small2'])
    out['stock'] = out.segment.str.contains('株式', na=False) & ~out.segment.str.contains('PRO', na=False)
    out.to_csv(f, index=False); print(f'JPX list: {len(out)} issues, stocks {out.stock.sum()}, TOPIX {out.topix.sum()}', flush=True)
    return out.astype(str)


def hkex_list(force=False):
    """cache/lists/hk_meta.csv: ticker (Yahoo, e.g. 0005.HK), code, name for the Main Board equity securities."""
    f = CACHE / 'lists' / 'hk_meta.csv'; f.parent.mkdir(parents=True, exist_ok=True)
    if f.exists() and not force: return pd.read_csv(f, dtype=str)
    raw = _get(HKEX_URL); (CACHE / 'lists' / 'ListOfSecurities.xlsx').write_bytes(raw)
    d = pd.read_excel(io.BytesIO(raw), header=2, dtype=str)
    d = d[(d['Category'] == 'Equity') & d['Sub-Category'].str.contains('Main Board', na=False)]
    code = d['Stock Code'].str.strip().astype(int)
    out = pd.DataFrame({'ticker': [f'{c:04d}.HK' for c in code], 'code': code.astype(str), 'name': d['Name of Securities'].values})
    out.to_csv(f, index=False); print(f'HKEX list: {len(out)} Main Board equities', flush=True)
    return out.astype(str)
