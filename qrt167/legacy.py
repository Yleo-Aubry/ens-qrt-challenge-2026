"""Import of the member pickles shipped with the v47 bundle (legacy/*.pkl) into a separate member store
(members_legacy/) under the clean names, so that `build` on them must give v47 bit for bit (non-regression test A).

Legacy keys written 'A|B' meant: take A and fill its all-NaN days (Tokyo holiday follow-ups) from B. The fill is
done here, once; the clean ensemble config has no fallback syntax."""
import hashlib
import pickle

import numpy as np

from . import store
from .config import LEGACY

MAP = {
    'jp_all800': ('jp_wide_build.pkl', 'ALL800|ALL800_hf'),
    'jp_all800_x': ('jp_wide_build.pkl', 'ALL800_x_hf'),
    'jp_pd600_21': ('jp_wide_build.pkl', 'PD600_21_1000|PD600_21_1000_hf'),
    'jp_pd600_63': ('jp_wide_build.pkl', 'PD600_63_1000|PD600_63_1000_hf'),
    'jp_pd600_63_x2': ('jp_wide_build.pkl', 'PD600_63_1000_x_x2_hf'),
    **{f'hk_{k}': ('cap_pit_g2_build.pkl', k) for k in
       ('stv500', 'tvdm250_63_500', 'tvdm300_63_500', 'tvdm400_63_600', 'thrd32_63_500', 'thrm32_63_500', 'thrd24_63_500')},
    'kr_K': ('kr_k200_test_off0build.pkl', 'K'), 'kr_P': ('kr_k200_test_off0build.pkl', 'P'),
    'kr_Kl2': ('kr_k200_test_off0build.pkl', 'Kl2'),
    'kr_K_q0': ('kr_k200_test_off0build_q0.pkl', 'K'), 'kr_P_q0': ('kr_k200_test_off0build_q0.pkl', 'P'),
    'kr_Kl2_q0': ('kr_k200_test_off0build_q0.pkl', 'Kl2'),
    'kr_K_q0_t30': ('kr_k200_test_off0build_q0.pkl', 'K_t30'), 'kr_P_q0_t30': ('kr_k200_test_off0build_q0.pkl', 'P_t30'),
    'cn_Gl2_q0': ('cn_g_test_off0build_Gl2_q0.pkl', 'Gl2_q0'),
    'cn_Gl1_q0': ('cn_g_test_off0build_Gl1_Gl1.5_q0.pkl', 'Gl1_q0'),
    'cn_Gl1.5_q0': ('cn_g_test_off0build_Gl1_Gl1.5_q0.pkl', 'Gl1.5_q0'),
    'dv2_g1': ('daily_v2_g1_build_pc10_t120_v120_lk63.pkl', ('P_lib', 'P_tpl')),
    'dv2_g2': ('daily_v2_g2_build_pc8_t120_v250_thr32.pkl', ('P_lib', 'P_tpl')),
    'dv2_g3': ('daily_v2_g3_build_pc8_t120_v250.pkl', ('P_lib', 'P_tpl')),
    'dv2_g4': ('daily_v2_g4_build_pc8_t120_v250.pkl', ('P_lib', 'P_tpl')),
    'pool2_g2': ('daily_pool2_g2_build_pc8_v250_thr32.pkl', None),
    'pool2_g3': ('daily_pool2_g3_build_pc8_v250.pkl', None),
    'pool2_g4': ('daily_pool2_g4_build_pc8_v250.pkl', None),
    'wsig_g1': ('weekly_v2_g1_build_pc10_t120_rich.pkl', 'P_lib'),
    'wsig_g2': ('weekly_v2_g2_build_pc5_t120_rich.pkl', 'P_lib'),
    'wsig_g3': ('weekly_v2_g3_build_pc8_t120_rich.pkl', 'P_lib'),
    'wsig_g4': ('weekly_v2_g4_build_pc8_t120_rich.pkl', 'P_lib'),
}
V47_MD5 = '9e456701e9ed3dadd364641c5438eb31'


def _get(d, key):
    keys = key.split('|'); P0 = d['res'][keys[0]]
    for ak in keys[1:]:
        nanr = np.isnan(P0).all(1); P0 = P0.copy(); P0[nanr] = d['res'][ak][nanr]
    return P0


def import_legacy(log=print):
    cache = {}
    for name, (fn, key) in MAP.items():
        if fn not in cache:
            with open(LEGACY / fn, 'rb') as f: cache[fn] = pickle.load(f)
        d = cache[fn]; sel = np.asarray(d['sel'])
        if key is None: outs = {'P': d['P']}
        elif isinstance(key, tuple): outs = {k: d['res'][k] for k in key}
        else: outs = {'P': _get(d, key)}
        store.save(name, 'build', sel, outs)
    log(f'imported {len(MAP)} legacy members into {store.ROOT.name}/')


def md5_lf(path):
    with open(path, 'rb') as f: return hashlib.md5(f.read().replace(b'\r', b'')).hexdigest()
