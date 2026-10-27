"""Member predictions: one file members/<name>.npz per member (a single writer per file, so no lock).
Content per mode (build / lag0): sel_<mode> (group-day indices) and <out>_<mode> (days x allocations of the group);
single-output members use out = 'P'."""
import os

import numpy as np

from .config import MEMBERS

ROOT = MEMBERS


def set_root(d):
    """switch the member store (members/ for regenerated members, members_legacy/ for the shipped v47 ones)."""
    global ROOT
    ROOT = d; os.makedirs(d, exist_ok=True)


def path(name):
    return ROOT / f'{name}.npz'


def save(name, mode, sel, outputs):
    f = path(name); cur = {}
    if os.path.exists(f):
        with np.load(f) as z: cur = {k: z[k] for k in z.files}
    cur[f'sel_{mode}'] = np.asarray(sel)
    for out, P in outputs.items(): cur[f'{out}_{mode}'] = P
    tmp = str(f) + '.tmp.npz'; np.savez_compressed(tmp, **cur); os.replace(tmp, f)


def has(name, mode, out='P'):
    f = path(name)
    if not os.path.exists(f): return False
    with np.load(f) as z: return f'{out}_{mode}' in z.files


def load(ref, mode):
    """ref = 'name' or 'name:out' -> (P, sel), or None when the member is missing."""
    name, out = (ref.split(':', 1) + ['P'])[:2]
    if not has(name, mode, out): return None
    with np.load(path(name)) as z: return z[f'{out}_{mode}'], z[f'sel_{mode}']
