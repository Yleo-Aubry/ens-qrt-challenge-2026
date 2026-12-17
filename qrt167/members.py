"""Member jobs (configs/v47.json 'jobs'). A job predicts its group's allocations, leave-one-day-out, on the union of
the build days (test targets) and the lag-0 days (internal evaluation), and writes one members/<name>.npz per member.

kind replicate      weekly-style replication on a stock universe + factor library (one function for the 4 places;
                    replaces jp_wide_test / cap_pit_test / kr_k200_test / cn_g_test); several ridge lams share a run
kind daily_lib      daily allocations: neutralized signal library (P_lib) + own template (P_tpl)       (daily_v2)
kind daily_pool     daily allocations: pooled per-stock multipliers model                               (daily_pool2)
kind weekly_signal  weekly 'signal' allocations: rich neutralized signal library                       (weekly_v2)"""
import os
import re
import subprocess
import sys
import time

import numpy as np

from . import store
from .calendar import group_dates, known_series, sel_days
from .config import LOGS, ROOT, ensure_dirs
from .kernel import prep2, replicate


def outputs(name, job):
    return list(job['lams']) if job['kind'] == 'replicate' else [name]


def _union(g, modes):
    sels = {md: sel_days(g, md) for md in modes}; return sels, np.unique(np.concatenate(list(sels.values())))


def _save(name, sels, sel_all, outs):
    for md, s in sels.items():
        rows = np.searchsorted(sel_all, s); store.save(name, md, s, {k: P[rows] for k, P in outs.items()})


def run_replicate(cfg, job, modes, log):
    from .universes import BUILDERS, LIBRARIES
    g = job['group']; p = {**cfg['replication_defaults'][str(g)], **job}
    gdays, m, Rn, LAG = known_series(g); base = np.mean(~np.isnan(Rn), 1) >= 0.5; sels, sel_all = _union(g, modes)
    L, legs = BUILDERS[g](p['universe'], p.get('legs', ())); lib = LIBRARIES[p['library']]()
    for E in legs: lib = lib.join(E, how='left')
    nst = L.shape[1]; L = L.join(lib, how='left'); ds = group_dates(g)
    log(f'group {g}: {nst} stock columns + {L.shape[1] - nst} library columns, {len(sel_all)} days to predict')
    X, okX = prep2(L, ds); ck = str(store.path(next(iter(p['lams'])))) + f'.ckpt_{"_".join(modes)}.npz'
    if p['qscale'] != 1:                               # stock columns scaled by sd^(1-q): q=1 standardized, q=0 raw returns
        sc = [i for i, c in enumerate(L.columns) if re.fullmatch(r's\d+', str(c))]; sd = L.reindex(ds).iloc[:, sc].std().values
        sd = np.where(np.isnan(sd) | (sd <= 0), np.nanmedian(sd), sd); X[:, sc] *= (sd / np.nanmedian(sd))[None, :] ** (1 - p['qscale'])
    if p['intercept'] > 0: X = np.column_stack([X, np.where(okX, p['intercept'], 0.0)])
    P = replicate(X, okX, Rn, sel_all, base, sorted(set(p['lams'].values())), tau=float(p['tau']), tauL=float(p['tauL']), chunk=p['chunk'], log=log, ckpt=ck)
    for name, lam in p['lams'].items(): _save(name, sels, sel_all, {'P': P[lam]})
    if os.path.exists(ck): os.remove(ck)


def run_job(cfg, name, modes=('build', 'lag0')):
    job = cfg['jobs'][name]; t0 = time.time(); log = lambda s: print(f'[{name} {time.time() - t0:5.0f}s] {s}', flush=True)
    if job['kind'] == 'replicate': run_replicate(cfg, job, modes, log)
    else:
        from . import daily
        g = job['group']; sels, sel_all = _union(g, modes)
        outs = {'daily_lib': daily.daily_lib, 'daily_pool': daily.daily_pool, 'weekly_signal': daily.weekly_signal}[job['kind']](job, sel_all, log)
        _save(name, sels, sel_all, outs)
    log('done')


def run_jobs(cfg, names=None, n_parallel=1, force=False, modes=('build', 'lag0'), config_path=None):
    """Runs the jobs whose outputs are missing (all, or `names`), n_parallel processes at a time (each single-threaded
    BLAS; ~2 GB of RAM per Tokyo / HK job). Logs in logs/<job>.log."""
    ensure_dirs(); names = names or list(cfg['jobs'])
    todo = [n for n in names if force or not all(store.has(o, md) for o in outputs(n, cfg['jobs'][n]) for md in modes)]
    print(f'members: {len(todo)} jobs to run ({len(names) - len(todo)} up to date), {n_parallel} at a time', flush=True)
    env = {**os.environ, 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'PYTHONUNBUFFERED': '1'}
    running = {}; failed = []; t0 = time.time()
    while todo or running:
        while todo and len(running) < n_parallel:
            n = todo.pop(0); f = open(LOGS / f'{n}.log', 'w')
            running[n] = (subprocess.Popen([sys.executable, '-m', 'qrt167', 'member-job', n, '--modes', ','.join(modes)] + (['--config', str(config_path)] if config_path else []), cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT), f)
            print(f'  start {n} ({time.time() - t0:.0f}s)', flush=True)
        time.sleep(5)
        for n, (pr, f) in list(running.items()):
            if pr.poll() is not None:
                f.close(); del running[n]
                if pr.returncode: failed.append(n)
                print(f'  {"FAILED" if pr.returncode else "done"} {n} ({time.time() - t0:.0f}s, {len(todo)} waiting)', flush=True)
    print(f'members: finished, {len(failed)} failed' + (f': {failed} (see logs/)' if failed else ''), flush=True)
