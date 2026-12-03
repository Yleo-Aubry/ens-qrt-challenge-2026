"""Command line: python -m qrt167 <command> [options]   (run from the repository root)

  prepare                 challenge CSVs -> work/tensor.npz, known series
  download [SOURCE ...]   market data: lists, jp, hk, cn, kr (all if none given); resumable
  ext                     downloaded caches -> data/ext/*.parquet / kr_panel.npz (the files the members read)
  members [NAME ...]      regenerate members (jobs of --config, default configs/v47.json); --jobs N parallel processes
  build                   members/ -> out/submission_<tag>.csv
  test-a                  non-regression: shipped v47 member predictions -> v47 bit for bit
  eval-lag0               internal lag-0 accuracy of the ensembles (block bootstrap s.e.)
  compare                 agreement with reference submissions (optional) and lag-0 accuracy vs the reference values
"""
import argparse
import sys
import warnings

from .config import LEGACY, MEMBERS, OUT, ROOT, load_config


def main(argv=None):
    ap = argparse.ArgumentParser(prog='qrt167', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command')
    ap.add_argument('names', nargs='*')
    ap.add_argument('--config', default=None)
    ap.add_argument('--tag', default='e2e')
    ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--modes', default='build,lag0')
    a = ap.parse_args(argv); cfg = load_config(a.config); warnings.filterwarnings('ignore')

    if a.command == 'prepare':
        from .data import prepare
        from .calendar import known_series
        prepare(cfg)
        for g in (1, 2, 3, 4):
            gd, m, Rn, LAG = known_series(g); print(f'group {g}: {len(gd)} known days x {len(m)} allocations', flush=True)
    elif a.command == 'download':
        from .download import run as dl
        dl(a.names or ['lists', 'jp', 'hk', 'cn', 'kr'], force=a.force)
    elif a.command == 'ext':
        from .download import make_ext
        make_ext(a.names or ['jp', 'hk', 'cn', 'kr'])
    elif a.command == 'members':
        from .members import run_jobs
        run_jobs(cfg, a.names, n_parallel=a.jobs, force=a.force, modes=a.modes.split(','), config_path=a.config)
    elif a.command == 'member-job':                     # internal: one job in this process
        from .members import run_job
        run_job(cfg, a.names[0], modes=a.modes.split(','))
    elif a.command == 'build':
        from .ensemble import build
        build(cfg, a.tag)
    elif a.command == 'test-a':
        from . import store
        from .ensemble import build
        from .legacy import V47_MD5, import_legacy, md5_lf
        store.set_root(ROOT / 'members_legacy'); import_legacy()
        f = build(cfg, 'v47_legacy'); h = md5_lf(f)
        ok = h == V47_MD5; print(f'TEST A: md5 {h} {"== v47 -> PASSED" if ok else "!= " + V47_MD5 + " -> FAILED"}', flush=True)
        sys.exit(0 if ok else 1)
    elif a.command == 'eval-lag0':
        from .evaluate import eval_lag0
        eval_lag0(cfg)
    elif a.command == 'compare':
        from .evaluate import compare
        compare(cfg, a.tag)
    else:
        ap.error(f'unknown command {a.command}')


if __name__ == '__main__':
    main()
