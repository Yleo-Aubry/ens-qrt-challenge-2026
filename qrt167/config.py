"""Paths and configuration. Everything lives under the project root (the folder that contains qrt167/)."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / 'artifacts'          # calendar reconstruction artefacts (shipped, read-only)
EXT = ROOT / 'data' / 'ext'       # external market data (small files shipped, big ones downloaded)
CACHE = ROOT / 'data' / 'cache'   # raw download caches (resumable)
WORK = ROOT / 'work'              # tensor, known series, library caches
MEMBERS = ROOT / 'members'        # one .npz per member
LEGACY = ROOT / 'legacy'          # member pickles shipped with the v47 bundle (non-regression test A)
OUT = ROOT / 'out'
LOGS = ROOT / 'logs'


def load_config(path=None):
    path = Path(path) if path else ROOT / 'configs' / 'v47.json'
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def challenge_file(cfg, name):
    return Path(cfg['paths']['challenge_dir']) / name


def ensure_dirs():
    for d in (WORK, MEMBERS, OUT, LOGS, CACHE):
        os.makedirs(d, exist_ok=True)
