"""Install a user-owned, local Jetson diagnostic bundle. Does not enable autostart."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT/'agent'))
from edgevision_agent.diag_search import _DOCS
from edgevision_agent.diagnostic import experiment


def install(dest, score, vlm):
    os.umask(0o077)
    dest.mkdir(mode=0o700, exist_ok=False)
    package = Path('agent/edgevision_agent')
    (dest/package).mkdir(parents=True)
    (dest/'docs').mkdir()
    for module in ('__init__', 'diag_search', 'diag_policy', 'diag_mcp', 'diagnostic'):
        src = package/(module+'.py')
        shutil.copyfile(PROJECT/src, dest/src)
    for name in _DOCS:
        shutil.copyfile(PROJECT/'docs'/name, dest/'docs'/name)
    shutil.copyfile(score, dest/'score.json')
    if (score.parent/'task-score.json').exists():
        for name in ('task-score.json', 'every_frame-det.json', 'adaptive-det.json'):
            shutil.copyfile(score.parent/name, dest/name)
    experiment(dest)
    if vlm:
        # Only a local operator supplies the existing J10 asset paths.
        config = json.loads(vlm.read_text(encoding='utf8'))
        paths = {k: str(Path(config[k]).expanduser().resolve(strict=True))
                 for k in ('binary','visual','llm','plugin')}
        (dest/'vlm.json').write_text(json.dumps(paths), encoding='utf8')
    launcher = dest/'ev-agent'
    launcher.write_text('#!/bin/sh\nset -eu\ncd "$(dirname "$0")"\n'
                        'exec python3 -B -S -m agent.edgevision_agent.diagnostic "$@" --root "$PWD"\n',
                        encoding='utf8', newline='\n')
    launcher.chmod(0o700)
    print(launcher, 'serve')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dest', type=Path, default=Path.home()/'edgevision-agent')
    ap.add_argument('--score', type=Path, default=PROJECT/'evidence/2026-12-27/flow/score.json')
    ap.add_argument('--vlm', type=Path)
    args = ap.parse_args()
    install(args.dest, args.score, args.vlm)
