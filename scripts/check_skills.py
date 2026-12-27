"""Offline lint for this repository's module index, local links and skill mirrors."""
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / '.agents/skills'
MIRROR = ROOT / '.claude/skills'
INDEX = ROOT / 'projects/edgevision/AGENTS.md'


def files(base):
    return {p.relative_to(base): p.read_bytes() for p in base.rglob('*') if p.is_file()}


def main():
    src, mirror = files(SOURCE), files(MIRROR)
    errors = []
    for p in sorted(src.keys() | mirror.keys()):
        if src.get(p) != mirror.get(p):
            errors.append(f'mirror mismatch: {p}')
    skills = [SOURCE/p for p in src if p.name == 'SKILL.md']
    names = {p.parent.name for p in skills}
    rows = [s for s in INDEX.read_text(encoding='utf8').splitlines() if s.startswith('|')]
    routes = {'edgevision-' + s for s in re.findall(r'`([a-z][a-z0-9-]*)`', '\n'.join(rows))}
    if not names or names != routes:
        errors.append(f'index mismatch: {sorted(names ^ routes)}')
    for p in skills:
        doc = p.read_text(encoding='utf8')
        header = doc.split('---', 2)
        if (len(header) < 3 or header[0] or
                'name: ' + p.parent.name not in header[1].splitlines() or
                not re.search(r'^description: \S', header[1], re.M) or not header[2].strip()):
            errors.append(f'missing name, description or body: {p.parent.name}')
        for name in re.findall(r'`(edgevision-[a-z][a-z0-9-]*)`', doc):
            if name not in names:
                errors.append(f'{p.parent.name}: unknown skill {name}')
    for p in skills + [INDEX, ROOT/'AGENTS.md', ROOT/'agent.md', ROOT/'CLAUDE.md', ROOT/'SKILL.md']:
        for ref in re.findall(r'\]\(([^)#]+)(?:#[^)]*)?\)', p.read_text(encoding='utf8')):
            if '://' not in ref and not (p.parent/ref).exists():
                errors.append(f'{p.relative_to(ROOT)}: broken link {ref}')
    if errors:
        print('\n'.join(errors), file=sys.stderr)
        return 1
    print(f'{len(skills)} modules, index, links and mirrors OK')
    return 0


if __name__ == '__main__':
    sys.exit(main())
