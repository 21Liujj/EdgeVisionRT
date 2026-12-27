"""Read-only lexical retrieval over a fixed set of local diagnostic notes."""
import os
from pathlib import Path
import re
import stat
import unicodedata


_DOCS = ('j01-ptq.md', 'j01-coco-full.md', 'j06-hardware.md', 'j06-workcell.md',
         'j13-droid28.md', 'j02-desk-check.md', 'agent-products.md')
_ALIASES = (
    (r'单片机|stm32(?:f407)?|f407|mcu', 'mcu'),
    (r'复位|重启|reset|reboot', 'reset'),
    (r'对时|时间同步|时钟同步|时间对', 'clock'),
    (r'混合精度|int8', 'int8'),
    (r'未替换|未上线|没上线|上线', '上线'),
    (r'摄像头|摄像机', '相机'),
)
_TOKEN = re.compile(r'[a-z][a-z0-9_]*|[\u3400-\u9fff]+')
_FILLER = re.compile(r'为什么|怎么样|怎么|如何|请问|是否|哪些|什么|重新|多少|有没有|能不能|[的了吗]')
_PATH = re.compile(r'(?:[a-zA-Z]{1,12}://|[a-zA-Z]:[\\/]|(?:[a-zA-Z_.$~-][\w.$~-]{0,254})?[\\/](?!\d|\s))'
                   r'[^\s，。；、！？”）\x60]*')


def _read(path):
    # Check the opened file as well as its name. Never follow links or read pipes.
    try:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > 256 * 1024:
            return ''
        flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0)
        with os.fdopen(os.open(path, flags), 'rb') as f:
            if os.path.samestat(info, os.fstat(f.fileno())):
                return f.read(256 * 1024).decode('utf-8-sig')
    except (OSError, UnicodeError):
        pass
    return ''


def _terms(text):
    text = unicodedata.normalize('NFKC', text).casefold()
    for pattern, term in _ALIASES:
        text = re.sub(pattern, ' ' + term + ' ', text)
    terms = set()
    for word in _TOKEN.findall(_FILLER.sub(' ', text)):
        if word.isascii():
            terms.add(word)
        else:
            terms.update(word[i:i + 2] for i in range(len(word) - 1))
    return terms


def _lines(markdown):
    fence = ''
    for number, line in enumerate(markdown.splitlines(), 1):
        line = line.strip()
        if fence:
            if line.startswith(fence):
                fence = ''
            continue
        if line.startswith(('~~~', '\x60\x60\x60')):
            fence = line[:3]
            continue
        if not line or line.startswith('<!--'):
            continue
        line = re.sub(r'!?\[([^]]*)\]\([^)]*\)', r'\1', line)
        line = _PATH.sub('…', line).replace('\x60', '').replace('**', '')
        yield number, line.strip('| ')


class DocIndex:
    """Build once from the docs directory. Queries never become filesystem paths."""

    def __init__(self, root: Path):
        self._rows = []
        root = Path(root)
        if not root.is_dir() or root.is_symlink() or getattr(root.lstat(), 'st_reparse_tag', 0):
            return
        for name in _DOCS:
            title = section = set()
            for line, text in _lines(_read(root / name)):
                if text.startswith('#'):
                    section = _terms(text)
                    if text.startswith('# '):
                        title = section
                    continue
                for start in range(0, len(text), 300):
                    snippet = text[start:start + 300]
                    terms = _terms(snippet)
                    if terms:
                        self._rows.append((name, line, snippet, terms, title | section))

    def search(self, query: str) -> list[dict]:
        if not isinstance(query, str) or len(query) > 512:
            return []
        wanted = _terms(query)
        results = []
        for doc, line, text, terms, context in self._rows:
            hits = wanted & terms
            covered = hits | (wanted & context)
            if not hits or len(covered) * 3 < len(wanted) or (len(covered) == 1 and len(wanted) > 1):
                continue
            # Body matches outweigh headings. Prefer measurements over proposal examples.
            score = 4 * len(hits) + len(covered)
            if doc == 'agent-products.md':
                score = max(1, score // 2)
            results.append(dict(doc=doc, line=line, text=text, score=score))
        results.sort(key=lambda row: -row['score'])
        return results[:3]
