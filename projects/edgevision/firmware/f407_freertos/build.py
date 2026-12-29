"""Host fault checks and an optional, isolated Cortex-M4 ELF build. No board access."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
LOCK = json.loads((ROOT / 'deps.lock.json').read_text(encoding='utf8'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(*args, cwd=ROOT, **kw):
    return subprocess.run(args, check=True, cwd=cwd, text=True, capture_output=True, **kw).stdout


def defines(args):
    opts = []
    if args.backlight:
        opts.append('-DEV_BL_ACTIVE_HIGH=' + str(int(args.backlight == 'active-high')))
    if args.start_dark:
        opts.append('-DEV_BL_START_DARK=1')
    return opts


def prepare(deps, fetch, dest):
    for folder, spec in LOCK.items():
        source = deps / folder
        if fetch and not source.exists():
            deps.mkdir(parents=True, exist_ok=True)
            url = 'https://github.com/' + spec['project'] + '.git'
            with TemporaryDirectory(dir=deps) as tmp:
                checkout = Path(tmp) / 'source'
                run('git', 'clone', '-c', 'core.autocrlf=false', '-c', 'core.eol=lf', '--quiet', '--branch', spec['tag'],
                    '--depth=1', '--filter=blob:none', '--no-checkout', '--sparse', url, checkout)
                if run('git', 'rev-parse', 'HEAD', cwd=checkout).strip() != spec['revision']:
                    raise ValueError('tag does not point to the locked revision')
                run('git', 'sparse-checkout', 'set', '--no-cone', *['/'+f for f in spec['files']], cwd=checkout)
                run('git', 'checkout', '--detach', spec['revision'], cwd=checkout)
                checkout.rename(source)
        for name, expected in spec['files'].items():
            data = (source / name).read_bytes()
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f'dependency mismatch: {folder}/{name}')
            target = dest / folder / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)


def target(args, out):
    prefix = args.prefix
    elf = out / 'lab.elf'
    with TemporaryDirectory() as tmp:
        dep = Path(tmp)
        prepare(args.deps.resolve(), args.fetch, dep)
        kernel = dep / 'kernel'
        port = kernel / 'portable/GCC/ARM_CM4F'
        includes = [kernel / 'include', port, dep / 'core/CMSIS/Core/Include', dep / 'device/Include']
        run(prefix + 'gcc', '-std=gnu11', '-mcpu=cortex-m4', '-mthumb', '-mfpu=fpv4-sp-d16',
            '-mfloat-abi=hard', '-ffreestanding', '-ffunction-sections', '-fdata-sections',
            '-Os', '-Wall', '-Wextra', '-Werror', *defines(args), '-I.', *['-I' + str(p) for p in includes],
            'startup.c', 'app.c', 'link.c', kernel / 'tasks.c', kernel / 'list.c', kernel / 'queue.c',
            port / 'port.c', '-Tmemory.ld', '-nostdlib', '-Wl,--gc-sections',
            '-Xlinker', '-Map', '-Xlinker', out / 'lab.map', '-lc', '-lgcc', '-o', elf)
        vec = dep / 'vectors'
        run(prefix + 'objcopy', '-j', '.vectors', '-O', 'binary', elf, vec)
        vectors = struct.unpack('<98I', vec.read_bytes())
    symbols = {name: int(addr, 16) for addr, name in re.findall(
        r'^([0-9a-fA-F]+)\s+\w\s+(\S+)$', run(prefix + 'nm', elf), re.M)}
    required = {1: 'Reset_Handler', 11: 'SVC_Handler', 14: 'PendSV_Handler',
                15: 'SysTick_Handler', 53: 'USART1_IRQHandler',
                74: 'DMA2_Stream2_IRQHandler', 86: 'DMA2_Stream7_IRQHandler'}
    if vectors[0] != 0x20020000 or any(vectors[i] != (symbols[s] | 1) for i, s in required.items()):
        raise ValueError('vector table mismatch')
    if ('ev_set_pf9' in symbols) != bool(args.backlight):
        raise ValueError('unexpected backlight linkage')
    if run(prefix + 'nm', '-u', elf).strip() or any(
            re.search('malloc|calloc|realloc|sbrk|heap|vPortFree|^_?free(_r)?$', s, re.I) for s in symbols):
        raise ValueError('unresolved or allocator symbol')
    sections = dict((k, int(v)) for k, v in re.findall(
        r'^(\.\w+)\s+(\d+)\s+', run(prefix + 'size', '-A', elf), re.M))
    flash = symbols['_data_image'] + sections.get('.data', 0) - 0x08000000
    ram = symbols['_dma_end'] - 0x20000000
    if not (0 < flash <= 512 * 1024 and 0 < ram <= 128 * 1024 - 2048 and
            0x20000000 <= symbols['_dma_start'] < symbols['_dma_end'] <= symbols['_stack_low']):
        raise ValueError('memory layout mismatch')
    return dict(compiler=run(prefix+'gcc', '--version').splitlines()[0], elf_sha256=digest(elf),
                flash_bytes=flash, static_sram_bytes=ram, exception_stack_bytes=2048,
                dma_bytes=sections['.dma'], allocator_symbols=0, vectors_checked=1+len(required),
                revisions={k:v['revision'] for k,v in LOCK.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', required=True, type=Path, help='new external directory')
    p.add_argument('--deps', type=Path, help='also build ARM ELF using this external cache')
    p.add_argument('--fetch', action='store_true', help='populate missing dependency folders using git')
    p.add_argument('--prefix', default='arm-none-eabi-')
    p.add_argument('--cc', default='gcc')
    p.add_argument('--backlight', choices=('active-low', 'active-high'), help='opt in to lab PF9 control')
    p.add_argument('--start-dark', action='store_true', help='request backlight off at startup')
    args = p.parse_args()
    if args.fetch and not args.deps:
        p.error('--fetch requires --deps')
    if args.start_dark and not args.backlight:
        p.error('--start-dark needs explicit --backlight polarity')
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    source = {f.name:digest(f) for f in sorted(ROOT.iterdir()) if f.is_file()}
    source['../../tools/j06_protocol.py'] = digest(ROOT.parents[1]/'tools/j06_protocol.py')
    test = out / ('test.exe' if sys.platform == 'win32' else 'test')
    run(args.cc, '-std=c11', '-O2', '-Wall', '-Wextra', '-Werror', *defines(args), 'test.c', 'link.c', '-o', test)
    data = dict(source_sha256=source, host_compiler=run(args.cc, '--version').splitlines()[0],
                backlight=args.backlight, start_dark=args.start_dark,
                host=json.loads(run(sys.executable, '-B', 'interop.py', test, args.backlight or 'disabled')),
                board_tested=False)
    if args.deps:
        data['cortex_m4'] = target(args, out)
    result = json.dumps(data, indent=2) + '\n'
    (out / 'report.json').write_text(result, encoding='utf8')
    print(result, end='')


if __name__ == '__main__':
    try:
        main()
    except subprocess.CalledProcessError as err:
        print(err.stdout, err.stderr, file=sys.stderr)
        raise
