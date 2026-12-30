"""Offline, single-worker experiment. Reuse only exact visual inputs within one frozen model."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from statistics import median
from unittest.mock import patch

from j10_host import ASSETS, WEIGHTS, REVISION, SYSTEM, file_hash, infer, read_inputs


class OneImage:
    """Keep a single encoded image including the intermediate DeepStack features."""
    def __init__(self, encode):
        self.encode = encode
        self.saved = None
        self.calls = self.hits = 0

    def __call__(self, pixel_values, image_grid_thw):
        import torch
        self.calls += 1
        if self.saved is not None:
            x, grid, features = self.saved
            if (x.dtype == pixel_values.dtype and grid.dtype == image_grid_thw.dtype
                    and torch.equal(grid, image_grid_thw) and torch.equal(x, pixel_values)):
                self.hits += 1
                return features
        self.saved = None
        result = self.encode(pixel_values, image_grid_thw)
        self.saved = pixel_values.clone(), image_grid_thw.clone(), result
        return result


def schedule(rows):
    # Only for queued offline workloads. Restore the original order in the public digest.
    return sorted(rows, key=lambda row: row['image_sha256'])


def order_stats(values):
    return dict(total_ms=round(sum(values), 3), p50_ms=round(median(values), 3),
                p95_ms=sorted(values)[(len(values)*95-1)//100])


def main(args):
    import torch
    import transformers
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    rows = read_inputs(args.blind)
    key = file_hash(args.blind/'inputs.jsonl')
    for name, digest in {**ASSETS, 'model.safetensors': WEIGHTS}.items():
        if file_hash(args.model/name) != digest:
            raise ValueError('asset mismatch')
    output = args.out
    output.mkdir(parents=True, exist_ok=False)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation='sdpa', local_files_only=True,
        use_safetensors=True).eval().to('cuda')
    queue = schedule(rows)
    images = len(set(r['image_sha256'] for r in rows))
    summary = dict(revision=REVISION, inputs_sha256=key, images=images, requests=len(rows),
                   device=torch.cuda.get_device_name(), torch=torch.__version__,
                   transformers=transformers.__version__, runner_sha256=file_hash(Path(__file__)),
                   inference_sha256=file_hash(Path(__file__).with_name('j10_host.py')),
                   natural_adjacent=sum(a['image_sha256']==b['image_sha256'] for a,b in zip(rows, rows[1:])),
                   trials=[])
    with torch.inference_mode():
        for row in queue[:3]:
            infer(args.blind, row, processor, model, SYSTEM)
        for idx, use_cache in enumerate((False, True, True, False, False, True)):
            cache = OneImage(model.model.get_image_features)
            hook = patch.object(model.model, 'get_image_features', cache) if use_cache else nullcontext()
            answers, records = {}, []
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            with hook:
                for row in queue:
                    pred, audit = infer(args.blind, row, processor, model, SYSTEM)
                    answers[row['sample_id']] = pred
                    records.append(audit)
            prefix = output / str(idx+1)
            guesses = prefix.with_suffix('.jsonl')
            guesses.write_text(''.join(json.dumps(answers[r['sample_id']])+'\n' for r in rows))
            prefix.with_suffix('.audit.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
            report = dict(cache=use_cache, hits=cache.hits, requests=order_stats([r['request_ms'] for r in records]),
                          peak_allocated_bytes=torch.cuda.max_memory_allocated(), predictions_sha256=file_hash(guesses))
            if use_cache and (cache.calls != len(rows) or cache.hits != len(rows)-images):
                raise RuntimeError('unexpected cache use')
            summary['trials'].append(report)
            print(idx+1, report, flush=True)
            cache.saved = None
    summary['identical'] = len({r['predictions_sha256'] for r in summary['trials']}) == 1
    if file_hash(args.blind/'inputs.jsonl') != key:
        raise RuntimeError('manifest changed')
    (output/'report.json').write_text(json.dumps(summary, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('blind', 'model', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    main(parser.parse_args())
