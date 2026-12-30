"""Offline BF16 reference, one predeclared change per comparison. No labels or hardware IO."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time

from j13_vlm import message, validate, SYSTEM
from j10_grounding import file_hash

REVISION = '89644892e4d85e24eaac8bacfd4f463576704203'
WEIGHTS = '7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0'
ASSETS = {
    "chat_template.json": "6f8a6a55027e3da5160105556cda5dd69f6423f1c32645f6730d32de7773d0c4",
    "config.json": "bec4b3d446efa05807365c9e1cec03ac590836879d02f3a6da879971154bdd3b",
    "generation_config.json": "1e241830b48b397cb0900101421df5450baddc7adf01e5fc86b5615865f3bae4",
    "merges.txt": "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3",
    "preprocessor_config.json": "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516",
    "tokenizer.json": "a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7",
    "tokenizer_config.json": "c2da771801886ad9ae98181793ffd3dfb7f1af30f6f7c6a4e15d7dbba52e2399",
    "video_preprocessor_config.json": "7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"
}
CHECK = (' Inspect the last panel for the specified object and its final relation to the '
         'specified destination. Compare with the earlier panels. If the requested final '
         'state is visible, score 5 even if the gripper is still in view. If the destination '
         'or object differs, do not score 5. Keep the same answer format.')


def read_inputs(folder):
    rows = [json.loads(line) for line in (folder / 'inputs.jsonl').read_bytes().splitlines()]
    if not rows:
        raise ValueError('empty manifest')
    for row in rows:
        validate(row)
        if row['layout'] != 'six':
            raise ValueError('expected six-frame inputs')
    if len({row['sample_id'] for row in rows}) != len(rows):
        raise ValueError('duplicate sample')
    return rows


def decode(raw, eos=True):
    if not eos:
        return 'UNKNOWN', 'invalid'
    token = raw.strip()
    if token in ('1', '2', '3', '4', '5'):
        return int(token), 'rated'
    return 'UNKNOWN', 'abstain' if token == 'UNKNOWN' else 'invalid'


def compact(visual, keep=3968):
    """Slice FC1 rows, bias and FC2 columns together. Mutates only this in-memory model."""
    import torch
    from j10_prune_visual import channels
    if len(visual.blocks) != 24:
        raise ValueError('unexpected vision tower')
    indices = []
    for block in visual.blocks:
        a, b = block.mlp.linear_fc1, block.mlp.linear_fc2
        if a.weight.shape != (4096, 1024) or b.weight.shape != (1024, 4096):
            raise ValueError('unexpected vision MLP')
        ids = channels(*(p.detach().float().cpu().numpy() for p in
                         (a.weight, a.bias, b.weight)), keep)
        indices.append(hashlib.sha256(ids.tobytes()).hexdigest())
        idx = torch.as_tensor(ids, device=a.weight.device, dtype=torch.long)
        for layer, attr, axis in ((a, 'weight', 0), (a, 'bias', 0), (b, 'weight', 1)):
            param = getattr(layer, attr).detach().index_select(axis, idx)
            setattr(layer, attr, torch.nn.Parameter(param, requires_grad=False))
        a.out_features = b.in_features = keep
    return indices


def infer(folder, row, processor, model, system):
    import torch
    from PIL import Image
    start = time.perf_counter()
    msg = message(row, folder, row['sample_id'])['messages'][1]
    chat = [{'role': 'system', 'content': [{'type': 'text', 'text': system}]},
            {'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': msg['text']}]}]
    prompt = processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    with Image.open(msg['image_paths'][0]) as im:
        inputs = processor(text=[prompt], images=[im.convert('RGB')], return_tensors='pt').to('cuda')
    n = inputs.input_ids.shape[1]
    torch.cuda.synchronize()
    begin = time.perf_counter()
    out = model.generate(**inputs, max_new_tokens=16, do_sample=False, use_cache=True)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - begin
    raw = processor.decode(out[0, n:], skip_special_tokens=True)
    eos = out[0, -1].item() in model.generation_config.eos_token_id
    answer, state = decode(raw, eos)
    return dict(sample_id=row['sample_id'], prediction=answer), dict(
        sample_id=row['sample_id'], state=state, raw=raw, eos=eos, input_tokens=n,
        visual_tokens=int((inputs.input_ids == model.config.image_token_id).sum().item()),
        output_tokens=out.shape[1] - n, generation_ms=round(elapsed*1000, 3),
        request_ms=round((time.perf_counter()-start)*1000, 3))


def run(args):
    import torch
    import transformers
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('BF16 CUDA required')
    folder, output = args.blind.resolve(), args.out
    rows = read_inputs(folder)
    if args.limit is not None:
        if not 0 < args.limit <= len(rows):
            raise ValueError('invalid limit')
        rows = rows[:args.limit]
    inputs_hash = file_hash(folder / 'inputs.jsonl')
    if file_hash(args.model / 'model.safetensors') != WEIGHTS:
        raise ValueError('unverified weights')
    for name, sha in ASSETS.items():
        if file_hash(args.model / name) != sha:
            raise ValueError('unverified model asset: ' + name)
    allowed = {*ASSETS, 'README.md', '.gitattributes', 'model.safetensors'}
    if any(p.is_file() and p.name not in allowed for p in args.model.iterdir()):
        raise ValueError('unexpected file in model folder')
    output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation='sdpa', local_files_only=True,
        use_safetensors=True).eval()
    system = SYSTEM + (CHECK if args.variant == 'goal' else '')
    indices = compact(model.model.visual) if args.variant == 'slim' else []
    model.to('cuda')
    torch.cuda.synchronize()
    setup = time.perf_counter() - start
    with torch.inference_mode():
        _, cold = infer(folder, rows[0], processor, model, system)
        torch.cuda.reset_peak_memory_stats()
        records = []
        with (output / 'predictions.jsonl').open('x') as pred, (output / 'audit.jsonl').open('x') as audit:
            for row in rows:
                result, detail = infer(folder, row, processor, model, system)
                records.append(detail)
                print(json.dumps(result), file=pred, flush=True)
                print(json.dumps(detail), file=audit, flush=True)
    if inputs_hash != file_hash(folder / 'inputs.jsonl'):
        raise RuntimeError('input manifest changed')
    stats = {}
    for field in ('generation_ms', 'request_ms', 'visual_tokens', 'output_tokens'):
        values = sorted(r[field] for r in records)
        stats[field] = {'p50': round(statistics.median(values), 3),
                        'p95': values[(len(values)*95-1)//100], 'max': max(values)}
    meta = dict(variant=args.variant, samples=len(rows), device=torch.cuda.get_device_name(),
                torch=torch.__version__, transformers=transformers.__version__,
                revision=REVISION, model_sha256=WEIGHTS, inputs_sha256=inputs_hash,
                runner_sha256=file_hash(Path(__file__)), system_sha256=hashlib.sha256(system.encode()).hexdigest(),
                predictions_sha256=file_hash(output / 'predictions.jsonl'),
                audit_sha256=file_hash(output / 'audit.jsonl'),
                max_new_tokens=16, dtype='bfloat16', attention='sdpa', greedy=True,
                vision_parameters=sum(p.numel() for p in model.model.visual.parameters()),
                kept_channels_sha256=indices, stats=stats, setup_s=round(setup, 3),
                first_unscored_request_ms=cold['request_ms'],
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                invalid=sum(x['state'] == 'invalid' for x in records),
                abstain=sum(x['state'] == 'abstain' for x in records))
    (output / 'run.json').write_text(json.dumps(meta, indent=2)+'\n')
    print(args.variant, len(rows), stats, meta['invalid'], meta['abstain'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('model', 'blind', 'out'):
        cli.add_argument('--'+key, type=Path, required=True)
    cli.add_argument('--limit', type=int)
    cli.add_argument('--variant', choices=('base', 'slim', 'goal'), required=True,
                     help='base is the reference, slim retains 3968 FFN channels, goal changes only the prompt')
    run(cli.parse_args())
