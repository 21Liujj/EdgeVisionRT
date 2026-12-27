"""Bind frozen J13 detections to six-panel blind inputs, without reading labels."""
import hashlib
import json
from pathlib import Path

import j13_flow as flow
import j13_vlm as pilot
from j10_grounding import parse_json, require


def observe(history, i, tracks):
    require(isinstance(tracks, list) and len(tracks) <= 300, 'TRACKS')
    for track in tracks:
        require(isinstance(track, dict), 'TRACK')
        k, cls, box = (track.get(key) for key in ('track_id', 'class_id', 'box'))
        require(type(k) is int and k > 0 and type(cls) is int and 0 <= cls < len(flow.NAMES),
                'TRACK_ID_CLASS')
        require(isinstance(box, list) and len(box) == 4 and all(type(x) in (int, float) for x in box)
                and 0 <= box[0] < box[2] <= 320 and 0 <= box[1] < box[3] <= 192, 'TRACK_BOX')
        point = (i, round((box[0]+box[2])/2), round((box[1]+box[3])/2))
        t = history.setdefault(k, dict(cls=cls, hits=0, start=point))
        require(t['cls'] == cls and (not t['hits'] or 1 <= i-t['end'][0] <= 3), 'TRACK_CONTINUITY')
        t['hits'] += 1
        t['end'] = point
        require(track.get('confirmed') is (t['hits'] >= 3) and track.get('visible') is True
                and track.get('conflicted') is False, 'TRACK_STATE')


def summarize(history, n):
    # Use only whitelisted COCO names and numbers. No task, IDs or detector text.
    candidates = [(flow.NAMES[t['cls']] not in ('cup', 'bottle'), -t['hits'], k)
                  for k, t in history.items() if t['hits'] >= 3]
    items = []
    for _, _, k in sorted(candidates)[:3]:
        t = history[k]
        a, x, y = t['start']
        b, u, v = t['end']
        items.append(f"{flow.NAMES[t['cls']]} {t['hits']} hits, f{a}({x},{y}) to f{b}({u},{v})")
    hint = (f'Detections may be wrong. {n} frames, zero-based. First and last box centers in 320x192 px. '
            + ('; '.join(items) if items else 'No track seen in at least three frames.') )
    require(len(hint) <= 288, 'HINT_BUDGET')
    return hint.ljust(288), len(items)


class Hints:
    def __init__(self, directory, rows):
        self.directory = directory
        raw = (directory/'summary.json').read_bytes()
        summary = parse_json(raw)
        mapping = (directory/'mapping.json').read_bytes()
        self.hashes = dict(summary=hashlib.sha256(raw).hexdigest(), mapping=hashlib.sha256(mapping).hexdigest())
        require(isinstance(summary, dict) and self.hashes['mapping'] == summary.get('mapping_sha256'),
                'MAPPING_DIGEST')
        clips, samples = flow.index(parse_json(mapping))
        require(len(rows) == len(samples), 'SAMPLE_COUNT')
        seen = set()
        for row in rows:
            pilot.validate(row)
            sid = row['sample_id']
            require(sid in samples and sid not in seen and row['layout'] == 'six', 'SAMPLE_BINDING')
            seen.add(sid)
            meta = clips[samples[sid]]
            require(row['image_sha256'] == meta['image_sha256'] and
                    meta['indices'] == [round(i*(meta['frames']-1)/5) for i in range(6)], 'PANEL_BINDING')

        texts, counts = {}, {}
        frames = boxes = empty = 0
        h = hashlib.sha256()
        with (directory/'tracks.jsonl').open('rb') as f:
            # detect() emits each clip once, in digest order, including empty frames.
            for key, meta in sorted(clips.items()):
                history = {}
                for i in range(meta['frames']):
                    line = f.readline()
                    require(line, 'MISSING_FRAME')
                    h.update(line)
                    frame = parse_json(line)
                    require(isinstance(frame, dict) and frame.get('session') == key
                            and frame.get('size') == [320, 192], 'FRAME_SOURCE')
                    for name, expected in (('generation', 1), ('frame_id', i), ('t_ns', flow.stamp(meta, i))):
                        require(type(frame.get(name)) is int and frame[name] == expected, 'FRAME_TIMELINE')
                    tracks = frame.get('tracks')
                    observe(history, i, tracks)
                    frames += 1
                    boxes += len(tracks)
                    empty += int(not tracks)
                texts[key], counts[key] = summarize(history, meta['frames'])
            require(not f.read(1), 'EXTRA_FRAME')
        self.hashes['tracks'] = h.hexdigest()
        require(h.hexdigest() == summary.get('tracks_sha256'), 'TRACKS_DIGEST')
        for name, value in dict(videos=len(clips), tasks=len(samples), frames=frames,
                                boxes=boxes, empty_frames=empty).items():
            require(type(summary.get(name)) is int and summary[name] == value, 'SUMMARY_COUNTS')
        self.text = {sid: texts[key] for sid, key in samples.items()}
        self.bindings = {}
        for sid, key in samples.items():
            meta = clips[key]
            last = meta['frames']-1
            self.bindings[sid] = dict(session=key, sample_id=sid, last_frame=last,
                                      last_frame_t_ns=flow.stamp(meta, last), tracks_used=counts[key],
                                      image_sha256=meta['image_sha256'], tracks_sha256=h.hexdigest())

    def write(self, out, predictions):
        for name, suffix in (('mapping', '.json'), ('tracks', '.jsonl'), ('summary', '.json')):
            require(flow.digest(self.directory/(name+suffix)) == self.hashes[name], 'DETECTIONS_CHANGED')
        decisions = []
        seen = set()
        for p in predictions:
            sid, value = p['sample_id'], p['prediction']
            require(sid in self.bindings and sid not in seen, 'DECISION_BINDING')
            require(value == 'UNKNOWN' or (type(value) is int and 1 <= value <= 5), 'DECISION_RATING')
            seen.add(sid)
            decisions.append(dict(self.bindings[sid], prediction=value))
        require(seen == self.bindings.keys(), 'MISSING_DECISION')
        path = out/'decisions.jsonl'
        with path.open('x', encoding='utf8') as f:
            for row in decisions:
                print(json.dumps(row), file=f)
        return dict(tracks_sha256=self.hashes['tracks'], mapping_sha256=self.hashes['mapping'],
                    detection_summary_sha256=self.hashes['summary'], hints_sha256=flow.digest(Path(__file__)),
                    decisions_sha256=flow.digest(path),
                    samples_with_tracks=sum(d['tracks_used'] > 0 for d in decisions))
