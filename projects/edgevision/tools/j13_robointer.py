"""Export pinned RoboInter-DROID primary-camera episodes (PyAV, PyArrow).

Use --cache DIR --out NEW_DIR [--fetch] [--split pilot|confirm]. Fetch reads only the pinned members
of the uncompressed chunk archives. By default no network is used. Keep the
media, parquet and derived annotations out of Git. See the dataset terms below.

Five development episodes and nine separately frozen confirmation episodes
from chunk 000. Confirmation uses three source trajectories per class and
excludes other views of development trajectories. This is a local split,
not the upstream validation list. No model result used for selection.
Each clip features a single manipulated target class: a moving cup,
bottle or bowl with Primary boxes throughout. Class mapping is local, based
on the instruction and visual spot checks. These labels do not establish
visibility, release, identity across occlusion or exhaustive scene truth.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import tarfile
from urllib.request import Request, urlopen


REPO = 'https://huggingface.co/datasets/InternRobotics/RoboInter-Data'
REV = '0208b79c34eca4d214cdb5d07f5ae0f7cc634340'
PREFIX = 'Annotation_with_action_lerobotv21/lerobot_droid_anno'
SIZES = {'data': 240680960, 'videos': 846028800}
CLASSES = {'bottle': 39, 'cup': 41, 'bowl': 45}  # YOLO zero-based indices.
# episode -> class, length, DROID view, parquet and MP4 (tar header, length, SHA-256).
PILOT = {
    273: ('cup', 157, '10140_exterior_image_2_left',
          (27881472, 145050, 'f2a12d62ec73c6228fd1ff4b6e7f46b56d663bad8157d71de767904656395abe'),
          (597075456, 156500, 'b12243da5cf5cb5ee9215e6e164532d5461eece51e09ca3429b745718b1b5b8a')),
    311: ('cup', 387, '10161_exterior_image_1_left',
          (179912704, 304713, 'ea42785b66334b15fd55a4db98c7a582365e4a0b5d466207bf6c87f59480d3b2'),
          (661401088, 224216, '50c1b50c1765742a1d48b990f937a09dd144ed71fa24bcd256d8509595556e67')),
    391: ('cup', 156, '10201_exterior_image_1_left',
          (180218368, 144542, '271ddb18d0fc0cb82af38949c92c18b0d0697729417f17132539fff28c0d9d38'),
          (656640000, 104767, 'dd9858e4ce7bf3a6143c0ededab0b7db38f68376667072fc53301ff75d99dc53')),
    675: ('bottle', 242, '10343_exterior_image_2_left',
          (37983744, 205671, 'ab1b79dcbafc0b4088c64b572a0067c164eb649d0aff402294e13100077504f7'),
          (550681088, 235704, 'ce252cf763cf40e157d085988482f22b5b075b5b6946db8a3243a18e40791bcb')),
    775: ('bowl', 145, '10431_exterior_image_2_left',
          (184541696, 138514, '4b8cdec222df52a437d7d546c8eb22c4031a8ccde3104a9990aada013b577866'),
          (630244864, 121290, '88ec8ac086f307f8e62706e1bf48ec7d14ee686f5c8e74e2d2c6fb771be6add7')),
}


CONFIRM = {
    1: ('bowl', 104, '10010_exterior_image_2_left',
          (24403968, 111930, 'caff8b440ed0264e3d07d9f7e97d39dcfa0484a951945206911cdbc7ad4d40ca'),
          (688906752, 154950, '71f33e48afb2fdff45d3472ce55b10ba5ef00ed4cdf0aab5569ab94ab4669528')),
    29: ('bottle', 232, '10013_exterior_image_1_left',
          (129733632, 198104, 'd5e5e42eba3bb2d35ed400997ca790c452d9cef4ad9490589031f6a0c23213b9'),
          (689326592, 146967, '6e813b0227b639a4d71a8143289bab8e1cadebea6fa320626b25bbfbc00de1ee')),
    42: ('cup', 312, '10033_exterior_image_1_left',
          (111725568, 253859, '0326abc5b1d0ff72111350da27ace49135d90d17895e73d634ac2b6a5d2b3c6b'),
          (630599168, 269761, '5e16d45506dd4518167ccad85bb246ceb5899645d7f82f13db0bfc023365933d')),
    101: ('bottle', 242, '10048_exterior_image_1_left',
          (134790656, 205696, 'b865f5c07c33942c4e2881b9b9a37e324c8bf47652c2c51a169b2c30b2096724'),
          (637391360, 292647, '25914af7c60b3fb2f743155d54659eb976185b6382b2b3dc061f9e9155ee79a5')),
    110: ('bowl', 278, '10060_exterior_image_1_left',
          (197705728, 232070, '221684862013b4924a48c54a42a6596722aac6e49d0c06fe6b606318f43f703e'),
          (627380224, 313550, '1f13e750ac406f963f200e3f661f189f41d83dd6275bafa41b9ff2de522f949a')),
    130: ('bowl', 86, '10070_exterior_image_2_left',
          (154442240, 98870, 'b3dff63444c5b526c118dd7a78909b187fcc37877824db1300b7d0213ef04381'),
          (560533504, 104223, '9343be5cad1b9dc21edab34c3f3e9c6766ee87cf18e289b111db501d075b3cf2')),
    240: ('bottle', 269, '10103_exterior_image_2_left',
          (199030272, 221662, '65031743feb48daa22a3ee4c97bf94562571c8ae61f08b7853704139930c22ea'),
          (652810752, 285299, 'e9c2f56bf4cbc5cf4231f94d7848357fd0e44e133ea09f361289027773e0aef4')),
    245: ('cup', 304, '10129_exterior_image_2_left',
          (82578944, 251879, '302cf9f2f2c635a36011eb5154c778140c69abf11a212944bea3e30e265659ec'),
          (753123840, 434016, 'c294f904f3d8bdd7570d8f3e5e4df896702ea5fce82f8162a21650bbf4fe7c6b')),
    462: ('cup', 155, '10261_exterior_image_2_left',
          (139181056, 146749, 'ea93b06ddaf8052d6391a8577106e1dc3440e564b51e1e2311b7be6dd469bbd4'),
          (623087616, 218714, '239129a7a6241686b3cf25ce928f6582f82020b25ef63fa81a21e2657d69d73c')),
}
SPLITS = {'pilot': PILOT, 'confirm': CONFIRM}
EPISODES = {**PILOT, **CONFIRM}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def validate_splits():
    rows = [spec for group in SPLITS.values() for spec in group.values()]
    sources = {view.split('_exterior_image_')[0] for _, _, view, _, _ in rows}
    hashes = {video[2] for _, _, _, _, video in rows}
    check(len(rows) == len(EPISODES) == len(sources) == len(hashes), 'duplicate episode, view or video')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fetch_member(kind, name, offset, size):
    url = f'{REPO}/resolve/{REV}/{PREFIX}/{kind}/chunk-000.tar'
    end = offset + 512 + size - 1
    req = Request(url, headers={'Range': f'bytes={offset}-{end}', 'Accept-Encoding': 'identity'})
    with urlopen(req, timeout=40) as response:
        expected = f'bytes {offset}-{end}/{SIZES[kind]}'
        check(response.status == 206 and response.getheader('Content-Range') == expected, 'bad byte range')
        entry = tarfile.TarInfo.frombuf(response.read(512), 'utf8', 'strict')
        check(entry.isfile() and entry.name == name and entry.size == size, 'wrong tar member')
        return response.read(size+1)


def member(cache, episode, kind, spec, fetch):
    offset, size, expected = spec
    folder, ext = ('observation.images.primary/', 'mp4') if kind == 'videos' else ('', 'parquet')
    path = cache/f'{episode:06d}.{ext}'
    if not path.exists() and fetch:
        data = fetch_member(kind, f'chunk-000/{folder}episode_{path.name}', offset, size)
        check(len(data) == size and sha(data) == expected, 'download digest mismatch')
        with path.open('xb') as f:
            f.write(data)
    check(path.stat().st_size == size and sha(path.read_bytes()) == expected, 'cache digest mismatch')
    return path


def annotation(episode, i, row, pts):
    category, _, view, _, _ = EPISODES[episode]
    check(row['episode_name'] == view and type(row['episode_index']) is int and row['episode_index'] == episode
          and type(row['frame_index']) is int and row['frame_index'] == i, 'annotation identity')
    check(type(row['timestamp']) in (int, float) and pts == i*100000000
          and abs(row['timestamp'] - pts/1e9) < 1e-5, 'timestamp mismatch')
    # The frozen parquet values are [320, 180]. Coordinates align directly
    # with the primary video (spot-checked overlays), no axis swap or scaling.
    check(json.loads(row['annotation.origin_shape']) == [320, 180], 'coordinate space')
    quality = row['Q_annotation.object_box']
    check(quality == 'Primary', 'missing or non-primary box')
    (x, y), (u, v) = json.loads(row['annotation.object_box'])
    box = [x, y, u, v]
    check(all(type(a) in (float, int) and math.isfinite(a) for a in box)
          and 0 <= x < u <= 320 and 0 <= y < v <= 180, 'invalid target box')
    phase = row['annotation.primitive_skill']
    check(isinstance(phase, str) and phase.strip(), 'missing phase')
    return dict(episode_id=episode, frame_id=i, t_ns=pts, category=category,
                class_id=CLASSES[category], box=box, quality=quality, phase=phase)


def read_episode(cache, episode, fetch):
    import av
    import pyarrow.parquet as pq

    category, n, view, data, video = EPISODES[episode]
    parquet = member(cache, episode, 'data', data, fetch)
    mp4 = member(cache, episode, 'videos', video, fetch)
    columns = ['episode_index', 'episode_name', 'frame_index', 'timestamp', 'annotation.origin_shape',
               'annotation.object_box', 'Q_annotation.object_box', 'annotation.primitive_skill']
    rows = pq.ParquetFile(parquet).read(columns=columns).to_pylist()
    check(len(rows) == n, 'wrong annotation count')
    labels = []
    with av.open(str(mp4)) as container:
        stream, = container.streams.video
        check(stream.average_rate == 10, 'unexpected fps')
        for i, frame in enumerate(container.decode(video=0)):
            check(i < n and (frame.width, frame.height) == (320, 180)
                  and frame.pts is not None and not frame.is_corrupt, 'unexpected frame')
            pts = round(frame.pts*frame.time_base*1000000000)
            labels.append(annotation(episode, i, rows[i], pts))
    check(len(labels) == n, 'short video')
    meta = dict(episode_id=episode, source_view=view, category=category, class_id=CLASSES[category],
                video='videos/'+mp4.name, width=320, height=180, frames=n, fps=10,
                sha256=video[2], parquet_sha256=data[2])
    return meta, labels, mp4


def export(cache, out, fetch=False, episodes=None, split='pilot'):
    validate_splits()
    group = SPLITS[split]
    selected = list(group) if episodes is None else episodes
    check(selected and all(type(i) is int for i in selected)
          and len(set(selected)) == len(selected) and set(selected) <= group.keys(),
          'unknown, empty or duplicate selection')
    if out.exists():
        raise FileExistsError(out)
    if fetch:
        cache.mkdir(parents=True, exist_ok=True)
    batch = [read_episode(cache, i, fetch) for i in selected]
    (out/'videos').mkdir(parents=True)
    payload = b''
    for episode, rows, mp4 in batch:
        video = mp4.read_bytes()
        check(sha(video) == episode['sha256'], 'source changed')
        (out/episode['video']).write_bytes(video)
        payload += ''.join(json.dumps(row, allow_nan=False)+'\n' for row in rows).encode()
    (out/'boxes.jsonl').write_bytes(payload)
    report = dict(dataset=REPO, revision=REV, source=PREFIX, camera='observation.images.primary',
                  terms=[f'{REPO}/raw/{REV}/README.md', REPO+'#license',
                         'https://creativecommons.org/licenses/by-nc-sa/4.0/', 'https://droid-dataset.github.io/'],
                  scope='Manipulated target only. Primary is upstream quality, not a visibility label. '
                        'COCO class mapping by local review. Development pilot, no held-out claim.',
                  bbox='xyxy pixels, top-left origin', labels='boxes.jsonl', boxes_sha256=sha(payload),
                  frames=sum(m['frames'] for m, _, _ in batch), episodes=[m for m, _, _ in batch])
    if split == 'confirm':
        report['scope'] = ('Manipulated target only. Primary is upstream quality, not a visibility label. '
                           'Local class mapping. Frozen disjoint source trajectories for confirmation. '
                           'Not an official validation split.')
    (out/'meta.json').write_bytes((json.dumps(report, indent=2)+'\n').encode())
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--fetch', action='store_true', help='fetch missing members over HTTPS')
    parser.add_argument('--split', choices=list(SPLITS), default='pilot')
    parser.add_argument('--episodes', nargs='+', type=int, choices=list(EPISODES))
    args = parser.parse_args()
    result = export(args.cache, args.out, args.fetch, args.episodes, args.split)
    print('episodes', len(result['episodes']), 'frames', result['frames'], 'labels', result['boxes_sha256'])
