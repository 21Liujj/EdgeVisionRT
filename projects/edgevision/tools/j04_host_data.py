"""Export a small, disjoint RoboInter-DROID test set. Raw files stay out of Git."""
import argparse
import json
from pathlib import Path

import j13_robointer as source
from j13_robointer import check, sha

# episode -> local class, frames, source view, (tar header, bytes, SHA256) per file.
TEST = {
    15: ('cup', 164, '10031_exterior_image_2_left',
          (89294336, 151554, 'f2ff6d11912955a9978f77129c9a3c055ed3474d19bfb3357d15117b39568bc7'),
          (694841344, 188286, 'a5dcd26a79d154b30162ed5ab62d753fd313462b38b8387f305320d8656bace5')),
    286: ('cup', 208, '10159_exterior_image_2_left',
          (135097344, 183800, '036e83ff8bd03a65bf315013b4f2f07cd054a70ebf9b636d0170528ca92c2c97'),
          (697798144, 158709, '274d8da5ecd4e268a956812772b2c881182212598ddaeb7dc16b8fa2d057e29f')),
    352: ('cup', 194, '10193_exterior_image_2_left',
          (32177664, 170303, 'cc332030cc417ae00e2c5a9c5e5ce6179436ad413b723a0126a698bced9f3226'),
          (561324544, 184492, 'bf382d0c2bd846786649c11aba2772c43e401e75da25d14b3258dc29937427b8')),
    361: ('bottle', 240, '10173_exterior_image_2_left',
          (75908096, 202363, '1a65b7950432df2920eea9f6df3ae927057aec9cdbb232ad6e22e2db181ccb54'),
          (696903680, 321690, '8f400c7e7e58082ad6bb4d8d93834d4f132767dba418b3d5adc8c3b699a6da19')),
    480: ('bowl', 226, '10266_exterior_image_1_left',
          (96154624, 196674, '74111d74bc48d1fb515da92435887107836d014d94be5e6c65946c755b64d12f'),
          (556225024, 288442, '365a6c15ddfdb289433e76dca19393e4a76503ed38d5e9f2007d58674f19e116')),
    595: ('bottle', 166, '10320_exterior_image_2_left',
          (20594688, 147640, 'b6ba35c5e23321283e966894447568c4a0fa1a455bcad2327cadf489bdbeccca'),
          (628087808, 193874, 'c67716f441f8d4e0a886734d4062b21672e5a03c54921a54dfc162343482eac5')),
    619: ('bottle', 299, '10316_exterior_image_2_left',
          (104658944, 245850, '936d5e46c6c5f98e41f15df6a63b832e36eba2a263f962c8dae7fc3c651449f4'),
          (671398400, 306199, '0e714d0778d6c5e24429d4957a6a9da1b750ca73fa94b1cb6214a31cc0402ad5')),
    663: ('bottle', 183, '10365_exterior_image_1_left',
          (187083264, 166304, '014392e9c7af75f1aa562f4b34cded142afdeea09c78fd889c3dbe99b75c8c50'),
          (692804096, 151925, 'c417e09deafdeb7590379ad63054654fca0172c6795724644b20209c89c88f76')),
    777: ('bottle', 145, '10436_exterior_image_1_left',
          (223794176, 138343, 'f24ee168526871827450661a2acb0e233f09843d5ea7125f8c3f17ef7d5c8856'),
          (598556672, 102773, '940a1c9639a4f3cd34ffaee85daa80dc90cafde7a2e0aef94a05ced3bfb90de5')),
    880: ('bowl', 326, '10451_exterior_image_2_left',
          (211603968, 260902, 'ab9e508237660fb83e8424662bd1ed15d10f46b5ffd8372c0ae35e92c4462a4e'),
          (737047040, 357394, 'e6b0e4f08b3b6b69aed55f44875a5471041b7121bed5d3229b38490c2f6b7963')),
}
BOX_SHA256 = '37eb0f35c3fd0d453232556a903613b913f2ad2ef037ae665edf2ea285944dcf'


def separate(test):
    all_specs = [*source.EPISODES.values(), *test.values()]
    ids = {s[2].split('_exterior_image_')[0] for s in all_specs}
    hashes = {s[4][2] for s in all_specs}
    check(not (source.EPISODES.keys() & test.keys())
          and len(ids) == len(hashes) == len(all_specs), 'reused source, view, hash or episode')


def verify(episodes, info):
    separate(TEST)
    check(set(episodes) == set(TEST) and info['boxes_sha256'] == BOX_SHA256, 'wrong test set')
    for i, (category, n, view, data, video) in TEST.items():
        e = episodes[i]
        check((e['category'], e['frames'], e['source_view'], e['parquet_sha256'], e['sha256'],
               e['width'], e['height'], e['fps']) ==
              (category, n, view, data[2], video[2], 320, 180, 10), 'test metadata mismatch')


def export(cache, out, fetch=False):
    separate(TEST)
    check('j04_host' not in source.SPLITS, 'split already registered')
    # Register only for this single-process export so all original J13 checks run unchanged.
    source.EPISODES.update(TEST)
    source.SPLITS['j04_host'] = TEST
    try:
        report = source.export(cache, out, fetch=fetch, split='j04_host')
    finally:
        del source.SPLITS['j04_host']
        for key in TEST:
            del source.EPISODES[key]
    report['scope'] = ('J04 local holdout. Category from task and subtask text. One Primary '
                       'target box per frame, no exhaustive negatives or visibility ground truth.')
    verify({e['episode_id']: e for e in report['episodes']}, report)
    (out/'meta.json').write_bytes((json.dumps(report, indent=2)+'\n').encode())
    blind = out/'blind'
    blind.mkdir()
    for e in report['episodes']:
        data = (out/e['video']).read_bytes()
        check(sha(data) == e['sha256'], 'changed MP4')
        with (blind/(e['sha256']+'.mp4')).open('xb') as f:
            f.write(data)
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--fetch', action='store_true', help='request the pinned byte ranges only')
    output = export(**vars(p.parse_args()))
    print(output['frames'], output['boxes_sha256'])
