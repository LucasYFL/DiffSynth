#!/usr/bin/env python3
# Build and verify the frozen FineBio Wan 2.2 base/epoch comparison.

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
REFERENCE = Path('/workspace/yifu/code/LTX-2/outputs/finebio_atomic_phase_16fps_base_vs_lora')
BASE = REPO / 'outputs/finebio_atomic_phase_16fps_wan22_base_512x384'
EPOCH1 = REPO / 'outputs/finebio_atomic_phase_16fps_wan22_lora_512x384'
EPOCH2 = REPO / 'outputs/finebio_atomic_phase_16fps_wan22_lora_epoch2_512x384'
DEFAULT_OUTPUT = REPO / 'outputs/finebio_atomic_phase_16fps_wan22_base_vs_lora_epoch1_vs_epoch2_512x384'
TRAIN_ROOT = REPO / 'models/train/finebio_atomic_phase_wan22_i2v_a14b_r128_512x384_16fps_gbs5'
WIDTH, HEIGHT, FPS, EXPECTED = 512, 384, 16.0, 20
CHECKPOINTS = {
    'epoch1': {
        'high_noise': str(TRAIN_ROOT / 'high_noise/step-1170.safetensors'),
        'low_noise': str(TRAIN_ROOT / 'low_noise/step-1170.safetensors'),
        'high_sha256': '29d6fa687c08cbf04bdee5c0fc92c54f5707baadc76276586a977696146efc4f',
        'low_sha256': 'f72489cd842c476f9f55704f12d02e7e7ec7bfdd5b6bc7f8093cedc3a38dd220',
    },
    'epoch2': {
        'high_noise': str(TRAIN_ROOT / 'high_noise/step-2340.safetensors'),
        'low_noise': str(TRAIN_ROOT / 'low_noise/step-2340.safetensors'),
        'high_sha256': 'd0fe3d8994a378cba4fc13e5ffd2be15ee9593d694dd2f91091012d0ab6ca153',
        'low_sha256': '3f9357a58312cc2bdebbbee0a84d7d289e23f6b38bbd04c8acfc39130e992766',
    },
}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def verified_rows(root: Path, count_key: str) -> list[dict[str, Any]]:
    report = read_json(root / 'verification.json')
    if report.get('complete') is not True or report.get('errors') or int(report.get(count_key, 0)) != EXPECTED:
        raise ValueError(f'Unverified source: {root}')
    return read_json(root / 'manifest.json')


def frozen_rows() -> list[dict[str, Any]]:
    report = read_json(REFERENCE / 'verification.json')
    if report.get('complete') is not True or report.get('errors'):
        raise ValueError('Frozen reference is not verified')
    refs = read_json(REFERENCE / 'manifest.json')
    maps = {
        'base': {row['clip_id']: row for row in verified_rows(BASE, 'wan_base_videos')},
        'epoch1': {row['clip_id']: row for row in verified_rows(EPOCH1, 'wan_lora_videos')},
        'epoch2': {row['clip_id']: row for row in verified_rows(EPOCH2, 'wan_lora_videos')},
    }
    ids = {row['clip_id'] for row in refs}
    if len(refs) != EXPECTED or any(set(rows) != ids for rows in maps.values()):
        raise ValueError('Comparison manifests do not contain identical frozen sample IDs')
    identity = ('split', 'sample_id', 'clip_id', 'seed', 'prompt', 'prompt_sha256')
    result = []
    for ref in refs:
        clip = ref['clip_id']
        if ref['prompt_sha256'] != hashlib.sha256(ref['prompt'].encode()).hexdigest():
            raise ValueError(f'{clip}: prompt hash drift')
        for label, rows in maps.items():
            row = rows[clip]
            for field in identity:
                if row[field] != ref[field]:
                    raise ValueError(f'{clip}: {label} identity mismatch in {field}')
            if (int(row['wan_num_frames']) != int(ref['num_frames']) or
                    int(row['wan_width']) != WIDTH or int(row['wan_height']) != HEIGHT or
                    abs(float(row['wan_fps']) - FPS) > 0.01):
                raise ValueError(f'{clip}: {label} shape/time mismatch')
        item = dict(ref)
        item.update({
            'original_video': ref['ground_truth'],
            'base_wan_video': maps['base'][clip]['wan_video'],
            'epoch1_wan_video': maps['epoch1'][clip]['wan_video'],
            'epoch2_wan_video': maps['epoch2'][clip]['wan_video'],
        })
        result.append(item)
    return result


def assets(output: Path, row: dict[str, Any]) -> dict[str, Path]:
    root = output / 'assets' / row['split'] / f"{int(row['ordinal']):03d}_{row['clip_id']}"
    return {
        'input': root / 'input.jpg',
        'original': root / 'original.mp4',
        'base': root / 'base_wan22.mp4',
        'epoch1': root / 'lora_epoch1_step1170.mp4',
        'epoch2': root / 'lora_epoch2_step2340.mp4',
    }


def link(destination: Path, source: Path) -> None:
    if not source.is_file():
        raise FileNotFoundError(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink() or destination.exists():
        if destination.resolve() == source.resolve():
            return
        destination.unlink()
    destination.symlink_to(os.path.relpath(source, destination.parent))


def link_assets(output: Path, rows: list[dict[str, Any]]) -> None:
    for row in rows:
        paths = assets(output, row)
        sources = {
            'input': Path(row['input_image']),
            'original': Path(row['original_video']),
            'base': Path(row['base_wan_video']),
            'epoch1': Path(row['epoch1_wan_video']),
            'epoch2': Path(row['epoch2_wan_video']),
        }
        for key in paths:
            link(paths[key], sources[key])


def video_cell(page: Path, path: Path, label: str, css: str) -> str:
    src = html.escape(os.path.relpath(path, page.parent), quote=True)
    return (f'<figure class="{css}"><figcaption>{html.escape(label)}</figcaption>'
            f'<video controls muted loop playsinline preload="metadata"><source src="{src}" type="video/mp4"></video></figure>')


def write_html(output: Path, rows: list[dict[str, Any]]) -> None:
    page = output / 'index.html'
    sections = []
    for split in ('train', 'test'):
        cards = []
        for row in (item for item in rows if item['split'] == split):
            media = assets(output, row)
            grid = ''.join((
                video_cell(page, media['original'], 'Original clip', 'original'),
                video_cell(page, media['base'], 'Base Wan 2.2', 'base'),
                video_cell(page, media['epoch1'], 'LoRA · 1 epoch · step 1,170', 'epoch1'),
                video_cell(page, media['epoch2'], 'LoRA · 2 epochs · step 2,340', 'epoch2'),
            ))
            image = html.escape(os.path.relpath(media['input'], page.parent), quote=True)
            prompt = html.escape(row['prompt'])
            cards.append(f'''<article class="sample"><header><h3>{html.escape(row['clip_id'])}</h3>
<dl><dt>source</dt><dd>{html.escape(row['source_video_id'])}</dd><dt>seed</dt><dd>{row['seed']}</dd>
<dt>shape</dt><dd>{WIDTH}×{HEIGHT} · {row['num_frames']}f @ {FPS:g}fps</dd><dt>protocol</dt><dd>{html.escape(row['protocol_title'])}</dd>
<dt>step</dt><dd>{row['step_order']}/{row['total_steps']}</dd><dt>phase</dt><dd>{row['phase_index']}/{row['phase_count']}</dd></dl></header>
<div class="grid">{grid}</div><details><summary>Conditioning frame and exact shared prompt</summary>
<img class="conditioning" src="{image}"><p><strong>{row['atomic_actions']} atomic annotations · {row['prompt_words']} words</strong></p><pre>{prompt}</pre></details></article>''')
        sections.append(f'<section id="{split}"><h2>{split.title()} · {len(cards)} samples</h2>{"".join(cards)}</section>')
    document = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>FineBio Wan 2.2 · base vs LoRA epochs</title><style>
:root{{--ink:#172019;--muted:#637068;--line:#d7ddd8;--paper:#fff;--wash:#f2f5f1;--original:#ececec;--base:#dbeaf5;--epoch1:#deeddf;--epoch2:#eadcf5}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--wash);color:var(--ink);font-family:Inter,ui-sans-serif,system-ui,sans-serif}}main{{width:min(2200px,calc(100% - 28px));margin:24px auto 50px}}
.notice{{background:#eef7ff;border:1px solid #a9cce4;border-radius:10px;line-height:1.5;padding:12px;max-width:1750px}}nav{{display:flex;gap:10px;margin:16px 0}}nav a{{background:#fff;border:1px solid var(--line);border-radius:999px;color:var(--ink);padding:7px 13px;text-decoration:none}}
.sample{{background:var(--paper);border:1px solid var(--line);border-radius:12px;padding:14px;margin:17px 0;box-shadow:0 3px 14px #19251c0c}}header{{display:flex;align-items:baseline;justify-content:space-between;gap:12px;flex-wrap:wrap}}h3{{font-size:16px;margin:0}}
dl{{display:grid;grid-template-columns:repeat(3,auto auto);gap:4px 8px;font-size:12px;margin:0}}dt{{color:var(--muted)}}dd{{font-weight:700;margin:0}}.grid{{display:grid;grid-template-columns:repeat(4,minmax(250px,1fr));gap:10px;margin-top:12px}}
figure{{background:#101310;border:1px solid var(--line);border-radius:8px;overflow:hidden;margin:0}}figcaption{{font-size:12px;font-weight:750;padding:8px 9px}}.original figcaption{{background:var(--original)}}.base figcaption{{background:var(--base)}}.epoch1 figcaption{{background:var(--epoch1)}}.epoch2 figcaption{{background:var(--epoch2)}}
video{{aspect-ratio:4/3;background:#0d100e;display:block;object-fit:contain;width:100%}}details{{margin-top:12px}}summary{{cursor:pointer;font-weight:700}}.conditioning{{background:#111;display:block;margin-top:10px;max-height:240px;max-width:320px;object-fit:contain}}pre{{background:#edf1ec;border-radius:7px;line-height:1.45;padding:11px;white-space:pre-wrap}}
@media(max-width:1100px){{.grid{{grid-template-columns:repeat(2,minmax(250px,1fr))}}}}@media(max-width:650px){{.grid{{grid-template-columns:1fr}}dl{{grid-template-columns:auto 1fr}}}}</style></head>
<body><main><h1>FineBio Wan 2.2: base vs LoRA epochs 1 and 2</h1><p class="notice"><strong>Frozen 20-sample comparison: 10 train and 10 held out.</strong> All columns use the same clip identity, hierarchical atomic-phase prompt, frame-zero image, seed, 512×384 resolution, source frame count, 16-fps playback, negative prompt, and 50-step two-expert schedule. The only model difference is no LoRA, epoch-1 high/low LoRAs at step 1,170, or epoch-2 high/low LoRAs at step 2,340.</p>
<nav><a href="#train">Train</a><a href="#test">Test</a></nav>{''.join(sections)}</main></body></html>'''
    page.write_text(document, encoding='utf-8')


def probe(path: Path) -> dict[str, Any]:
    command = ['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0', '-show_entries',
               'stream=codec_name,codec_tag_string,pix_fmt,width,height,r_frame_rate,nb_frames,nb_read_frames',
               '-of', 'json', str(path)]
    stream = json.loads(subprocess.check_output(command, text=True))['streams'][0]
    return {'codec': stream.get('codec_name'), 'tag': stream.get('codec_tag_string'), 'pix_fmt': stream.get('pix_fmt'),
            'width': int(stream['width']), 'height': int(stream['height']),
            'frames': int(stream.get('nb_read_frames') or stream.get('nb_frames')),
            'fps': float(Fraction(stream['r_frame_rate']))}


def verify(output: Path, rows: list[dict[str, Any]]) -> None:
    errors = []
    report = {'complete': False, 'samples': {s: sum(r['split'] == s for r in rows) for s in ('train', 'test')},
              'videos': {k: 0 for k in ('original', 'base', 'epoch1', 'epoch2')}}
    if len(rows) != EXPECTED or len({row['clip_id'] for row in rows}) != EXPECTED:
        errors.append('invalid manifest size or duplicate IDs')
    for row in rows:
        expected = {'codec': 'h264', 'tag': 'avc1', 'pix_fmt': 'yuv420p', 'width': WIDTH, 'height': HEIGHT,
                    'frames': int(row['num_frames']), 'fps': FPS}
        for label in report['videos']:
            path = assets(output, row)[label]
            if not path.is_file():
                errors.append(f"{row['clip_id']}: missing {label}")
                continue
            actual = probe(path)
            mismatch = [key for key in ('codec', 'tag', 'pix_fmt', 'width', 'height', 'frames') if actual[key] != expected[key]]
            if abs(actual['fps'] - expected['fps']) > 0.01:
                mismatch.append('fps')
            if mismatch:
                errors.append(f"{row['clip_id']} {label}: {mismatch}; actual={actual}")
            else:
                report['videos'][label] += 1
    report['errors'] = errors
    report['complete'] = not errors
    write_json(output / 'verification.json', report)
    if errors:
        raise ValueError('; '.join(errors))
    print(json.dumps(report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    rows = frozen_rows()
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'manifest.json', rows)
    write_json(output / 'generation_config.json', {
        'samples': {'train': 10, 'test': 10}, 'columns': ['original', 'base', 'lora_epoch1', 'lora_epoch2'],
        'checkpoints': CHECKPOINTS, 'lora_strength': 1.0,
        'controlled': ['sample', 'prompt', 'conditioning frame', 'seed', 'resolution', 'frame count', 'fps', 'schedule'],
    })
    link_assets(output, rows)
    write_html(output, rows)
    verify(output, rows)
    print(f'Wrote {output / "index.html"}')


if __name__ == '__main__':
    main()
