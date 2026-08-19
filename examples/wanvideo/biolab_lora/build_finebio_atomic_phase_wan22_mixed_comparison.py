#!/usr/bin/env python3
"""Build and verify the frozen five-column FineBio Wan mixed-expert comparison."""

from __future__ import annotations

import html
import json
import os
from pathlib import Path
from typing import Any

import build_finebio_atomic_phase_wan22_epoch_comparison as epoch

REPO = Path(__file__).resolve().parents[3]
FOUR_WAY = REPO / 'outputs/finebio_atomic_phase_16fps_wan22_base_vs_lora_epoch1_vs_epoch2_512x384'
MIXED = REPO / 'outputs/finebio_atomic_phase_16fps_wan22_lora_high2000_low1170_512x384'
OUTPUT = REPO / 'outputs/finebio_atomic_phase_16fps_wan22_base_vs_lora_epoch1_vs_epoch2_vs_high2000_low1170_512x384'
EXPECTED, WIDTH, HEIGHT, FPS = 20, 512, 384, 16.0


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def frozen_rows() -> list[dict[str, Any]]:
    for root in (FOUR_WAY, MIXED):
        report = read_json(root / 'verification.json')
        if report.get('complete') is not True or report.get('errors'):
            raise ValueError(f'Unverified source: {root}')
    source = read_json(FOUR_WAY / 'manifest.json')
    mixed = {row['clip_id']: row for row in read_json(MIXED / 'manifest.json')}
    if len(source) != EXPECTED or set(mixed) != {row['clip_id'] for row in source}:
        raise ValueError('Frozen sample IDs differ between sources')
    identity = ('split', 'sample_id', 'clip_id', 'seed', 'prompt', 'prompt_sha256')
    result = []
    for row in source:
        candidate = mixed[row['clip_id']]
        for field in identity:
            if row[field] != candidate[field]:
                raise ValueError(f"{row['clip_id']}: identity mismatch in {field}")
        if (int(candidate['wan_num_frames']) != int(row['num_frames']) or
                int(candidate['wan_width']) != WIDTH or int(candidate['wan_height']) != HEIGHT or
                abs(float(candidate['wan_fps']) - FPS) > 0.01):
            raise ValueError(f"{row['clip_id']}: mixed shape/time mismatch")
        item = dict(row)
        item['mixed_wan_video'] = candidate['wan_video']
        result.append(item)
    return result


def assets(output: Path, row: dict[str, Any]) -> dict[str, Path]:
    root = output / 'assets' / row['split'] / f"{int(row['ordinal']):03d}_{row['clip_id']}"
    return {
        'input': root / 'input.jpg', 'original': root / 'original.mp4',
        'base': root / 'base_wan22.mp4', 'epoch1': root / 'lora_epoch1_step1170.mp4',
        'epoch2': root / 'lora_epoch2_step2340.mp4',
        'mixed': root / 'lora_high_step2000_low_step1170.mp4',
    }


def link_assets(output: Path, rows: list[dict[str, Any]]) -> None:
    for row in rows:
        sources = {
            'input': Path(row['input_image']), 'original': Path(row['original_video']),
            'base': Path(row['base_wan_video']), 'epoch1': Path(row['epoch1_wan_video']),
            'epoch2': Path(row['epoch2_wan_video']), 'mixed': Path(row['mixed_wan_video']),
        }
        for key, destination in assets(output, row).items():
            epoch.link(destination, sources[key])


def cell(page: Path, path: Path, label: str, css: str) -> str:
    source = html.escape(os.path.relpath(path, page.parent), quote=True)
    return (f'<figure class="{css}"><figcaption>{html.escape(label)}</figcaption>'
            f'<video controls muted loop playsinline preload="metadata">'
            f'<source src="{source}" type="video/mp4"></video></figure>')


def write_html(output: Path, rows: list[dict[str, Any]]) -> None:
    page = output / 'index.html'
    sections = []
    for split in ('train', 'test'):
        cards = []
        for row in (item for item in rows if item['split'] == split):
            media = assets(output, row)
            grid = ''.join((
                cell(page, media['original'], 'Original clip', 'original'),
                cell(page, media['base'], 'Base Wan 2.2', 'base'),
                cell(page, media['epoch1'], 'LoRA · epoch 1 · high/low step 1,170', 'epoch1'),
                cell(page, media['epoch2'], 'LoRA · epoch 2 · high/low step 2,340', 'epoch2'),
                cell(page, media['mixed'], 'LoRA · high step 2,000 + low step 1,170', 'mixed'),
            ))
            image = html.escape(os.path.relpath(media['input'], page.parent), quote=True)
            cards.append(f'''<article><header><h3>{html.escape(row['clip_id'])}</h3><dl>
<dt>source</dt><dd>{html.escape(row['source_video_id'])}</dd><dt>seed</dt><dd>{row['seed']}</dd>
<dt>shape</dt><dd>{WIDTH}×{HEIGHT} · {row['num_frames']}f @ {FPS:g}fps</dd>
<dt>protocol</dt><dd>{html.escape(row['protocol_title'])}</dd><dt>step</dt><dd>{row['step_order']}/{row['total_steps']}</dd>
<dt>phase</dt><dd>{row['phase_index']}/{row['phase_count']}</dd></dl></header><div class="grid">{grid}</div>
<details><summary>Conditioning frame and exact shared prompt</summary><img src="{image}">
<p><strong>{row['atomic_actions']} atomic annotations · {row['prompt_words']} words</strong></p>
<pre>{html.escape(row['prompt'])}</pre></details></article>''')
        sections.append(f'<section id="{split}"><h2>{split.title()} · {len(cards)} samples</h2>{"".join(cards)}</section>')
    document = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>FineBio Wan 2.2 · mixed experts</title><style>
:root{{--ink:#172019;--muted:#637068;--line:#d7ddd8;--paper:#fff;--wash:#f2f5f1;--original:#ececec;--base:#dbeaf5;--epoch1:#deeddf;--epoch2:#eadcf5;--mixed:#f7e4bd}}*{{box-sizing:border-box}}body{{margin:0;background:var(--wash);color:var(--ink);font-family:Inter,ui-sans-serif,system-ui,sans-serif}}main{{width:min(2500px,calc(100% - 28px));margin:24px auto 50px}}.notice{{background:#eef7ff;border:1px solid #a9cce4;border-radius:10px;line-height:1.5;padding:12px;max-width:1900px}}nav{{display:flex;gap:10px;margin:16px 0}}nav a{{background:#fff;border:1px solid var(--line);border-radius:999px;color:var(--ink);padding:7px 13px;text-decoration:none}}article{{background:var(--paper);border:1px solid var(--line);border-radius:12px;padding:14px;margin:17px 0;box-shadow:0 3px 14px #19251c0c}}header{{display:flex;align-items:baseline;justify-content:space-between;gap:12px;flex-wrap:wrap}}h3{{font-size:16px;margin:0}}dl{{display:grid;grid-template-columns:repeat(3,auto auto);gap:4px 8px;font-size:12px;margin:0}}dt{{color:var(--muted)}}dd{{font-weight:700;margin:0}}.grid{{display:grid;grid-template-columns:repeat(5,minmax(230px,1fr));gap:10px;margin-top:12px}}figure{{background:#101310;border:1px solid var(--line);border-radius:8px;overflow:hidden;margin:0}}figcaption{{font-size:12px;font-weight:750;padding:8px 9px;min-height:47px}}.original figcaption{{background:var(--original)}}.base figcaption{{background:var(--base)}}.epoch1 figcaption{{background:var(--epoch1)}}.epoch2 figcaption{{background:var(--epoch2)}}.mixed figcaption{{background:var(--mixed)}}video{{aspect-ratio:4/3;background:#0d100e;display:block;object-fit:contain;width:100%}}details{{margin-top:12px}}summary{{cursor:pointer;font-weight:700}}details img{{background:#111;display:block;margin-top:10px;max-height:240px;max-width:320px;object-fit:contain}}pre{{background:#edf1ec;border-radius:7px;line-height:1.45;padding:11px;white-space:pre-wrap}}@media(max-width:1500px){{.grid{{grid-template-columns:repeat(3,minmax(250px,1fr))}}}}@media(max-width:1000px){{.grid{{grid-template-columns:repeat(2,minmax(250px,1fr))}}}}@media(max-width:650px){{.grid{{grid-template-columns:1fr}}dl{{grid-template-columns:auto 1fr}}}}</style></head>
<body><main><h1>FineBio Wan 2.2: mixed expert checkpoint comparison</h1><p class="notice"><strong>Frozen 20-sample comparison: 10 train and 10 held out.</strong> All five columns use the identical hierarchical atomic-phase prompt, frame-zero image, seed, 512×384 resolution, source frame count, 16-fps playback, negative prompt, and 50-step schedule. The new mixed column pairs high-noise step 2,000 with low-noise step 1,170.</p><nav><a href="#train">Train</a><a href="#test">Test</a></nav>{''.join(sections)}</main></body></html>'''
    page.write_text(document, encoding='utf-8')


def verify(output: Path, rows: list[dict[str, Any]]) -> None:
    labels = ('original', 'base', 'epoch1', 'epoch2', 'mixed')
    errors = []
    report = {'complete': False, 'samples': {split: sum(row['split'] == split for row in rows) for split in ('train', 'test')},
              'videos': {label: 0 for label in labels}}
    if len(rows) != EXPECTED or len({row['clip_id'] for row in rows}) != EXPECTED:
        errors.append('invalid manifest size or duplicate IDs')
    for row in rows:
        expected = {'codec': 'h264', 'tag': 'avc1', 'pix_fmt': 'yuv420p', 'width': WIDTH, 'height': HEIGHT,
                    'frames': int(row['num_frames']), 'fps': FPS}
        for label in labels:
            path = assets(output, row)[label]
            if not path.is_file():
                errors.append(f"{row['clip_id']}: missing {label}")
                continue
            actual = epoch.probe(path)
            mismatch = [key for key in ('codec', 'tag', 'pix_fmt', 'width', 'height', 'frames') if actual[key] != expected[key]]
            if abs(actual['fps'] - expected['fps']) > 0.01:
                mismatch.append('fps')
            if mismatch:
                errors.append(f"{row['clip_id']} {label}: {mismatch}; actual={actual}")
            else:
                report['videos'][label] += 1
    report['errors'] = errors
    report['complete'] = not errors
    epoch.write_json(output / 'verification.json', report)
    if errors:
        raise ValueError('; '.join(errors))
    print(json.dumps(report, indent=2))


def main() -> None:
    rows = frozen_rows()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    epoch.write_json(OUTPUT / 'manifest.json', rows)
    config = read_json(FOUR_WAY / 'generation_config.json')
    mixed_config = read_json(MIXED / 'generation_config.json')['lora']
    config['columns'].append('lora_high_step2000_low_step1170')
    config['checkpoints']['mixed'] = {
        'high_noise': mixed_config['high_noise'], 'low_noise': mixed_config['low_noise'],
        'high_sha256': 'e2e1d9ca590ed9b91a0e7eb4296cc0d4381ee9ada9c24024da6a54942b56a3c1',
        'low_sha256': 'f72489cd842c476f9f55704f12d02e7e7ec7bfdd5b6bc7f8093cedc3a38dd220',
    }
    epoch.write_json(OUTPUT / 'generation_config.json', config)
    link_assets(OUTPUT, rows)
    write_html(OUTPUT, rows)
    verify(OUTPUT, rows)
    print(f'Wrote {OUTPUT / "index.html"}')


if __name__ == '__main__':
    main()
