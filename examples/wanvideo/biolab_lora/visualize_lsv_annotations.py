#!/usr/bin/env python3
'''Build a static HTML viewer for original LSV temporal annotations.

This is for human review of the original annotation quality. It intentionally
does not compute annotation metrics; it just lays the video next to the dense
scene segments, sparse actions, error intervals, and parsed timestamp markers.
'''

from __future__ import annotations

import argparse
import html
import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any


RUNPOD_LSV_ROOT = Path('/workspace/shilong/data/cong-lab__lsv')
SLURM_LSV_ROOT = Path('/scratch/gpfs/MENGDIW/yl5928/LabOS/LSV_slim/LSV')
DEFAULT_OUTPUT_ROOT = Path('data/lsv_annotation_review')


@dataclass(frozen=True)
class ClipAnnotations:
    clip_id: str
    subset: str
    operation: str
    video_path: Path
    duration_s: float
    fps: float | None
    width: int | None
    height: int | None
    segments: list[dict[str, Any]]
    actions: list[dict[str, Any]]
    errors: list[dict[str, Any]]
    timestamps: list[dict[str, Any]]
    observed_step_order: list[Any]
    order_matches_canonical: bool | None
    annotation_path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Generate a static HTML report for visually reviewing original LSV annotations.'
    )
    parser.add_argument(
        '--lsv-root',
        type=Path,
        default=default_lsv_root(),
        help='LSV dataset root. Defaults to LSV_ROOT, then the known runpod/slurm roots.',
    )
    parser.add_argument(
        '--annotations-dir',
        type=Path,
        default=None,
        help='Directory containing *.annotations.json. Defaults to <lsv-root>/archive/annotations.',
    )
    parser.add_argument(
        '--output-root',
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help='Output directory for index.html and media symlinks.',
    )
    parser.add_argument(
        '--video-variant',
        choices=('640', 'original'),
        default='640',
        help='Prefer videos640/<clip_id>.mp4 or videos/<clip_id>.mp4. Falls back to the other variant.',
    )
    parser.add_argument(
        '--video-mode',
        choices=('symlink', 'copy', 'h264'),
        default='symlink',
        help='How to place videos in the report. Use h264 if browser video tags do not play the source MP4s.',
    )
    parser.add_argument('--clip-ids', nargs='*', default=None, help='Optional clip IDs such as DJI_01 XM_44.')
    parser.add_argument('--subsets', nargs='*', default=None, help='Optional dataset_context subset filters.')
    parser.add_argument('--max-videos', type=int, default=None, help='Limit number of clips in the report.')
    parser.add_argument('--overwrite', action='store_true', help='Replace an existing output directory.')
    return parser.parse_args()


def default_lsv_root() -> Path:
    env_root = os.environ.get('LSV_ROOT')
    if env_root:
        return Path(env_root)
    if RUNPOD_LSV_ROOT.exists():
        return RUNPOD_LSV_ROOT
    return SLURM_LSV_ROOT


def load_clips(args: argparse.Namespace) -> list[ClipAnnotations]:
    lsv_root = args.lsv_root.expanduser().resolve()
    annotations_dir = args.annotations_dir or lsv_root / 'archive' / 'annotations'
    annotations_dir = annotations_dir.expanduser().resolve()
    if not annotations_dir.is_dir():
        raise FileNotFoundError(f'Annotation directory not found: {annotations_dir}')

    clip_filter = set(args.clip_ids or [])
    subset_filter = set(args.subsets or [])
    clips: list[ClipAnnotations] = []

    for annotation_path in sorted(annotations_dir.glob('*.annotations.json')):
        with annotation_path.open('r', encoding='utf-8') as f:
            data = json.load(f)

        context = data.get('dataset_context') or {}
        video = data.get('video') or {}
        clip_id = context.get('clip_id') or annotation_path.name.replace('.annotations.json', '')
        subset = context.get('subset') or 'unknown'
        if clip_filter and clip_id not in clip_filter:
            continue
        if subset_filter and subset not in subset_filter:
            continue

        video_path = resolve_video_path(lsv_root, clip_id, args.video_variant)
        annotations = data.get('annotations') or []
        actions = [row for row in annotations if row.get('type') == 'action']
        errors = [row for row in annotations if row.get('type') == 'error']
        duration_s = float(video.get('duration_s') or max_end(data.get('segments') or [], annotations))

        clips.append(
            ClipAnnotations(
                clip_id=clip_id,
                subset=subset,
                operation=context.get('operation') or data.get('protocol_id') or '',
                video_path=video_path,
                duration_s=duration_s,
                fps=maybe_float(video.get('fps')),
                width=maybe_int(video.get('width')),
                height=maybe_int(video.get('height')),
                segments=data.get('segments') or [],
                actions=actions,
                errors=errors,
                timestamps=context.get('parsed_time_stamps') or [],
                observed_step_order=data.get('observed_step_order') or [],
                order_matches_canonical=data.get('order_matches_canonical'),
                annotation_path=annotation_path,
            )
        )

    if args.max_videos is not None:
        clips = clips[: args.max_videos]
    return clips


def resolve_video_path(lsv_root: Path, clip_id: str, preferred_variant: str) -> Path:
    if preferred_variant == '640':
        candidates = [lsv_root / 'videos640' / f'{clip_id}.mp4', lsv_root / 'videos' / f'{clip_id}.mp4']
    else:
        candidates = [lsv_root / 'videos' / f'{clip_id}.mp4', lsv_root / 'videos640' / f'{clip_id}.mp4']
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return candidates[0]


def max_end(*groups: list[dict[str, Any]]) -> float:
    best = 0.0
    for group in groups:
        for row in group:
            best = max(best, maybe_float(row.get('t_end')) or 0.0, maybe_float(row.get('t')) or 0.0)
    return best


def maybe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def maybe_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def prepare_output(output_root: Path, overwrite: bool) -> None:
    if output_root.exists():
        if not overwrite:
            raise FileExistsError(f'Output already exists: {output_root}. Pass --overwrite to replace it.')
        shutil.rmtree(output_root)
    (output_root / 'media').mkdir(parents=True, exist_ok=True)


def link_video(video_path: Path, output_root: Path, video_mode: str) -> str:
    media_dir = output_root / 'media'
    suffix = '.mp4'
    link_name = safe_slug(video_path.stem) + suffix
    link_path = media_dir / link_name
    if not video_path.exists():
        return str(Path('media') / link_name)
    if video_mode == 'symlink':
        link_path.symlink_to(video_path)
    elif video_mode == 'copy':
        shutil.copy2(video_path, link_path)
    elif video_mode == 'h264':
        transcode_h264(video_path, link_path)
    else:
        raise ValueError(f'Unknown video mode: {video_mode}')
    return str(Path('media') / link_name)


def transcode_h264(input_path: Path, output_path: Path) -> None:
    command = [
        'ffmpeg',
        '-hide_banner',
        '-loglevel',
        'error',
        '-y',
        '-i',
        str(input_path),
        '-map',
        '0:v:0',
        '-an',
        '-c:v',
        'libx264',
        '-preset',
        'veryfast',
        '-crf',
        '23',
        '-pix_fmt',
        'yuv420p',
        '-movflags',
        '+faststart',
        str(output_path),
    ]
    subprocess.run(command, check=True)


def safe_slug(text: str) -> str:
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', text).strip('_') or 'clip'


def pct(value: float, total: float) -> float:
    if total <= 0:
        return 0.0
    return max(0.0, min(100.0, value / total * 100.0))


def color_for_step(step_id: Any) -> str:
    text = str(step_id or 'scene')
    total = sum(ord(ch) for ch in text)
    hue = (total * 47) % 360
    return f'hsl({hue}, 64%, 46%)'


def time_label(seconds: Any) -> str:
    value = maybe_float(seconds) or 0.0
    minutes = int(value // 60)
    rest = value - minutes * 60
    return f'{minutes:02d}:{rest:05.2f}'


def esc(value: Any) -> str:
    return html.escape('' if value is None else str(value), quote=True)


def render_report(clips: list[ClipAnnotations], output_root: Path, video_mode: str) -> str:
    cards = []
    missing = 0
    for clip in clips:
        if not clip.video_path.exists():
            missing += 1
        media_href = link_video(clip.video_path, output_root, video_mode)
        cards.append(render_clip_card(clip, media_href))

    subset_counts: dict[str, int] = {}
    for clip in clips:
        subset_counts[clip.subset] = subset_counts.get(clip.subset, 0) + 1
    subset_summary = ', '.join(f'{esc(k)}: {v}' for k, v in sorted(subset_counts.items())) or 'none'

    return f'''<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>LSV Original Annotation Review</title>
  <style>
    :root {{ color-scheme: light; --ink:#1f2937; --muted:#6b7280; --line:#d1d5db; --bg:#f8fafc; --panel:#ffffff; --error:#dc2626; }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; background: var(--bg); color: var(--ink); font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }}
    header {{ position: sticky; top: 0; z-index: 5; padding: 14px 20px; border-bottom: 1px solid var(--line); background: rgba(248,250,252,.96); backdrop-filter: blur(8px); }}
    h1 {{ margin: 0 0 8px; font-size: 20px; }}
    .toolbar {{ display: flex; gap: 12px; flex-wrap: wrap; align-items: center; color: var(--muted); font-size: 13px; }}
    input {{ min-width: 280px; padding: 8px 10px; border: 1px solid var(--line); border-radius: 6px; font: inherit; }}
    main {{ padding: 18px 20px 40px; }}
    .clip {{ margin: 0 0 18px; padding: 16px; border: 1px solid var(--line); border-radius: 8px; background: var(--panel); box-shadow: 0 1px 2px rgba(15,23,42,.04); }}
    .clip[hidden] {{ display: none; }}
    .clip-head {{ display:flex; align-items: baseline; justify-content: space-between; gap: 14px; margin-bottom: 12px; }}
    h2 {{ margin: 0; font-size: 18px; }}
    .meta {{ color: var(--muted); font-size: 13px; }}
    .grid {{ display: grid; grid-template-columns: minmax(320px, 42%) 1fr; gap: 16px; align-items: start; }}
    video {{ width: 100%; max-height: 440px; background: #111827; border-radius: 6px; }}
    .missing {{ padding: 30px 12px; border: 1px dashed var(--line); border-radius: 6px; color: var(--error); }}
    .lane {{ margin-bottom: 12px; }}
    .lane-title {{ display:flex; justify-content:space-between; color: var(--muted); font-size: 12px; margin-bottom: 4px; }}
    .track {{ position: relative; height: 30px; border: 1px solid var(--line); border-radius: 5px; background: #f3f4f6; overflow: hidden; }}
    .bar {{ position:absolute; top:3px; height:22px; min-width:2px; border-radius:4px; cursor:pointer; opacity:.9; }}
    .bar:hover {{ opacity:1; outline: 2px solid rgba(17,24,39,.25); }}
    .bar.error {{ background: var(--error); }}
    .marker {{ position:absolute; top:0; bottom:0; width:2px; background:#111827; cursor:pointer; }}
    .marker span {{ position:absolute; top:0; left:5px; white-space:nowrap; font-size:10px; color:#111827; background:rgba(255,255,255,.78); }}
    details {{ margin-top: 10px; }}
    summary {{ cursor: pointer; color: var(--muted); }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 12px; }}
    th, td {{ padding: 6px 7px; border-bottom: 1px solid #e5e7eb; text-align: left; vertical-align: top; }}
    th {{ color: var(--muted); font-weight: 600; }}
    button.time {{ border: 0; background: transparent; color: #2563eb; padding: 0; cursor: pointer; font: inherit; }}
    code {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12px; }}
    @media (max-width: 900px) {{ .grid {{ grid-template-columns: 1fr; }} input {{ min-width: 180px; flex: 1; }} }}
  </style>
</head>
<body>
  <header>
    <h1>LSV Original Annotation Review</h1>
    <div class="toolbar">
      <input id="search" type="search" placeholder="Filter clip ID, subset, operation" oninput="filterCards()">
      <span>{len(clips)} clips</span>
      <span>{subset_summary}</span>
      <span>{missing} missing videos</span>
    </div>
  </header>
  <main>
    {''.join(cards)}
  </main>
  <script>
    function seek(el, seconds) {{
      const card = el.closest('.clip');
      const video = card.querySelector('video');
      if (!video) return;
      video.currentTime = Math.max(0, seconds);
      video.play();
      video.scrollIntoView({{block: 'center', behavior: 'smooth'}});
    }}
    function filterCards() {{
      const q = document.getElementById('search').value.toLowerCase();
      document.querySelectorAll('.clip').forEach(card => {{
        card.hidden = q && !card.dataset.search.includes(q);
      }});
    }}
  </script>
</body>
</html>
'''


def render_clip_card(clip: ClipAnnotations, media_href: str) -> str:
    search = ' '.join([clip.clip_id, clip.subset, clip.operation]).lower()
    dims = ''
    if clip.width and clip.height:
        dims = f' - {clip.width}x{clip.height}'
    fps = f' - {clip.fps:.2f} fps' if clip.fps else ''
    order = 'yes' if clip.order_matches_canonical else 'no' if clip.order_matches_canonical is False else 'unknown'
    video_html = (
        f'<video controls preload="metadata" src="{esc(media_href)}"></video>'
        if clip.video_path.exists()
        else f'<div class="missing">Missing video: <code>{esc(clip.video_path)}</code></div>'
    )

    return f'''
    <section class="clip" data-search="{esc(search)}">
      <div class="clip-head">
        <div>
          <h2>{esc(clip.clip_id)} <span class="meta">{esc(clip.subset)}</span></h2>
          <div class="meta">{esc(clip.operation)}</div>
        </div>
        <div class="meta">{time_label(clip.duration_s)}{fps}{dims} - canonical order: {order}</div>
      </div>
      <div class="grid">
        <div>{video_html}</div>
        <div>
          {render_lane('Scene segments', clip.segments, clip.duration_s, 'segment')}
          {render_lane('Actions', clip.actions, clip.duration_s, 'action')}
          {render_lane('Errors', clip.errors, clip.duration_s, 'error')}
          {render_markers('Parsed source timestamps', clip.timestamps, clip.duration_s)}
          <details>
            <summary>Tables: {len(clip.segments)} segments, {len(clip.actions)} actions, {len(clip.errors)} errors</summary>
            {render_table('Segments', clip.segments)}
            {render_table('Actions', clip.actions)}
            {render_table('Errors', clip.errors)}
            <p class="meta">Annotation JSON: <code>{esc(clip.annotation_path)}</code></p>
          </details>
        </div>
      </div>
    </section>
    '''


def render_lane(title: str, rows: list[dict[str, Any]], duration_s: float, kind: str) -> str:
    bars = []
    for row in rows:
        start = maybe_float(row.get('t_start')) or maybe_float(row.get('t')) or 0.0
        end = maybe_float(row.get('t_end')) or start
        width = max(0.18, pct(max(0.01, end - start), duration_s))
        left = pct(start, duration_s)
        label = row.get('label') or row.get('text') or row.get('description') or row.get('segment_id') or ''
        step = row.get('step_id') or ','.join(str(x) for x in row.get('step_ids', []))
        color = 'var(--error)' if kind == 'error' else color_for_step(step)
        class_name = 'bar error' if kind == 'error' else 'bar'
        title_text = f'{time_label(start)}-{time_label(end)} step {step}: {label}'
        bars.append(
            f'<button class="{class_name}" style="left:{left:.3f}%;width:{width:.3f}%;background:{color}" '
            f'title="{esc(title_text)}" onclick="seek(this,{start:.3f})"></button>'
        )
    return f'''
    <div class="lane">
      <div class="lane-title"><span>{esc(title)}</span><span>{len(rows)}</span></div>
      <div class="track">{''.join(bars)}</div>
    </div>
    '''


def render_markers(title: str, rows: list[dict[str, Any]], duration_s: float) -> str:
    markers = []
    for row in rows:
        start = maybe_float(row.get('t') or row.get('t_start') or row.get('start'))
        if start is None:
            continue
        label = row.get('label') or row.get('step') or row.get('text') or 'timestamp'
        markers.append(
            f'<button class="marker" style="left:{pct(start, duration_s):.3f}%" title="{esc(label)}" '
            f'onclick="seek(this,{start:.3f})"><span>{esc(time_label(start))}</span></button>'
        )
    return f'''
    <div class="lane">
      <div class="lane-title"><span>{esc(title)}</span><span>{len(markers)}</span></div>
      <div class="track">{''.join(markers)}</div>
    </div>
    '''


def render_table(title: str, rows: list[dict[str, Any]]) -> str:
    if not rows:
        return f'<h3 class="meta">{esc(title)}: none</h3>'
    body = []
    for row in rows:
        start = maybe_float(row.get('t_start')) or maybe_float(row.get('t')) or 0.0
        end = maybe_float(row.get('t_end'))
        step = row.get('step_id') or ','.join(str(x) for x in row.get('step_ids', []))
        label = row.get('label') or row.get('text') or row.get('description') or ''
        details = row.get('text') or row.get('description') or ''
        body.append(
            '<tr>'
            f'<td><button class="time" onclick="seek(this,{start:.3f})">{esc(time_label(start))}</button></td>'
            f"<td>{esc(time_label(end)) if end is not None else ''}</td>"
            f'<td>{esc(step)}</td>'
            f'<td>{esc(label)}</td>'
            f'<td>{esc(details)}</td>'
            '</tr>'
        )
    return f'''
    <h3 class="meta">{esc(title)}</h3>
    <table>
      <thead><tr><th>start</th><th>end</th><th>step</th><th>label</th><th>text / description</th></tr></thead>
      <tbody>{''.join(body)}</tbody>
    </table>
    '''


def main() -> None:
    args = parse_args()
    clips = load_clips(args)
    if not clips:
        raise SystemExit('No annotation JSONs matched the requested filters.')
    output_root = args.output_root.expanduser().resolve()
    prepare_output(output_root, args.overwrite)
    html_text = render_report(clips, output_root, args.video_mode)
    index_path = output_root / 'index.html'
    index_path.write_text(html_text, encoding='utf-8')
    print(f'Wrote {index_path}')
    print(f'Clips: {len(clips)}')


if __name__ == '__main__':
    main()
