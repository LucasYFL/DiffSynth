#!/usr/bin/env python3
'''Build a static HTML viewer for LSV parquet protocol_json annotations.

This viewer shows the exact timed protocol steps used by prepare_biolab_wan_dataset.py
for LSV training clips. It is for human inspection, not scoring.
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
DEFAULT_OUTPUT_ROOT = Path('data/lsv_parquet_annotation_review')


@dataclass(frozen=True)
class ParquetClip:
    clip_id: str
    aligned: bool
    operation: str
    protocol_title: str
    protocol_summary: str
    subset: str
    view_role: str
    view_name: str
    video_path: Path
    duration_s: float
    protocol_steps: list[dict[str, Any]]
    row_index: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Generate a static HTML report for visually reviewing LSV parquet protocol_json annotations.'
    )
    parser.add_argument('--lsv-root', type=Path, default=default_lsv_root(), help='LSV dataset root.')
    parser.add_argument('--parquet-path', type=Path, default=None, help='Defaults to <lsv-root>/data/clips.parquet.')
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT, help='Output directory for index.html and media files.')
    parser.add_argument('--video-variant', choices=('640', 'original'), default='640', help='Prefer video_640_path or video_path.')
    parser.add_argument('--video-mode', choices=('symlink', 'copy', 'h264'), default='symlink', help='Use h264 if browser video tags do not play source MP4s.')
    parser.add_argument('--clip-ids', nargs='*', default=None, help='Optional clip IDs such as DJI_07 XM_44.')
    parser.add_argument('--subsets', nargs='*', default=None, help='Optional subset/view_name filters.')
    parser.add_argument('--view-roles', nargs='*', default=None, help='Optional raw view_role filters such as fpv tpv multiview.')
    parser.add_argument('--aligned-only', action='store_true', help='Only include rows with aligned=true.')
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


def read_parquet_rows(path: Path) -> list[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq
    except ModuleNotFoundError as exc:
        raise RuntimeError('Reading clips.parquet requires pyarrow in the active environment.') from exc
    return pq.read_table(path).to_pylist()


def parse_protocol_json(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value.strip():
        return json.loads(value)
    return {}


def load_clips(args: argparse.Namespace) -> list[ParquetClip]:
    lsv_root = args.lsv_root.expanduser().resolve()
    parquet_path = args.parquet_path or lsv_root / 'data' / 'clips.parquet'
    parquet_path = parquet_path.expanduser().resolve()
    if not parquet_path.is_file():
        raise FileNotFoundError(f'Parquet file not found: {parquet_path}')

    clip_filter = set(args.clip_ids or [])
    subset_filter = {x.lower() for x in (args.subsets or [])}
    view_filter = {x.lower() for x in (args.view_roles or [])}
    clips: list[ParquetClip] = []

    for row_index, row in enumerate(read_parquet_rows(parquet_path)):
        clip_id = str(row.get('clip_id') or Path(str(row.get('video_path') or '')).stem or f'row_{row_index}')
        aligned = bool(row.get('aligned'))
        raw_view_role = str(row.get('view_role') or '')
        subset = str(row.get('subset') or row.get('view_name') or row.get('source_subset') or '')
        if clip_filter and clip_id not in clip_filter:
            continue
        if args.aligned_only and not aligned:
            continue
        if view_filter and raw_view_role.lower() not in view_filter:
            continue
        if subset_filter and subset.lower() not in subset_filter:
            continue

        protocol = parse_protocol_json(row.get('protocol_json'))
        steps = protocol.get('steps') or []
        if not steps:
            continue
        video_path = resolve_video_path(lsv_root, row, args.video_variant)
        clips.append(
            ParquetClip(
                clip_id=clip_id,
                aligned=aligned,
                operation=str(row.get('operation') or ''),
                protocol_title=str(protocol.get('title') or row.get('protocol_title') or ''),
                protocol_summary=str(protocol.get('summary') or ''),
                subset=subset,
                view_role=raw_view_role,
                view_name=str(row.get('view_name') or ''),
                video_path=video_path,
                duration_s=max_end(steps),
                protocol_steps=steps,
                row_index=row_index,
            )
        )

    if args.max_videos is not None:
        clips = clips[: args.max_videos]
    return clips


def resolve_video_path(lsv_root: Path, row: dict[str, Any], preferred_variant: str) -> Path:
    rel_640 = row.get('video_640_path')
    rel_original = row.get('video_path')
    rels = [rel_640, rel_original] if preferred_variant == '640' else [rel_original, rel_640]
    candidates = [lsv_root / str(rel) for rel in rels if rel]
    if not candidates:
        clip_id = str(row.get('clip_id') or '')
        candidates = [lsv_root / 'videos640' / f'{clip_id}.mp4', lsv_root / 'videos' / f'{clip_id}.mp4']
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return candidates[0]


def max_end(rows: list[dict[str, Any]]) -> float:
    best = 0.0
    for row in rows:
        best = max(best, maybe_float(row.get('t_end')) or 0.0, maybe_float(row.get('t_start')) or 0.0)
    return best


def maybe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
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
    link_name = safe_slug(video_path.stem) + '.mp4'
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
    subprocess.run(
        [
            'ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-i', str(input_path),
            '-map', '0:v:0', '-map_metadata', '-1', '-an', '-vf', r'fps=12,scale=min(640\,iw):-2',
            '-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '30',
            '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(output_path),
        ],
        check=True,
    )


def safe_slug(text: str) -> str:
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', text).strip('_') or 'clip'


def pct(value: float, total: float) -> float:
    if total <= 0:
        return 0.0
    return max(0.0, min(100.0, value / total * 100.0))


def color_for_step(step_id: Any) -> str:
    hue = (sum(ord(ch) for ch in str(step_id or 'step')) * 47) % 360
    return f'hsl({hue}, 64%, 46%)'


def time_label(seconds: Any) -> str:
    value = maybe_float(seconds) or 0.0
    minutes = int(value // 60)
    rest = value - minutes * 60
    return f'{minutes:02d}:{rest:05.2f}'


def esc(value: Any) -> str:
    return html.escape('' if value is None else str(value), quote=True)


def is_used_step(step: dict[str, Any]) -> bool:
    return step.get('demonstrated') is not False and maybe_float(step.get('t_start')) is not None and maybe_float(step.get('t_end')) is not None


def demonstrated_steps(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [step for step in steps if is_used_step(step)]


def render_report(clips: list[ParquetClip], output_root: Path, video_mode: str) -> str:
    cards = []
    missing = 0
    aligned = 0
    for clip in clips:
        if clip.aligned:
            aligned += 1
        if not clip.video_path.exists():
            missing += 1
        cards.append(render_clip_card(clip, link_video(clip.video_path, output_root, video_mode)))
    return f'''<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>LSV Parquet Protocol Review</title>
  <style>
    :root {{ color-scheme: light; --ink:#1f2937; --muted:#6b7280; --line:#d1d5db; --bg:#f8fafc; --panel:#ffffff; }}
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
    .missing {{ padding: 30px 12px; border: 1px dashed var(--line); border-radius: 6px; color: #dc2626; }}
    .lane-title {{ display:flex; justify-content:space-between; color: var(--muted); font-size: 12px; margin-bottom: 4px; }}
    .track {{ position: relative; height: 34px; border: 1px solid var(--line); border-radius: 5px; background: #f3f4f6; overflow: hidden; }}
    .bar {{ position:absolute; top:4px; height:24px; min-width:2px; border-radius:4px; cursor:pointer; opacity:.9; }}
    .bar:hover {{ opacity:1; outline: 2px solid rgba(17,24,39,.25); }}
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
    <h1>LSV Parquet Protocol Review</h1>
    <div class="toolbar">
      <input id="search" type="search" placeholder="Filter clip ID, operation, protocol, view" oninput="filterCards()">
      <span>{len(clips)} clips</span>
      <span>{aligned} aligned</span>
      <span>{missing} missing videos</span>
    </div>
  </header>
  <main>{''.join(cards)}</main>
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
      document.querySelectorAll('.clip').forEach(card => {{ card.hidden = q && !card.dataset.search.includes(q); }});
    }}
  </script>
</body>
</html>
'''


def render_clip_card(clip: ParquetClip, media_href: str) -> str:
    used_steps = demonstrated_steps(clip.protocol_steps)
    skipped_count = len(clip.protocol_steps) - len(used_steps)
    search = ' '.join([clip.clip_id, clip.operation, clip.protocol_title, clip.view_role, clip.view_name]).lower()
    video_html = (
        f'<video controls preload="metadata" src="{esc(media_href)}"></video>'
        if clip.video_path.exists()
        else f'<div class="missing">Missing video: <code>{esc(clip.video_path)}</code></div>'
    )
    return f'''
    <section class="clip" data-search="{esc(search)}">
      <div class="clip-head">
        <div>
          <h2>{esc(clip.clip_id)} <span class="meta">row {clip.row_index}</span></h2>
          <div class="meta">{esc(clip.protocol_title or clip.operation)}</div>
        </div>
        <div class="meta">{time_label(clip.duration_s)} - aligned: {clip.aligned} - view: {esc(clip.view_role or 'unknown')}</div>
      </div>
      <div class="grid">
        <div>{video_html}</div>
        <div>
          {render_lane('Demonstrated protocol steps used for clips/prompts', used_steps, clip.duration_s)}
          <details open>
            <summary>Protocol steps: {len(used_steps)} timed demonstrated, {skipped_count} skipped / untimed</summary>
            {render_step_table(clip.protocol_steps)}
            <p class="meta">Operation: {esc(clip.operation)}</p>
            <p class="meta">Summary: {esc(clip.protocol_summary)}</p>
            <p class="meta">Video: <code>{esc(clip.video_path)}</code></p>
          </details>
        </div>
      </div>
    </section>
    '''


def render_lane(title: str, rows: list[dict[str, Any]], duration_s: float) -> str:
    bars = []
    for row in rows:
        start = maybe_float(row.get('t_start')) or 0.0
        end = maybe_float(row.get('t_end')) or start
        step_id = row.get('step_id') or row.get('order') or ''
        text = row.get('text') or ''
        left = pct(start, duration_s)
        width = max(0.18, pct(max(0.01, end - start), duration_s))
        title_text = f'{time_label(start)}-{time_label(end)} step {step_id}: {text}'
        bars.append(
            f'<button class="bar" style="left:{left:.3f}%;width:{width:.3f}%;background:{color_for_step(step_id)}" '
            f'title="{esc(title_text)}" onclick="seek(this,{start:.3f})"></button>'
        )
    return f'''
    <div class="lane">
      <div class="lane-title"><span>{esc(title)}</span><span>{len(rows)}</span></div>
      <div class="track">{''.join(bars)}</div>
    </div>
    '''


def render_step_table(rows: list[dict[str, Any]]) -> str:
    body = []
    for row in rows:
        start = maybe_float(row.get('t_start'))
        end = maybe_float(row.get('t_end'))
        used = is_used_step(row)
        start_cell = f'<button class="time" onclick="seek(this,{start:.3f})">{esc(time_label(start))}</button>' if start is not None else ''
        body.append(
            '<tr>'
            f'<td>{esc(row.get("order") or "")}</td>'
            f'<td>{esc(row.get("step_id") or "")}</td>'
            f'<td>{start_cell}</td>'
            f'<td>{esc(time_label(end)) if end is not None else ""}</td>'
            f'<td>{esc(row.get("demonstrated"))}</td>'
            f'<td>{"yes" if used else "no"}</td>'
            f'<td>{esc(row.get("text") or "")}</td>'
            '</tr>'
        )
    return f'''
    <table>
      <thead><tr><th>order</th><th>step id</th><th>start</th><th>end</th><th>demonstrated</th><th>used</th><th>text</th></tr></thead>
      <tbody>{''.join(body)}</tbody>
    </table>
    '''


def main() -> None:
    args = parse_args()
    clips = load_clips(args)
    if not clips:
        raise SystemExit('No parquet rows matched the requested filters.')
    output_root = args.output_root.expanduser().resolve()
    prepare_output(output_root, args.overwrite)
    index_path = output_root / 'index.html'
    index_path.write_text(render_report(clips, output_root, args.video_mode), encoding='utf-8')
    print(f'Wrote {index_path}')
    print(f'Clips: {len(clips)}')


if __name__ == '__main__':
    main()
