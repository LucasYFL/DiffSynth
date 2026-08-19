#!/usr/bin/env python3
"""Build and verify the paired FineBio Wan2.2 three-seed comparison report."""

from __future__ import annotations

import hashlib
import html
import json
import os
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
OUTPUT = (
    REPO
    / "outputs/finebio_atomic_phase_wan22_official_sampler_3seed_eval_20260728"
)
WIDTH, HEIGHT, FPS, EXPECTED = 512, 384, 16.0, 20
SEED_MODULUS = 2**32
SEED_OFFSETS = (0, 1, 2)
VARIANTS = {
    "base": {
        "label": "Base Wan2.2",
        "short": "Base",
        "count_key": "wan_base_videos",
    },
    "r128_epoch1": {
        "label": "Rank 128 · epoch 1 · high/low 1,170",
        "short": "r128 epoch 1",
        "count_key": "wan_lora_videos",
    },
    "r128_epoch2": {
        "label": "Rank 128 · epoch 2 · high/low 2,340",
        "short": "r128 epoch 2",
        "count_key": "wan_lora_videos",
    },
    "r256_latest": {
        "label": "Rank 256 · high 1,170 / low 1,000",
        "short": "r256 latest",
        "count_key": "wan_lora_videos",
    },
}
IDENTITY_FIELDS = (
    "split",
    "sample_id",
    "clip_id",
    "seed",
    "prompt",
    "prompt_sha256",
    "input_image",
    "ground_truth",
    "num_frames",
)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def batch_root(variant: str, offset: int) -> Path:
    return OUTPUT / variant / f"seed_offset_{offset:02d}"


def checked_batch(variant: str, offset: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    root = batch_root(variant, offset)
    report = read_json(root / "verification.json")
    count_key = VARIANTS[variant]["count_key"]
    if (
        report.get("complete") is not True
        or report.get("errors")
        or int(report.get(count_key, 0)) != EXPECTED
        or not (root / "GENERATION_COMPLETE.json").is_file()
    ):
        raise ValueError(f"Unverified generation batch: {root}")
    config = read_json(root / "generation_config.json")
    generation = config["generation"]
    expected = {
        "width": WIDTH,
        "height": HEIGHT,
        "save_fps": FPS,
        "cfg_scale": 3.5,
        "switch_dit_boundary": 0.9,
        "num_inference_steps": 40,
        "sigma_shift": 5.0,
        "quality": 9,
    }
    mismatches = {
        key: (generation.get(key), value)
        for key, value in expected.items()
        if generation.get(key) != value
    }
    if mismatches:
        raise ValueError(f"{root}: generation config mismatch: {mismatches}")
    if int(config["seed_protocol"]["offset"]) != offset:
        raise ValueError(f"{root}: seed offset mismatch")
    rows = read_json(root / "manifest.json")
    if len(rows) != EXPECTED or len({row["clip_id"] for row in rows}) != EXPECTED:
        raise ValueError(f"{root}: invalid manifest size or duplicate clip IDs")
    return rows, config


def assemble_rows() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    batches: dict[tuple[str, int], dict[str, dict[str, Any]]] = {}
    configs: dict[tuple[str, int], dict[str, Any]] = {}
    for variant in VARIANTS:
        for offset in SEED_OFFSETS:
            rows, config = checked_batch(variant, offset)
            batches[(variant, offset)] = {row["clip_id"]: row for row in rows}
            configs[(variant, offset)] = config

    canonical = list(batches[("base", 0)].values())
    canonical.sort(key=lambda row: int(row["ordinal"]))
    clip_ids = {row["clip_id"] for row in canonical}
    if any(set(rows) != clip_ids for rows in batches.values()):
        raise ValueError("Model/seed manifests do not contain identical clip IDs")

    result: list[dict[str, Any]] = []
    for source in canonical:
        clip_id = source["clip_id"]
        if source["prompt_sha256"] != hashlib.sha256(
            source["prompt"].encode()
        ).hexdigest():
            raise ValueError(f"{clip_id}: prompt hash mismatch")
        item = {key: source[key] for key in source}
        item["effective_seeds"] = {}
        item["videos"] = {}
        for offset in SEED_OFFSETS:
            expected_seed = (int(source["seed"]) + offset) % SEED_MODULUS
            item["effective_seeds"][str(offset)] = expected_seed
            item["videos"][str(offset)] = {}
            for variant in VARIANTS:
                row = batches[(variant, offset)][clip_id]
                for field in IDENTITY_FIELDS:
                    if row[field] != source[field]:
                        raise ValueError(
                            f"{clip_id}: {variant}/{offset} mismatch in {field}"
                        )
                actual_seed = int(row.get("wan_seed", row["seed"]))
                if actual_seed != expected_seed:
                    raise ValueError(
                        f"{clip_id}: {variant}/{offset} effective seed "
                        f"{actual_seed} != {expected_seed}"
                    )
                if offset and int(row.get("seed_offset", -1)) != offset:
                    raise ValueError(f"{clip_id}: missing seed-offset provenance")
                if (
                    int(row["wan_num_frames"]) != int(source["num_frames"])
                    or int(row["wan_width"]) != WIDTH
                    or int(row["wan_height"]) != HEIGHT
                    or abs(float(row["wan_fps"]) - FPS) > 0.01
                ):
                    raise ValueError(
                        f"{clip_id}: {variant}/{offset} shape/time mismatch"
                    )
                video = Path(row["wan_video"])
                if not video.is_file() or not video.resolve().is_relative_to(
                    batch_root(variant, offset).resolve()
                ):
                    raise ValueError(
                        f"{clip_id}: invalid video path for {variant}/{offset}"
                    )
                item["videos"][str(offset)][variant] = str(video)
        result.append(item)

    reference_generation = configs[("base", 0)]["generation"]
    for key, config in configs.items():
        if config["generation"] != reference_generation:
            raise ValueError(f"{key}: generation settings differ across batches")
    return result, reference_generation


def relative(page: Path, media: str | Path) -> str:
    return html.escape(os.path.relpath(Path(media), page.parent), quote=True)


def video(path: str | Path, page: Path, label: str, css: str) -> str:
    return (
        f'<figure class="{css}"><figcaption>{html.escape(label)}</figcaption>'
        f'<video controls muted loop playsinline preload="metadata">'
        f'<source src="{relative(page, path)}" type="video/mp4"></video></figure>'
    )


def write_html(rows: list[dict[str, Any]]) -> Path:
    page = OUTPUT / "index.html"
    model_headers = "".join(
        f'<div class="model-head {key}">{html.escape(value["label"])}</div>'
        for key, value in VARIANTS.items()
    )
    sections = []
    for split in ("train", "test"):
        cards = []
        for row in (candidate for candidate in rows if candidate["split"] == split):
            comparison_rows = []
            for offset in SEED_OFFSETS:
                effective_seed = row["effective_seeds"][str(offset)]
                cells = "".join(
                    video(
                        row["videos"][str(offset)][variant],
                        page,
                        VARIANTS[variant]["short"],
                        f"model {variant}",
                    )
                    for variant in VARIANTS
                )
                comparison_rows.append(
                    f'<div class="seed-head"><strong>Seed {offset + 1}</strong>'
                    f"<span>offset {offset}<br>{effective_seed}</span></div>{cells}"
                )
            prompt = html.escape(row["prompt"])
            cards.append(
                f"""<article class="sample {split}" data-clip="{html.escape(row['clip_id'])}">
<header><div><span class="split">{split}</span><h3>{html.escape(row['clip_id'])}</h3></div>
<dl><dt>source</dt><dd>{html.escape(row['source_video_id'])}</dd>
<dt>shape</dt><dd>{WIDTH}×{HEIGHT} · {row['num_frames']}f @ {FPS:g}fps</dd>
<dt>protocol</dt><dd>{html.escape(row['protocol_title'])}</dd>
<dt>step</dt><dd>{row['step_order']}/{row['total_steps']}</dd>
<dt>phase</dt><dd>{row['phase_index']}/{row['phase_count']}</dd>
<dt>actions</dt><dd>{row['atomic_actions']}</dd></dl></header>
<div class="reference">
<figure><figcaption>Conditioning frame</figcaption><img src="{relative(page, row['input_image'])}" loading="lazy"></figure>
{video(row['ground_truth'], page, 'Ground-truth clip', 'original')}
<div class="actions"><strong>Paired playback</strong>
<button onclick="cardAction(this,'play')">Play all generated</button>
<button onclick="cardAction(this,'pause')">Pause all</button>
<button onclick="cardAction(this,'reset')">Reset all</button>
<p>Compare horizontally: every row uses the same effective seed across all four models.</p></div></div>
<div class="compare"><div class="corner">matched seed</div>{model_headers}{''.join(comparison_rows)}</div>
<details><summary>Exact shared prompt · {row['prompt_words']} words</summary><pre>{prompt}</pre></details>
</article>"""
            )
        sections.append(
            f'<section id="{split}"><h2>{split.title()} split · {len(cards)} clips</h2>'
            f'{"".join(cards)}</section>'
        )
    document = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>FineBio Wan2.2 · official-schedule 3-seed comparison</title>
<style>
:root{{--ink:#19221d;--muted:#667169;--line:#d5ddd7;--paper:#fff;--wash:#f1f5f1;
--base:#dcecf8;--e1:#dff0e1;--e2:#ebdef8;--r256:#f8e5bd;--accent:#245a3c}}
*{{box-sizing:border-box}}html{{scroll-behavior:smooth}}body{{margin:0;background:var(--wash);
color:var(--ink);font-family:Inter,ui-sans-serif,system-ui,sans-serif}}
main{{width:min(2300px,calc(100% - 28px));margin:22px auto 60px}}h1{{margin-bottom:8px}}
.notice{{background:#eef8f2;border:1px solid #a9d0b8;border-radius:12px;line-height:1.55;
max-width:1500px;padding:13px 15px}}nav{{display:flex;gap:9px;position:sticky;top:0;z-index:5;
background:#f1f5f1e8;backdrop-filter:blur(8px);padding:12px 0}}nav a{{background:#fff;border:1px
solid var(--line);border-radius:999px;color:var(--ink);padding:7px 13px;text-decoration:none}}
.sample{{background:var(--paper);border:1px solid var(--line);border-radius:14px;
box-shadow:0 3px 15px #17251c0b;margin:18px 0;padding:14px}}.sample.test{{border-left:5px solid #5378a6}}
header{{align-items:start;display:flex;gap:18px;justify-content:space-between;flex-wrap:wrap}}
h3{{font-size:16px;margin:4px 0 0}}.split{{background:#e8eee9;border-radius:999px;color:var(--muted);
font-size:10px;font-weight:800;letter-spacing:.08em;padding:3px 7px;text-transform:uppercase}}
dl{{display:grid;grid-template-columns:repeat(3,auto auto);gap:4px 9px;font-size:12px;margin:0}}
dt{{color:var(--muted)}}dd{{font-weight:750;margin:0}}figure{{background:#101410;border:1px solid
var(--line);border-radius:8px;overflow:hidden;margin:0}}figcaption{{font-size:12px;font-weight:780;
min-height:34px;padding:8px 9px}}video,img{{aspect-ratio:4/3;background:#0d100e;display:block;
object-fit:contain;width:100%}}.reference{{display:grid;grid-template-columns:220px 320px minmax(230px,1fr);
gap:10px;margin-top:12px;max-width:1050px}}.reference figure:first-child figcaption{{background:#eee}}
.original figcaption{{background:#e7e7e7}}.actions{{align-self:center;padding:8px}}button{{background:#fff;
border:1px solid #b9c7bc;border-radius:7px;cursor:pointer;margin:7px 5px 0 0;padding:7px 10px}}
button:hover{{border-color:var(--accent)}}.actions p{{color:var(--muted);font-size:12px;line-height:1.4}}
.compare{{display:grid;grid-template-columns:112px repeat(4,minmax(245px,1fr));gap:9px;
margin-top:14px;min-width:1180px}}.sample{{overflow-x:auto}}.corner,.model-head,.seed-head{{
align-items:center;border-radius:8px;display:flex;font-size:12px;font-weight:800;justify-content:center;
padding:9px;text-align:center}}.corner{{background:#edf0ed;color:var(--muted)}}.model-head.base{{background:var(--base)}}
.model-head.r128_epoch1{{background:var(--e1)}}.model-head.r128_epoch2{{background:var(--e2)}}
.model-head.r256_latest{{background:var(--r256)}}.seed-head{{background:#f3f5f3;flex-direction:column;
gap:5px}}.seed-head span{{color:var(--muted);font-size:10px;font-weight:550;line-height:1.35}}
.model.base figcaption{{background:var(--base)}}.model.r128_epoch1 figcaption{{background:var(--e1)}}
.model.r128_epoch2 figcaption{{background:var(--e2)}}.model.r256_latest figcaption{{background:var(--r256)}}
details{{margin-top:13px}}summary{{cursor:pointer;font-weight:750}}pre{{background:#edf1ed;border-radius:8px;
line-height:1.45;padding:12px;white-space:pre-wrap}}@media(max-width:750px){{dl{{grid-template-columns:auto 1fr}}
.reference{{grid-template-columns:1fr;max-width:330px}}main{{width:calc(100% - 16px)}}}}</style></head>
<body><main><h1>FineBio Wan2.2: paired three-seed model comparison</h1>
<p class="notice"><strong>240 generated videos, all verified.</strong> Each card compares Base Wan2.2,
rank-128 epoch 1, rank-128 epoch 2, and the latest rank-256 pair. Rows are matched by effective seed.
All generations use 40 steps, CFG 3.5, expert boundary 0.900, sigma shift 5, 512×384, and the exact
source duration. Rank 256 uses high step 1,170 and low step 1,000, so it is not a strict epoch-matched
capacity comparison.</p><nav><a href="#train">Train · 10</a><a href="#test">Held-out test · 10</a></nav>
{''.join(sections)}</main><script>
function cardAction(button, action) {{
  const videos = button.closest('.sample').querySelectorAll('.compare video');
  videos.forEach((video) => {{
    if (action === 'play') {{ video.currentTime = 0; video.play().catch(() => {{}}); }}
    if (action === 'pause') video.pause();
    if (action === 'reset') {{ video.pause(); video.currentTime = 0; }}
  }});
}}
</script></body></html>"""
    page.write_text(document, encoding="utf-8")
    return page


def probe(path: Path) -> dict[str, Any]:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-count_frames",
        "-select_streams",
        "v:0",
        "-show_entries",
        (
            "stream=codec_name,codec_tag_string,pix_fmt,width,height,"
            "r_frame_rate,nb_frames,nb_read_frames"
        ),
        "-of",
        "json",
        str(path),
    ]
    stream = json.loads(subprocess.check_output(command, text=True))["streams"][0]
    return {
        "codec": stream.get("codec_name"),
        "tag": stream.get("codec_tag_string"),
        "pix_fmt": stream.get("pix_fmt"),
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "frames": int(stream.get("nb_read_frames") or stream.get("nb_frames")),
        "fps": float(Fraction(stream["r_frame_rate"])),
    }


def verify_report(rows: list[dict[str, Any]], page: Path) -> dict[str, Any]:
    report: dict[str, Any] = {
        "complete": False,
        "samples": {
            split: sum(row["split"] == split for row in rows)
            for split in ("train", "test")
        },
        "original_videos": 0,
        "generated_videos": {
            variant: {str(offset): 0 for offset in SEED_OFFSETS}
            for variant in VARIANTS
        },
        "errors": [],
    }
    errors = report["errors"]
    if not page.is_file():
        errors.append("missing index.html")
    for row in rows:
        if not Path(row["input_image"]).is_file():
            errors.append(f"{row['clip_id']}: missing conditioning image")
        expected = {
            "codec": "h264",
            "tag": "avc1",
            "pix_fmt": "yuv420p",
            "width": WIDTH,
            "height": HEIGHT,
            "frames": int(row["num_frames"]),
            "fps": FPS,
        }
        media = [("original", None, None, Path(row["ground_truth"]))]
        media.extend(
            (
                "generated",
                variant,
                offset,
                Path(row["videos"][str(offset)][variant]),
            )
            for offset in SEED_OFFSETS
            for variant in VARIANTS
        )
        for kind, variant, offset, path in media:
            if not path.is_file():
                errors.append(f"{row['clip_id']}: missing {path}")
                continue
            actual = probe(path)
            mismatch = [
                key
                for key in ("codec", "tag", "pix_fmt", "width", "height", "frames")
                if actual[key] != expected[key]
            ]
            if abs(actual["fps"] - expected["fps"]) > 0.01:
                mismatch.append("fps")
            if mismatch:
                errors.append(
                    f"{row['clip_id']} {kind}/{variant}/{offset}: "
                    f"{mismatch}; actual={actual}"
                )
            elif kind == "original":
                report["original_videos"] += 1
            else:
                report["generated_videos"][variant][str(offset)] += 1
    report["complete"] = not errors
    write_json(OUTPUT / "report_verification.json", report)
    if errors:
        raise ValueError("; ".join(errors))
    return report


def main() -> None:
    rows, generation = assemble_rows()
    review = {
        "experiment_root": str(OUTPUT),
        "models": VARIANTS,
        "seed_offsets": list(SEED_OFFSETS),
        "generation": generation,
        "samples": rows,
    }
    write_json(OUTPUT / "review_manifest.json", review)
    page = write_html(rows)
    report = verify_report(rows, page)
    print(json.dumps(report, indent=2))
    print(f"Wrote {page}")


if __name__ == "__main__":
    main()
