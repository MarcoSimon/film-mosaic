"""Step 1: extract still frames from a film with ffmpeg scene detection."""

from __future__ import annotations

import csv
import json
import re
import subprocess
import tempfile
from pathlib import Path

from tqdm import tqdm

from .config import Config, Source

FRAMES_CSV = "frames.csv"
FRAME_FIELDS = ["file", "film", "source", "timestamp_s", "timecode", "method"]
_PTS_RE = re.compile(r"Parsed_showinfo.*?\bn:\s*(\d+).*?\bpts_time:\s*([-\d.]+)")


def probe_duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return float(json.loads(out)["format"]["duration"])


def timecode(seconds: float) -> str:
    ms = round(seconds * 1000)
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def scene_filter(threshold: float, min_gap: float, analysis_fps: float | None) -> str:
    gap = f"if(isnan(prev_selected_t),1,gte(t-prev_selected_t,{min_gap}))" if min_gap > 0 else "1"
    parts = []
    if analysis_fps:
        parts.append(f"fps={analysis_fps}")
    parts.append(f"select='gt(scene,{threshold})*{gap}'")
    return ",".join(parts)


def _run_ffmpeg(
    source: Path,
    start: float,
    duration: float,
    vfilter: str,
    pattern: Path,
    qscale: int,
    desc: str,
) -> list[float]:
    """Run ffmpeg with ``showinfo`` appended and return the pts of every written frame."""
    with tempfile.NamedTemporaryFile("w+", suffix=".log") as log:
        cmd = [
            "ffmpeg", "-hide_banner", "-nostats", "-loglevel", "info", "-y",
            "-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", str(source),
            "-an", "-sn", "-dn",
            "-vf", f"{vfilter},showinfo",
            "-fps_mode", "vfr", "-q:v", str(qscale),
            "-progress", "pipe:1",
            str(pattern),
        ]  # fmt: skip
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log, text=True)
        with tqdm(total=round(duration), desc=desc, unit="s", leave=False) as bar:
            for line in proc.stdout:  # type: ignore[union-attr]
                if line.startswith("out_time_us="):
                    try:
                        pos = int(line.split("=", 1)[1]) / 1e6
                    except ValueError:
                        continue
                    bar.update(max(0, min(round(pos), bar.total) - bar.n))
        if proc.wait() != 0:
            log.seek(0)
            text = log.read()
            # A filter that selects no frame at all makes ffmpeg fail when it opens
            # the encoder; for us that is just an empty result.
            if "received no packets" in text or "Could not open encoder before EOF" in text:
                return []
            tail = "\n".join(text.splitlines()[-20:])
            raise RuntimeError(f"ffmpeg failed for {source}:\n{tail}")
        log.seek(0)
        stamps: dict[int, float] = {}
        for line in log:
            m = _PTS_RE.search(line)
            if m:
                stamps[int(m.group(1))] = float(m.group(2))
    return [start + stamps[n] for n in sorted(stamps)]


def extract_source(
    cfg: Config, source: Source, max_duration: float | None = None, force: bool = False
) -> int:
    opts = cfg.extract_options(source)
    out_dir = cfg.frames_dir(source.slug)
    csv_path = out_dir / FRAMES_CSV
    if csv_path.exists() and not force:
        n = sum(1 for _ in csv_path.open(encoding="utf-8")) - 1
        print(f"[{source.slug}] already extracted ({n} frames), use --force to redo")
        return n
    if not source.path.exists():
        raise SystemExit(f"[{source.slug}] film not found: {source.path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.jpg"):
        old.unlink()

    total = probe_duration(source.path)
    start = float(opts["skip_start_s"])
    duration = max(0.0, total - start - float(opts["skip_end_s"]))
    if max_duration:
        duration = min(duration, max_duration)
    pre = "yadif=mode=send_frame," if opts["deinterlace"] else ""
    qscale = int(opts["jpeg_qscale"])
    min_gap = float(opts["min_gap_s"])

    print(f"[{source.slug}] scene detection over {timecode(duration)} (from {timecode(start)})")
    vf = pre + scene_filter(float(opts["scene_threshold"]), min_gap, opts.get("analysis_fps"))
    scene_ts = _run_ffmpeg(
        source.path, start, duration, vf, out_dir / "scene_%06d.jpg", qscale, "scenes"
    )
    rows = [(f"scene_{i:06d}.jpg", t, "scene") for i, t in enumerate(scene_ts, start=1)]
    print(f"[{source.slug}] {len(rows)} scene frames")

    min_frames = int(opts["min_frames"] or 0)
    interval = float(opts["fallback_interval_s"] or 0)
    if len(rows) < min_frames and interval > 0:
        print(
            f"[{source.slug}] fewer than {min_frames} frames, adding one frame every {interval:g}s"
        )
        vf = pre + f"fps=1/{interval}"
        iv_ts = _run_ffmpeg(
            source.path, start, duration, vf, out_dir / "interval_%06d.jpg", qscale, "interval"
        )
        added = 0
        scene_sorted = sorted(scene_ts)
        for i, t in enumerate(iv_ts, start=1):
            name = f"interval_{i:06d}.jpg"
            if _near(scene_sorted, t, min_gap):
                (out_dir / name).unlink(missing_ok=True)
                continue
            rows.append((name, t, "interval"))
            added += 1
        print(f"[{source.slug}] +{added} interval frames")

    rows.sort(key=lambda r: r[1])
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(FRAME_FIELDS)
        for name, t, method in rows:
            w.writerow([name, source.name, str(source.path), f"{t:.3f}", timecode(t), method])
    print(f"[{source.slug}] {len(rows)} frames -> {out_dir}")
    return len(rows)


def _near(sorted_ts: list[float], t: float, gap: float) -> bool:
    import bisect

    i = bisect.bisect_left(sorted_ts, t)
    return any(0 <= j < len(sorted_ts) and abs(sorted_ts[j] - t) < gap for j in (i - 1, i))


def read_frames(cfg: Config, slug: str) -> list[dict[str, str]]:
    path = cfg.frames_dir(slug) / FRAMES_CSV
    if not path.exists():
        raise SystemExit(f"[{slug}] no frames yet, run 'mosaic extract' first")
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))
