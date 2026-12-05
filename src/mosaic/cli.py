"""Command line: one sub-command per pipeline step, all sharing one YAML config."""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

from . import version
from .config import Config, describe_layout, list_projects
from .jobs import catch_break

if TYPE_CHECKING:
    import numpy as np

    from .config import Layout
    from .matching import Target


def _grid(text: str) -> tuple[int, int]:
    m = re.fullmatch(r"(\d+)x(\d+)", text)
    if not m:
        raise argparse.ArgumentTypeError("grid must look like 20x12 (columns x rows)")
    return int(m.group(1)), int(m.group(2))


def _target(cfg: Config, override: str | None) -> Path:
    value = override or cfg["render"]["target"]
    if not value:
        raise SystemExit("no target image: set render.target in the config or pass --target")
    path = cfg.resolve(value)
    if not path.exists():
        raise SystemExit(f"target image not found: {path}")
    return path


def cmd_info(cfg: Config, args: argparse.Namespace) -> None:
    layout = cfg.layout(args.grid)
    print(describe_layout(layout))
    from .prepare import tile_summary

    tile_summary(cfg, layout)


def cmd_extract(cfg: Config, args: argparse.Namespace) -> None:
    from .extract import extract_source

    for src in cfg.sources(args.film):
        if src.is_photos:
            print(f"[{src.slug}] photos need no extract: prepare reads them from {src.path}")
            continue
        extract_source(cfg, src, args.max_duration, args.force)


def cmd_prepare(cfg: Config, args: argparse.Namespace) -> None:
    from .prepare import prepare_source, tile_summary

    layout = cfg.layout()
    print(describe_layout(layout))
    for src in cfg.sources(args.film):
        prepare_source(cfg, src, layout)
    tile_summary(cfg, layout)


def cmd_index(cfg: Config, args: argparse.Namespace) -> None:
    from .index import build_source

    total = sum(build_source(cfg, src, args.force) for src in cfg.sources(args.film))
    print(f"index holds {total} tiles")


def _match(cfg: Config, args: argparse.Namespace):
    from .index import load_index
    from .matching import assign, describe, load_target

    layout = cfg.layout(args.grid)
    print(describe_layout(layout))
    index = load_index(cfg, (layout.tile_w_px, layout.tile_h_px))
    path = _target(cfg, args.target)
    target = load_target(path, layout, index.grid, cfg.target_crop(path))
    if not target.crop.is_default:
        c = target.crop
        print(f"target crop    centre {c.cx:.2f}, {c.cy:.2f}, zoom {c.zoom:.2f}")
    r = cfg["render"]
    a = assign(
        target,
        index,
        r["max_uses_per_tile"],
        int(r["min_distance_cells"]),
        int(r["candidates"]),
        int(r["seed"]),
        float(r["same_shot_s"]),
    )
    print(f"library        {len(index)} tiles")
    print(describe(a, len(index)))
    return layout, index, target, a


def _out_dir(cfg: Config, args: argparse.Namespace) -> Path:
    return cfg.resolve(args.out) if args.out else cfg.output_dir


def cmd_coverage(cfg: Config, args: argparse.Namespace) -> None:
    from .coverage import analyse

    layout, _, target, a = _match(cfg, args)
    analyse(target, layout, a, cfg["coverage"], _out_dir(cfg, args))


def cmd_render(cfg: Config, args: argparse.Namespace) -> None:
    from .coverage import analyse
    from .render import render

    layout, index, target, a = _match(cfg, args)
    out = _out_dir(cfg, args)
    render(cfg, layout, target, index, a, out, keep_raw=args.keep_raw)
    if not args.no_coverage:
        analyse(target, layout, a, cfg["coverage"], out)


def _scout_target(
    cfg: Config, override: str | None, grid_size: tuple[int, int] | None
) -> tuple[Layout, Target, np.ndarray]:
    """The target and the library's best ΔE per cell, as ``scout`` compares with."""
    import numpy as np

    from .index import index_path, load_index
    from .matching import best_delta, load_target
    from .scout import NO_LIBRARY_DELTA_E

    layout = cfg.layout(grid_size)
    path = _target(cfg, override)
    target = load_target(path, layout, int(cfg["index"]["grid"]), cfg.target_crop(path))
    flat = target.features.reshape(-1, target.features.shape[-1])
    if any(index_path(cfg, s.slug).exists() for s in cfg.mosaic_sources()):
        index = load_index(cfg)
        library_best = best_delta(flat, index.features)
        print(f"library        {len(index)} tiles; target {path.name}")
    else:  # the first film: compared with nothing
        library_best = np.full(len(flat), NO_LIBRARY_DELTA_E)
        print(f"library        empty; target {path.name}")
    return layout, target, library_best


def cmd_scout(cfg: Config, args: argparse.Namespace) -> None:
    from .scout import contact_sheet, report, scout_film

    layout, target, library_best = _scout_target(cfg, args.target, args.grid)
    results = []
    for video in args.videos:
        video = Path(video).expanduser()
        if not video.is_file():
            print(f"{video}: not found, skipped")
            continue
        results.append(
            scout_film(cfg, video, layout, target, library_best, args.samples,
                       (args.skip_start, args.skip_end), args.deinterlace, args.range)
        )  # fmt: skip
    print()
    print(report(results, args.samples, args.range, args.top))
    print(
        "\nAn estimate: even time steps instead of scene changes, no sharpness filter or dedupe,\n"
        "and the best possible match like coverage_library.jpg, before the repetition rules."
    )
    if args.sheet:
        out = (cfg.resolve(args.out) if args.out else cfg.output_dir) / "scout"
        out.mkdir(parents=True, exist_ok=True)
        for r in results:
            sheet = contact_sheet(r)
            if sheet is not None:
                sheet.save(out / f"{r.path.stem}.jpg", quality=88)
                print(f"sheet          {out / (r.path.stem + '.jpg')}")


def cmd_profile(cfg: Config, args: argparse.Namespace) -> None:
    import numpy as np

    from .config import slugify
    from .index import index_path, load_index, mean_lab
    from .profile import Profile, profile, report, save_bars
    from .scout import sample_film

    every = cfg.sources()
    films, videos = [], []
    for arg in args.films or []:
        path = Path(arg).expanduser()
        src = next((s for s in every if arg in (s.name, s.slug)), None)
        if src is not None:
            films.append(src)
        elif path.is_file():
            videos.append(path)
        else:
            raise SystemExit(f"{arg}: neither a source in the config nor a video file")
    if not args.films:
        films = every  # switched-off films included: they are in the library
    films = list({s.slug: s for s in films}.values())  # named twice, shown once

    profiles: list[Profile] = []
    slugs: list[str] = []
    indexed = [s for s in films if index_path(cfg, s.slug).exists()]
    index = load_index(cfg, sources=indexed) if indexed else None
    tile_slugs = np.array(index.slugs if index else [], dtype=object)
    for src in films:
        note = "switched off" if not src.enabled else ""
        if src not in indexed:
            p = Profile(src.name, 0, note=note, error="not indexed, run 'mosaic index'")
        else:
            assert index is not None
            p = profile(src.name, index.mean_lab[tile_slugs == src.slug], note=note)
        profiles.append(p)
        slugs.append(src.slug)
    if videos:
        layout = cfg.layout()
        for video in videos:
            r = sample_film(
                cfg, video, layout, args.samples, (args.skip_start, args.skip_end),
                args.deinterlace,
            )  # fmt: skip
            if r.error:
                p = Profile(video.name, 0, estimate=True, error=r.error)
            else:
                labs = np.array([mean_lab(np.asarray(s.tile)) for s in r.usable])
                p = profile(video.name, labs.reshape(-1, 3), estimate=True)
            profiles.append(p)
            slugs.append(slugify(video.stem))
    print(report(profiles, args.range, args.top))
    print(
        "\nShares count tiles by their mean colour: a film that has a colour range need not"
        "\nmatch every cell of it, which is what 'scout' answers for a target. Tiles come from"
        "\nscene changes, so a setting with many short cuts weighs more."
    )
    if any(p.estimate for p in profiles):
        print("(*) estimated from samples taken like 'scout' does, not from extracted tiles.")
    if args.image:
        out = (cfg.resolve(args.out) if args.out else cfg.output_dir) / "profile"
        for path in save_bars(profiles, out, slugs):
            print(f"bars           {path}")


def cmd_catalog(cfg: Config, args: argparse.Namespace) -> None:
    from . import profile as prof
    from .catalog import scan, to_profile

    if not cfg.catalog_dirs:
        raise SystemExit("no catalog folders: set paths.catalog_dirs in config.yaml")
    if args.samples < 1:
        raise SystemExit("--samples must be at least 1")
    result = scan(cfg, args.samples, update=not args.no_scan)
    for folder in result.unreachable:
        print(f"{folder}: not reachable, listed from the catalog")
    films = len(result.entries) + result.missing
    print(
        f"catalog        {films} film(s) in {len(cfg.catalog_dirs)} folder(s), "
        f"{result.sampled} sampled now"
        + (f", {result.missing} not sampled yet (--no-scan)" if result.missing else "")
    )
    if args.no_list:
        return
    limit = args.limit or None
    if args.match:
        _catalog_match(cfg, args, result.entries, limit)
        return
    profiles = [to_profile(e) for e in result.entries]
    if args.range:
        profiles.sort(key=lambda p: (p.error is not None, -p.share(args.range)))
    print()
    print(prof.report(profiles[:limit], args.range, args.top))
    print(
        "\nEstimated from samples taken like 'scout' does. Shares count samples by their mean"
        "\ncolour: a film that has a colour range need not match every cell of a target;"
        "\n--match ranks the films for the project's target."
    )


def _catalog_match(cfg: Config, args: argparse.Namespace, entries: list, limit: int | None) -> None:
    """The films that would make cells of the target better than the mosaic does now."""
    import numpy as np

    from .catalog import candidates, pool, report_candidates, tiles_per_film
    from .coverage import cell_colours
    from .index import index_path
    from .matching import load_target
    from .scout import NO_LIBRARY_DELTA_E

    if any(index_path(cfg, s.slug).exists() for s in cfg.mosaic_sources()):
        _, index, target, a = _match(cfg, argparse.Namespace(grid=None, target=args.target))
        delta, max_uses, per_film = a.delta.reshape(-1), a.max_uses, tiles_per_film(index.slugs)
    else:  # the first film: every cell is missing
        layout, path = cfg.layout(), _target(cfg, args.target)
        target = load_target(path, layout, int(cfg["index"]["grid"]), cfg.target_crop(path))
        delta = np.full(layout.cells, NO_LIBRARY_DELTA_E)
        max_uses, per_film = cfg["render"]["max_uses_per_tile"], tiles_per_film([])
        print(f"library        empty; target {path.name}")
    flat = target.features.reshape(-1, target.features.shape[-1])
    _, names = cell_colours(target)
    words = [w.lower() for w in args.range or []]
    idx = [i for i, n in enumerate(names) if not words or any(w in n for w in words)]
    if not idx:
        raise SystemExit("the target has no cells in these colour ranges")
    current = delta[idx]
    scope = " of these ranges" if words else ""
    print(f"cells          {len(idx)}{scope}, mean ΔE {current.mean():.1f} in the mosaic now")
    # Films the mosaic uses already add nothing new; switched-off ones are candidates.
    used = {s.slug for s in cfg.mosaic_sources()}
    p = pool([e for e in entries if e.library_slug not in used], int(cfg["index"]["grid"]))
    found = candidates(p, flat[idx], current, max_uses, per_film)
    print(f"\n{len(found)} of {len(p.entries)} film(s) would improve cells{scope}")
    if not found:
        print("None of them would make a cell better by at least 5 ΔE.")
    if p.other_grid:
        print(f"{p.other_grid} film(s) were sampled for another index.grid: run 'mosaic catalog'")
    if found:
        print()
        print(report_candidates(found[:limit], [names[i] for i in idx], args.top))
    print(
        "\nAn estimate: a sample counts where it is at least 5 ΔE better than the tile the"
        "\nmosaic places there now, after the repetition rules, and a film for no more cells"
        "\nthan its matching samples could fill as tiles."
    )


def cmd_projects(cfg: Config, args: argparse.Namespace) -> None:
    """Every project next to config.yaml; the active one marked with *."""
    for slug in list_projects(cfg.base_dir):
        try:
            p = Config.load(cfg.path, slug)  # type: ignore[arg-type]
        except SystemExit as exc:
            print(f"  {slug:<20} cannot be read: {exc}")
            continue
        w, target = p["wallpaper"], p["render"]["target"]
        mark = "*" if slug == cfg.active else " "
        off = f" · {len(p.films_off)} film(s) off" if p.films_off else ""
        photos = " · photos" if p.photos_enabled else ""
        print(
            f"{mark} {slug:<20} {Path(target).name if target else 'no target'} · "
            f"{w['width_mm']:g} × {w['height_mm']:g} mm at {w['dpi']:g} dpi{off}{photos}"
        )
    print(f"(* active, named in {cfg.path.name if cfg.path else 'config.yaml'}; "
          "-p NAME runs a step for another)")  # fmt: skip


def cmd_ui(cfg: Config, args: argparse.Namespace) -> None:
    from .ui import serve

    if args.project:
        from .config import save_project_choice

        save_project_choice(Path(args.config), cfg.project or args.project)
    serve(Path(args.config), args.port, not args.no_browser, args.preview_width)


class _Version(argparse.Action):
    """``--version``, asking git only when it is given, not on every command."""

    def __init__(self, option_strings: list[str], dest: str, **kwargs: object) -> None:
        super().__init__(option_strings, dest, nargs=0, default=argparse.SUPPRESS, **kwargs)

    def __call__(self, parser: argparse.ArgumentParser, *args: object) -> None:
        print(f"mosaic {version.current()}")
        parser.exit()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="mosaic", description=__doc__)
    p.add_argument("--version", action=_Version, help="show the version and the commit, then exit")
    p.add_argument(
        "-c", "--config", default="config.yaml", help="YAML config (default: %(default)s)"
    )
    p.add_argument(
        "-p",
        "--project",
        help="project in projects/ to use (default: the one config.yaml names); "
        "extract, prepare and index share the library, prepare cuts for its wallpaper",
    )
    sub = p.add_subparsers(dest="command", required=True)

    def film_arg(sp: argparse.ArgumentParser) -> None:
        sp.add_argument(
            "--film",
            action="append",
            help="only this source (name or slug, 'photos' for the photo folder), repeatable",
        )

    def match_args(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--target", help="target image (overrides render.target)")
        sp.add_argument(
            "--grid", type=_grid, help="test grid COLSxROWS instead of the full wallpaper"
        )
        sp.add_argument("--out", help="output directory (default: <paths.output_dir>/<project>)")

    sp = sub.add_parser("info", help="show the derived grid and tile counts")
    sp.add_argument("--grid", type=_grid)
    sp.set_defaults(func=cmd_info)

    sp = sub.add_parser("extract", help="step 1: extract frames with ffmpeg")
    film_arg(sp)
    sp.add_argument("--max-duration", type=float, help="only the first N seconds (for tests)")
    sp.add_argument(
        "--force", action="store_true", help="re-extract films that already have frames"
    )
    sp.set_defaults(func=cmd_extract)

    sp = sub.add_parser("prepare", help="step 2: crop, filter and dedupe tiles")
    film_arg(sp)
    sp.set_defaults(func=cmd_prepare)

    sp = sub.add_parser("index", help="step 3: build the colour index (incremental)")
    film_arg(sp)
    sp.add_argument("--force", action="store_true", help="rebuild even if up to date")
    sp.set_defaults(func=cmd_index)

    sp = sub.add_parser("coverage", help="heatmap of colours the library cannot match")
    match_args(sp)
    sp.set_defaults(func=cmd_coverage)

    sp = sub.add_parser("render", help="step 4: render the mosaic and all outputs")
    match_args(sp)
    sp.add_argument("--keep-raw", action="store_true", help="keep the raw canvas in the work dir")
    sp.add_argument("--no-coverage", action="store_true", help="skip the coverage analysis")
    sp.set_defaults(func=cmd_render)

    sp = sub.add_parser(
        "scout", help="estimate which missing colours a film would add, before extracting it"
    )
    sp.add_argument("videos", nargs="+", help="video files; they need not be in the config")
    match_args(sp)
    sp.add_argument(
        "--samples", type=int, default=200, help="frames sampled per film (default: %(default)s)"
    )
    sp.add_argument(
        "--range",
        action="append",
        help="rank only by colour ranges containing this word, e.g. green; repeatable",
    )
    sp.add_argument("--skip-start", type=float, help="seconds left out at the start")
    sp.add_argument("--skip-end", type=float, help="seconds left out at the end")
    sp.add_argument("--deinterlace", action="store_true", help="for interlaced TV recordings")
    sp.add_argument("--top", type=int, default=6, help="colour ranges shown per film")
    sp.add_argument(
        "--sheet", action="store_true", help="save the most helpful samples to <out>/scout/"
    )
    sp.set_defaults(func=cmd_scout)

    sp = sub.add_parser("profile", help="which colour ranges each film supplies, no target")
    sp.add_argument(
        "films",
        nargs="*",
        help="films of the library (name or slug) or video files to estimate from samples; "
        "default: the whole library",
    )
    sp.add_argument(
        "--range",
        action="append",
        help="rank by the share of colour ranges containing this word, e.g. green; repeatable",
    )
    sp.add_argument("--top", type=int, default=6, help="colour ranges shown per film")
    sp.add_argument(
        "--samples", type=int, default=200, help="frames sampled per video (default: %(default)s)"
    )
    sp.add_argument("--skip-start", type=float, help="seconds left out at a video's start")
    sp.add_argument("--skip-end", type=float, help="seconds left out at a video's end")
    sp.add_argument("--deinterlace", action="store_true", help="for interlaced TV recordings")
    sp.add_argument("--image", action="store_true", help="save a bar per film to <out>/profile/")
    sp.add_argument("--out", help="output directory (default: <paths.output_dir>/<project>)")
    sp.set_defaults(func=cmd_profile)

    sp = sub.add_parser(
        "catalog", help="colours of every film in paths.catalog_dirs, sampled once and kept"
    )
    sp.add_argument(
        "--samples",
        type=int,
        default=60,
        help="frames sampled per film; films with fewer are sampled again (default: %(default)s)",
    )
    sp.add_argument(
        "--range",
        action="append",
        help="rank by colour ranges containing this word, e.g. blue; repeatable",
    )
    sp.add_argument(
        "--match",
        action="store_true",
        help="rank by the cells of the project's target each film would make better",
    )
    sp.add_argument("--target", help="target image for --match (overrides render.target)")
    sp.add_argument("--top", type=int, default=6, help="colour ranges shown per film")
    sp.add_argument("--limit", type=int, default=0, help="films shown (default: all)")
    sp.add_argument(
        "--no-scan", action="store_true", help="sample nothing, list what the catalog holds"
    )
    sp.add_argument(
        "--no-list", action="store_true", help="sample what is new, list nothing (for the page)"
    )
    sp.set_defaults(func=cmd_catalog)

    sp = sub.add_parser("projects", help="list the projects, the active one marked")
    sp.set_defaults(func=cmd_projects)

    sp = sub.add_parser("ui", help="local web page to tune the settings with a live preview")
    sp.add_argument("--port", type=int, default=8765, help="(default: %(default)s, 0 = any)")
    sp.add_argument("--no-browser", action="store_true", help="do not open the browser")
    sp.add_argument(
        "--preview-width", type=int, default=2400, help="preview width in px (default: %(default)s)"
    )
    sp.set_defaults(func=cmd_ui)
    return p


def main(argv: list[str] | None = None) -> None:
    # A console or pipe that is not UTF-8 (Windows) prints ? for ΔE and ×, not a traceback.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    catch_break()  # Cancel on the settings page sends Ctrl-Break on Windows
    args = build_parser().parse_args(argv)
    cfg_path = Path(args.config)
    if not cfg_path.exists():
        sys.exit(f"config not found: {cfg_path} (copy config.example.yaml to config.yaml)")
    cfg = Config.load(cfg_path, args.project)
    t0 = time.monotonic()
    args.func(cfg, args)
    print(f"done in {time.monotonic() - t0:.0f}s")


if __name__ == "__main__":
    main()
