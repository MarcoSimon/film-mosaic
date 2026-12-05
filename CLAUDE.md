# film-mosaic

A Python CLI pipeline that builds a print-ready photo-mosaic wallpaper from film
stills: `extract` (ffmpeg) → `prepare` → `index` → `render`/`coverage`, all
reading one YAML config. Usage and the role of every step are in `README.md`;
this file only holds what is needed to work on the code.

A maintainer's machine may add personal rules in a `CLAUDE.md` of a parent
directory (commit identity, post-merge hygiene). This file holds what is
specific to this project and wins wherever the two differ.

## Language

- **Code, comments, docs, commit messages and PRs in English.** Conversation
  with the user is in German.

## Commands

- `uv sync`: environment (needs ffmpeg and libvips: `brew install ffmpeg vips`;
  Linux and Windows in `README.md` → Setup)
- `uv run pytest -q`: unit tests plus an end-to-end run on a synthetic
  ffmpeg test video (`tests/test_pipeline.py`, a few seconds)
- `uv run ruff check src tests && uv run ruff format --check src tests`
- `uv run mosaic info`: derived grid without touching any data
- `uv run mosaic ui`: settings page on http://127.0.0.1:8765/

## Things that are easy to get wrong

- **The config is a library plus a project.** `config.yaml` holds what makes
  frames, tiles and the index (`paths`, `sources`, `extract`, `prepare`,
  `index`, `tile`); `projects/<slug>.yaml` holds one mosaic (`config.PROJECT_KEYS`:
  `wallpaper`, `render`, `coverage`, `photos`, `films_off`). `Config.load` merges
  the active one (`project:` in config.yaml, or `-p`) into one `data`, so code
  reads `cfg["render"]` as before; a project key in config.yaml, or a library key
  in a project, is refused rather than silently ignored. **Writes must go to the
  right file**: `save_settings` routes dotted keys, crops and `films_off` go to
  `cfg.project_path`. A new setting belongs to the project only if it cannot
  change tiles. `cfg.output_dir` is `output/<project>/`. A config.yaml without
  `project:` is migrated on load (`migrate_config`, with a `.pre-projects` backup).
- **A film is switched off per project, by name, in `films_off`**: a list of the
  films *off*, so a film added later is on everywhere. A source with `enabled:`
  is refused after migration.
- **The photos stay in the library once prepared** (`Config.photos_in_library`:
  switched on here, or `work/tiles/photos/tiles.csv` exists), so their switch is
  live per project like a film's (`Session.mosaic(films, photos)`).
- **The UI's session keeps the library across projects.** `switch_project` and
  `_load_project` replace `cfg` only; `load_index` is called without an expected
  tile size, because projects may differ in it (`describe`'s `needs_prepare`, and
  `render`'s own check, catch it). `refresh` reloads the library when sources or
  index files changed and only the project when its file or the named project
  changed (`project_generation`). Save and apply carry `project`, and the server
  refuses values meant for a project that is no longer active. Project changes,
  like saves, are refused while a job runs; jobs run with `-p`.

- **Tiles are prepared for one pixel size.** `layout().tile_w_px/tile_h_px` is
  the largest cell; cells in `exact` mode are 0–1 px smaller and get a centre
  crop at render time. Changing dpi, tile width, aspect or `fit` means
  re-running `prepare` and `index`; `load_index` refuses a mismatch instead of
  rendering with wrong tiles. `--grid` test runs use `shrink_layout`, which
  keeps the full layout's tile size for exactly that reason.
- **The canvas never lives in RAM.** `render.assemble` writes tile rows into a
  `np.memmap` raw file in `work/render/`, libvips streams from it. Do not
  "simplify" this into one numpy array: at 349 MP that is a 1 GB allocation
  plus copies, on a 16 GB machine that also runs everything else.
- **The UI preview is a second render path.** `preview.render_preview` pastes
  thumbnails decoded once per tile (JPEG draft mode) into an in-memory array of
  a few megapixels; it ignores the 0-1 px cell differences of `exact` mode.
  Tint and matching are shared with `render`, so a change there shows in both;
  anything added to `render.assemble` (a new per-tile effect) has to be added
  to the preview too, or the UI stops showing what gets printed.
- **Preview and heatmaps have the wallpaper's shape, not the grid's.** A
  preview cell is ~10 px wide, so its rounded height drifts the image's aspect
  by up to ~5 %; `render_preview` scales the finished image to
  `width_px : height_px`. `coverage.heatmap` draws over the whole grid and
  cuts it like the print in `crop` mode. `tests/test_preview.py` holds both to
  one pixel over portrait, landscape, `exact` and `crop`.
- **The UI's wallpaper size and dpi are per request, not the prepared layout.**
  `Session.layout` is the layout the tiles were cut for (what `load_index`
  checks); `layout_for()` builds the one a request asks for, always from
  `parse_wallpaper()`, which fills in the config's dpi when a request has none.
  The dpi changes tile pixels, never the grid; `describe()` also reports which
  films' picture areas (`meta.json` `crop`) would be upscaled at that size.
  Matching and the preview work with any size because they use colour features
  and scaled thumbnails; caches of targets, thumbnails and the last match are keyed by
  layout for that reason. Only `render` needs re-prepared tiles.
- **The UI re-classifies tiles from `tiles.csv`**, through the same
  `prepare.reject_reasons` that `prepare` uses. `prepare` classifies on the
  values rounded to the 4 decimals the CSV holds, so both agree exactly; keep
  it that way when adding a filter (its measurement must go into `tiles.csv`).
- **`config.yaml` and the project files are written with ruamel.yaml**
  (`config.save_values`), never PyYAML, which would drop every comment. Reading stays on PyYAML.
- **The UI server binds to 127.0.0.1 and checks `Host` and the JSON content
  type** on every request, because it writes the config and serves files.
  Tiles are served only by the name `tiles.csv` gives them, target thumbnails
  only by a name listed in the target folder, never by a path from the URL.
  Target uploads (`POST /api/targets`) are the one non-JSON POST: a raw image
  body with an `image/*` type and an `X-Filename` header, which force a CORS
  preflight just like JSON does. The file name is reduced to a safe stem, the
  content is decoded and its format must match the type before it is saved.
- **Save and apply runs pipeline steps as subprocesses** (`jobs.JobRunner`:
  `python -m mosaic.cli -c <config> <step>`, one job at a time, own process
  group so Cancel can send SIGINT like Ctrl-C). They read the *saved* config,
  which is why saving is refused while a job runs. Progress is parsed from the
  `tqdm` lines the steps print anyway; keep a bar's `desc` free of `:` and `|`.
- **Cancel differs per platform, in `jobs.py` alone.** `_group`, `_interrupt` and
  `_kill` hold every difference: a process group with SIGINT/SIGKILL on macOS and
  Linux, `CREATE_NEW_PROCESS_GROUP` with Ctrl-Break and `taskkill /T` on Windows
  (a new group ignores Ctrl-C there, and `proc.kill()` would leave the workers
  running). Python ends a process on Ctrl-Break without `KeyboardInterrupt`, so
  `cli.main` calls `catch_break`; cleanup on interrupt therefore works alike. Steps
  run with `PYTHONUTF8=1`, because a pipe on Windows is not UTF-8 and the steps
  print `ΔE` and `×`. `tests/test_jobs.py` cancels a real step with a worker on
  every CI platform.
- **Every rename onto an existing file goes through `fileops.replace`**, never
  `os.replace` or `Path.replace`: on Windows a rename fails while another process
  holds the target open for a moment (the page reading `config.yaml` or an index
  while a step writes it), and it retries. A move that must not overwrite uses
  `fileops.move_new` (exclusive create), not `os.link`, which FAT and exFAT lack,
  nor `os.rename`, which overwrites on macOS and Linux.
- **libvips on Windows is the `pyvips-binary` wheel** (`pyvips[binary]` with a
  `win32` marker in `pyproject.toml`); macOS and Linux use the system libvips. CI
  runs ubuntu, macOS and Windows and is the only Windows test there is.
- **`prepare` deletes the tiles folder under a running UI.** While `prepare`
  or `index` runs, and after either failed (`Session.broken`), everything that
  reads tiles answers 409 (`library_busy`). After `index` the session reloads
  (`Session.reload`) when the index files changed or the library was broken,
  and bumps `generation`, which tells the page to refresh. A new step that
  changes tiles or the index must go through the same path.
- **The command line changes the library behind the UI's back** (a new film
  only comes through `extract`). `Session.refresh` compares the sources in
  `config.yaml` and the index files' mtimes with `Session._seen` and reloads;
  `GET /api/job`, which the page asks every 5 s and on focus, and `state()` call
  it. The page's own saves and jobs update `_seen`, so they never count as
  outside changes. `build_source` writes the index to `*.part.npz` and renames
  it, so a reload never reads one half written; keep any new index write atomic.
- **The target crop is one function on one path.** `matching.load_target` cuts
  the target with `imaging.crop_box` (centre and zoom from `config.TargetCrop`)
  for render, coverage, the preview and the heatmaps alike; `center_crop_to_aspect`
  stays for tiles. The zoom is capped by `matching.max_zoom` at load time, never
  refused. Crops live in `render.target_crops` keyed by file name, which has dots,
  so they are written by `config.save_target_crops`, not `save_values`. The page
  draws the frame from the `grid_aspect` and `print` of `describe()` with the same
  formula; a change to `crop_box` has to go into `frameRect` in `ui.html` too. The
  crop is part of the target and match cache keys, and deleting a target drops its
  entry.
- **Deleting a target goes through `send2trash`**, never `unlink`, and refuses
  a target any project names; its crop is dropped from every project. Tests replace `mosaic.ui.send2trash` (fixture
  `trash`): a test run must not fill the real Trash. The target caches are keyed
  by name *and* mtime, because a deleted name can be taken by a new upload.
- **The photo folder is a source without frames.** `Config.sources()` appends
  it (name `Photos`, slug `photos`, reserved for it) when the project switches
  it on or its tiles are prepared. `prepare` reads the photos straight from `paths.photos_dir`, each one
  whole and turned upright by its EXIF orientation, with no black-bar
  detection; there is no `extract` step and no `work/frames/photos/`. Its
  `meta.json` holds the median photo's picture area (`"picture": "median
  photo"`) and a `photos_fingerprint` of the folder, which the UI compares to
  decide whether Save and apply needs the `prepare-photos` step.
- **Never follow a link in the photo folder, and never write to it.** The UI
  only switches the folder on and off; its path lives in `config.yaml` alone.
  `photos.scan` walks without `followlinks` and skips linked files, and tile
  JPEGs carry no EXIF of the photo (GPS, camera). Tests check all three; the
  README promises them.
- **Switching the photos changes the sources, not an index file.** After
  `index` the session reloads when `cfg.sources()` differs from
  `Session.sources` as well as when an index file changed.
- **A switched-off film (`films_off`) is in the library, not the mosaic.**
  `cfg.sources()` returns every source and feeds `extract`, `prepare` and
  `index`; `cfg.mosaic_sources()` drops the switched-off films and is what
  `load_index` uses by default, so `render`, `coverage` and the tile summary
  leave them out. The UI instead loads the index of *every* source and switches
  films live: `Session.mosaic` cuts a subset (`TileIndex.subset`), `assign` runs
  on it and its tile numbers are mapped back to the full index, where the
  thumbnails are kept; the last match is keyed by the set of films. A film
  switch therefore needs no reload. The page keeps the choice in its own
  `filmOn` and shows it in a panel built for a hundred films (search,
  All/None on the shown ones, per-film use from `match`'s `films`); the panel
  is rebuilt only on open, search, a new order and All/None, so a click keeps
  focus; a new match re-sorts it only while neither pointer nor focus is in the
  list (`resortFilmPanel`). The order lives in `localStorage`, not the config. The
  photo switch is live the same way once the photos are prepared.
  `config.save_films_off` writes the switch into the project, with ruamel.yaml.
- **libvips stores resolution in pixels per mm**, not dpi (`render.open_canvas`
  divides by 25.4). `tiffsave(resunit="inch")` converts on write.
- **Scene detection that finds nothing makes ffmpeg exit non-zero** ("Could not
  open encoder before EOF"). `_run_ffmpeg` treats that as zero frames so the
  interval fallback can run.
- **The index is per film and fingerprinted** by `tiles.csv`, the grid size and
  the list of tile files present, so deleting a tile by hand and re-running
  `index` drops it.
- **`scout` reuses, it does not fork.** It samples frames with one ffmpeg seek
  each (`-ss` before `-i`) and runs them through `prepare.detect_crop_grey`,
  `imaging.cover`, `prepare.reject_reasons` and `imaging.grid_features`, then
  compares with `matching.best_delta`, the same best-match `assign` uses. A new
  filter or feature in `prepare`/`index` reaches it through those functions; do
  not copy logic into `scout.py`. Sharpness and dedupe are switched off there on
  purpose: they do not carry over to 160 px samples.
- **`profile` adds no colour logic either.** Library films are counted from the
  index's `mean_lab` (`index.load_index` with every source, switched-off films
  included, as the UI does), candidates from `scout.sample_film` and the same
  `index.mean_lab`; the names are `coverage.colour_name`. A change to how a
  tile's mean colour is measured goes into `index.mean_lab` and reaches both.
- **`catalog` stores what `scout` samples, it does not sample its own way.**
  Every film of `paths.catalog_dirs` (a library key) goes through
  `scout.sample_film` once; its usable samples' features and `index.mean_lab`
  are kept per film in `work/catalog/<folder>/`, written to `*.part.npz` and
  renamed through `fileops.replace`. An entry is used again while the file's
  size and mtime, the sample count and `catalog.settings` match, so a new
  setting that changes the samples belongs in `settings`. The list is
  `profile.report`; `--match` and the settings page rank with
  `catalog.candidates`, against the ΔE the mosaic places now (`Assignment.delta`,
  after the repetition rules), not `scout`'s best-possible gain. It prefilters
  with a KD tree over each sample's raster mean, which is exact because ΔE is a
  mean of distances and never below the distance of the means; keep that if
  `matching.delta_e` changes. The page reads `paths.catalog_dirs` from disk per
  request and keeps one `catalog.Pool`, rebuilt when a store folder's mtime
  changes.
- **A page action that takes a moment locks the page and is refused twice.**
  `lockPage`/`unlockPage` in `ui.html` put an overlay over everything and make
  `.app` inert; the server takes a non-blocking lock and answers 409 to a second
  request (`Session._catalog_lock`). A new on-demand action that can take time
  gets both, not a spinner alone.
- **Adding a catalog film from the page is undone if it does not reach the index.**
  `Session.add_films` writes the sources (`config.add_sources`), puts the names on
  `films_off` of every other project (`config.edit_films_off`, which returns what
  it added) and starts `extract-films` (`extract --force`: a cancelled try may
  have left frames), `prepare-films`, `index`, the film slugs passed to the job
  (`jobs.FILM_STEPS`). `_adding` remembers what was written; a failed or
  cancelled step calls `_take_back`, and a good `index` always reloads, because
  `self.cfg` does not hold the new sources. It refuses while the library's tiles
  are cut for another size (`needs_prepare`): one film at another pixel size
  would break `load_index`.
- **Catalog scenes are opened by name, never by path.** `/api/catalog/scenes`
  takes a film name and accepts it only as a candidate of the range, so the
  only files ffmpeg opens are catalog entries of `paths.catalog_dirs`. The
  frames go back inline as `data:` URLs; there is no route that serves a file
  of a catalog folder. The frames beside a sample (`catalog.neighbours`) fill a
  film with few matching samples up to `SCENE_PICTURES` seeks, never more, so
  the request takes no longer than one with twelve samples; they are shown,
  never counted in a candidate's value.
- **Heatmap labels say `dE`, not `ΔE`:** Pillow's built-in font has no Δ or ≥
  glyph. Terminal output keeps `ΔE`.

## Data

`work/`, `output/`, `targets/`, `photos/`, `projects/` and `config.yaml` are git-ignored: films, frames,
tiles and renders are local and large (one film ≈ 200 MB of frames and tiles,
one full render ≈ 1.4 GB plus a 1 GB temporary canvas).

## Workflow

- **Branch and PR for every change**, squash-merged after sign-off and a green
  CI. The one exception: a change whose file list is exclusively `*.md` may go
  straight onto `main`. "Exclusively" is literal; check `git diff --name-only`.
- **CI** (`.github/workflows/ci.yml`) runs lint and tests on pull requests to
  `main` only; a direct push gets no CI signal.
- **Commit messages:** Conventional Commits (`feat:`, `fix:`, `docs:`, `chore:`),
  English, imperative, with a body that says why.
- **Every `feat` or `fix` PR raises the version** in `pyproject.toml` in the same
  PR, then `uv lock`: `feat` the minor (0.17.0 → 0.18.0), `fix` the patch
  (0.17.0 → 0.17.1); `docs`, `chore`, `test` and `ci` leave it. A breaking change
  raises the minor too while the version is below 1.0. 0.17.0 (#35) is the
  version the history from 0.1.0 counts up to by this rule; there are no tags,
  the settings page and `mosaic --version` show the commit beside it
  (`version.py`). Two open PRs that both raise it conflict on purpose: the one
  merged second rebases and takes the next number.
