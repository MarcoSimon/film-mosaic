# film-mosaic

**Turn the films you love into a wall.** film-mosaic takes your own video files
and a target image, cuts the films into thousands of stills and rebuilds the image
from them, one scene per tile, at any size and resolution you set for print, such
as the 4 x 2.7 m wallpaper at 150 dpi below, delivered as ready-to-hang strips.
From across the room you see the picture; up close, every tile is a moment from a
film.

![The demo mosaic: an old oak on a sunny meadow under a blue sky, assembled from 5,360 tiles cut from four Blender open movies](docs/images/wall.jpg)

*The demo wall, 4 x 2.7 m at 150 dpi (377 megapixels), made from four open movies
of the Blender Foundation ([credits below](#demo-images)).*

It runs locally on an ordinary laptop (macOS, Linux or Windows), with a settings
page in the browser that shows a live preview while you tune it.

## What it does

<img align="right" width="300" src="docs/images/zoom.jpg" alt="The same spot three times: the whole wall with a frame around the foot of the trunk; that section, with some two hundred recognisable film stills; nine tiles at full resolution from Big Buck Bunny, Tears of Steel and Elephants Dream">

- **Finds the stills for you.** Scene detection picks frames at the cuts, black
  bars are detected and cropped, and tiles that are too dark, blurry, low in
  contrast, near-duplicates or end credits are filtered out, each kept aside so
  you can check what was dropped.
- **Matches by colour and layout.** Every tile is described by a 3 x 3 raster of
  Lab colours, so a tile with sky on top lands where the target has sky on top.
  Repetition rules keep the same tile, and frames of the same shot, apart.
- **Shows you before it prints.** The settings page previews the whole mosaic
  within about a second of each change: wall size, resolution, the part of the
  target to use, which films are in it, how often a tile may repeat.
- **Tells you which films are missing.** Heatmaps show where the library lacks
  colours ("mid green", "light muted blue"), and `scout` estimates, in seconds and
  without extracting anything, which candidate film would fill those gaps.
- **Delivers print files.** A full-resolution TIFF, wallpaper strips with overlap
  and bleed, an A3 proof as a PDF at exact size, and a placement list naming the
  film and timestamp of every tile.
- **Stays within a laptop's memory.** The canvas, several hundred megapixels for a
  wall, is streamed through a memory-mapped file, so a full render needs about
  1 GB of RAM.
- **Mixes in your own photos** if you like, from one folder you copy them into.

<br clear="right">

## How it works

A pipeline of separate command-line steps that share one YAML configuration:

```
extract  ->  prepare  ->  index  ->  render
frames       tiles        colour      mosaic.tif, strips, preview,
(ffmpeg)     (cropped,    features    A3 proof, placement list,
             filtered,    per film    coverage heatmap
             deduped)
```

Every size is derived from the configuration: wallpaper size, print resolution and
nominal tile width/aspect give the grid, the tile pixel size and the strip layout.
The defaults (4000 x 2500 mm, 150 dpi, 60 mm tiles at 16:9) give a
67 x 74 grid of 4958 tiles and a 23622 x 14764 px (349 MP) image.

## Setup

The pipeline needs [ffmpeg](https://ffmpeg.org/) (with `ffprobe`) and
[libvips](https://www.libvips.org/), plus [uv](https://docs.astral.sh/uv/) for the
Python environment. It runs on macOS, Linux and Windows; CI tests all three.

```sh
# macOS
brew install ffmpeg vips
# Debian / Ubuntu (WSL included)
sudo apt install ffmpeg libvips-dev

uv sync                     # Python environment in .venv
cp config.example.yaml config.yaml
mkdir -p projects && cp project.example.yaml projects/default.yaml
```

On **Windows** libvips comes with the Python environment (the `pyvips-binary`
wheel), so only ffmpeg is installed by hand, e.g. `winget install Gyan.FFmpeg`;
open a new terminal afterwards so that `ffmpeg` is on the `PATH`. Then, in
PowerShell:

```powershell
uv sync
copy config.example.yaml config.yaml
mkdir projects; copy project.example.yaml projects\default.yaml
```

Paths in the YAML files take forward slashes on every platform
(`D:/Videos/my-film.mp4`). Backslashes work unquoted or in single quotes
(`'D:\Videos\my-film.mp4'`), never in double quotes, where YAML reads them as
escapes. `~` is your home folder everywhere.

`config.yaml` is the film library, `projects/default.yaml` the first mosaic
built from it (see [Several mosaics: projects](#several-mosaics-projects)). Both
are git-ignored: they hold local paths to films and target images.
Use only footage, photos and target images you have the rights to: the program
works with whatever files you give it, and what you may do with the result (print
it for your own wall, publish it, sell it) depends on those rights, not on this
tool. That includes the people in your photos: a print for your own wall is one
thing, publishing a mosaic in which they can be recognised needs their consent.
Every setting is commented in [`config.example.yaml`](config.example.yaml) and
[`project.example.yaml`](project.example.yaml); the defaults live in
[`src/mosaic/config.py`](src/mosaic/config.py).

## Your first mosaic

1. In `config.yaml`, point `sources` at a film (more films give more colours;
   start with one or two):

   ```yaml
   sources:
     - name: My Film
       path: ~/Videos/my-film.mp4
   ```

2. Create a folder `targets/`, put a target image into it and name it in
   `projects/default.yaml` (`render.target: targets/target.jpg`).
3. Turn the films into tiles; this takes minutes per film:

   ```sh
   uv run mosaic extract && uv run mosaic prepare && uv run mosaic index
   ```

4. Open the settings page, look at the preview and tune it; **Save and apply**
   renders the full mosaic into `output/default/`:

   ```sh
   uv run mosaic ui
   ```

   Or render straight from the command line with `uv run mosaic render`.

The sections below explain every step and setting in detail.

## Usage

All commands take `-c/--config` (default `config.yaml`) and `-p/--project` (default:
the project `config.yaml` names).

```sh
uv run mosaic info                      # derived grid, tile size, usable tiles so far
uv run mosaic extract                   # 1: frames of every film in `sources`
uv run mosaic prepare                   # 2: crop bars, cut tiles, filter, dedupe
uv run mosaic index                     # 3: colour index, only films that changed
uv run mosaic coverage                  #    which target colours the library lacks
uv run mosaic scout FILM...             #    which of them a film would add, before extract
uv run mosaic profile [FILM...]          #    which colour ranges each film supplies, no target
uv run mosaic catalog [--match]         #    the same for every film in paths.catalog_dirs
uv run mosaic render                    # 4: everything in output/<project>/
uv run mosaic ui                        #    tune the settings with a live preview
uv run mosaic projects                  #    the projects, the active one marked
```

### Several mosaics: projects

The film library is the expensive part (minutes and about 200 MB per film); a
mosaic built from it is cheap to try. So the settings are split in two:

- **`config.yaml` is the library**, shared by every mosaic: `paths`, `sources`,
  `extract`, `prepare`, `index` and `tile`. A change there affects every project.
- **A project, `projects/<name>.yaml`, is one mosaic**: the `wallpaper` (size and
  dpi), the target and its crops, the `render` and `coverage` settings, the films
  it leaves out (`films_off`) and whether the photos are in it. Its results go to
  `output/<name>/`, so two projects never overwrite each other.

`config.yaml` names the active project (`project: default`); every step uses it,
and `-p NAME` runs a step for another one (`uv run mosaic -p hall render`).
`extract`, `prepare` and `index` work on the library, except that `prepare` cuts
the tiles for the chosen project's wallpaper.

In the settings page, the switcher at the top changes the project: the page loads
its values and matches again at once, without loading the library again. Switching
with unsaved changes asks whether to save or discard them. **New …** works like
"Save as": the new project starts with the values on the page, unsaved ones too,
and the old one stays as last saved. **Rename …** renames its output folder too;
**Delete** moves the project file to the Trash and keeps its output folder. The
last project cannot be deleted, and none of this works while a job runs. **Save**
writes a project's values into its file and the filters, marked *shared by all
projects*, into `config.yaml`.

Tiles are cut for one pixel size. A project with another wallpaper size or dpi
previews at once, but its full render needs `prepare` and `index` first (**Save and
apply** runs them, and `mosaic render` refuses tiles of the wrong size); switching
back to the other project then needs them again. All projects pick their target
from the one target folder (`paths.target_dir`, `targets/` by default); a target
that any project uses cannot be deleted.

A `config.yaml` from before projects is migrated the first time it is loaded: its
mosaic settings move, comments and all, into `projects/default.yaml`, a film with
`enabled: false` goes onto that project's `films_off`, and the old file is kept as
`config.yaml.pre-projects`. Renders already in `output/` stay where they are; from
then on they go to `output/default/`.

### Tuning the settings

```sh
uv run mosaic ui                        # opens http://127.0.0.1:8765/ in the browser
```

A local page with the wallpaper size and print resolution, a switch per film and
one for your own photos, the matching and render settings (target image, use limit incl.
unlimited, minimum distance, same shot, candidates, tint, seed) and the `prepare` filters.

Under the heading the page shows the build it runs, e.g. `v0.17.0 · 0257845`: the
version and the commit, read when the server started (`+changes` if the checkout
had uncommitted changes then). Once the checkout has moved on, a pull or a merge,
it adds **restart to update**: the server keeps running the code it loaded until
it is restarted. `uv run mosaic --version` prints the same build.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/settings-dark.jpg">
  <img src="docs/images/settings.jpg" alt="The settings page: wall size, resolution, films and target image on the left; the preview of the oak made of film stills on the right, with the figures above it: 854 of 1,530 tiles used, mean ΔE 23.5">
</picture>

The mosaic always has the wallpaper's format. The sidebar shows the active target
with a red frame of that format: the part that becomes the mosaic, everything
outside it darkened. Drag the frame to move it; drag a corner, scroll or pinch over
it, or use the **Zoom** slider to make it smaller (the format stays locked). Once
the frame has focus, the arrow keys move it (Shift for larger steps) and `+`/`-`
zoom; **Reset** centres it at full size again. The preview follows live. Each
target keeps its own frame, saved in the project under `render.target_crops` by
file name, and `mosaic render` and `mosaic coverage` cut the target there too. The
zoom stops where the frame would have fewer target pixels than matching samples
(`index.grid` per cell), so the cells never get upscaled, blurry colours. The frame
is stored as centre and zoom, so after a change of the wall's size or format the
same subject stays in the middle and the frame takes the new shape. **Fit height to
the target's format** sets the height so nothing is cut. A new size previews live, because
matching only needs the tiles' colours; if it changes the tile size in pixels,
the full render needs `prepare` and `index` first (the page says so, and **Save and
apply** runs them).

**Resolution** offers 72, 100, 150 and 300 dpi, each labelled with the
megapixels it gives at the current size, and **Custom…** for any value from 25 to
600 dpi (a saved value outside the list opens there). 72–100 dpi suit a screen
wallpaper or a wall seen from afar, 150 dpi a print seen up close. The resolution
changes the pixels, not the grid: the preview stays the same, but every tile is
re-cut at the new size. Pixels grow with the square of the dpi, so 300 dpi is four
times the 150 dpi render and canvas (about 5.6 GB plus 4 GB on the default wall).

The page also says up to which resolution the films give sharp tiles: a tile
larger than a film's picture area (black bars cropped, from `meta.json`) is
upscaled from it and looks soft in print, and the page names the films and by how
much. `prepare` prints the same warning. Closing or reloading the page with
changes that were neither saved nor applied asks first. Stopping the server with
Ctrl-C does not: it cannot know what the page has not saved yet, so save before
you stop it.

Clicking the preview enlarges it in the page: a click zooms to full size, ← and →
switch between preview and heatmaps, Esc closes. **Change …** below the active target image opens a gallery
of every image in the target folder (`paths.target_dir`, `targets/` by default) to pick
another. A new one is added by dropping it anywhere on the page or choosing it in
the file dialog (JPEG, PNG, TIFF or WebP). The × on an image in the gallery
moves it to the system Trash (the Recycle Bin on Windows) after a few seconds,
during which Undo keeps it; restoring it from there later brings it back centred, because deleting it also drops its
frame from every project. The target the project saved has no ×, and the server
refuses one another project uses. It is
copied into that folder and never overwrites another image there. After each change it shows, within about a second, a downscaled preview
of the whole wallpaper, both coverage heatmaps, the missing colour ranges and the
summary numbers (tiles used, max uses, mean/median/95 % ΔE, best possible ΔE).

Below the missing colour ranges, folded away, are the target's other colour
ranges, with the ΔE the mosaic reaches there and how often their tiles repeat.
Once `mosaic catalog` has sampled a folder of films, a click on any range lists
the catalog films that would make it better, best first: the same estimate as
`mosaic catalog --match`, for the mosaic the page shows, its switched-off films
included: *Switch on* puts one into the mosaic like its box under Films (unsaved
until you Save) and searches the range again. *Scenes* shows what in a film it
is: the frames of its samples that improve the range most (up to 12, outlined),
read from the film again, so its drive must be attached. A film that matches
with only a few samples also shows the frames 2 and 4 seconds beside them,
mostly the same shot, up to about 12 pictures in all; those are only shown,
not measured. Tick films and *Add the ticked
films to the library* to take them in: each gets a name for `sources` (proposed
from its file name, editable), is switched on in this project and listed under
`films_off` in every other one, so their mosaics stay as they were, and a job
extracts, prepares and indexes them, with progress and Cancel like Save and
apply. A job that fails or is cancelled takes the films out of `config.yaml`
and the projects again. *Update catalog* samples the films that are new in the
catalog folders, like `mosaic catalog`. The page stays locked while a search or the scenes run (usually under a
second), so clicks cannot pile up requests, and the server refuses a second one
meanwhile. Catalog folders added to `config.yaml` count without a restart.

The filter controls recount from `tiles.csv` how many tiles each threshold keeps
or rejects per film, with samples of the rejected and newly kept tiles: up to
eight per reason, the tiles the new values move first, taken from the films in
turn. The
table lists the films whose usable tiles the values change, largest change
first, and the photos; with many films the unchanged rest folds away behind
"Show all N films". Switched-off films are still prepared, so they appear there
too, marked "off". A row is tinted under the pointer, and a click or tap keeps it
tinted (again to clear), so the eye can follow a film across to its numbers.

Every slider has a small mark where its built-in default lies (the values of
`src/mosaic/config.py`), and a slider moved off it shows **↺ value** beside its
number, which puts back that one slider. **Defaults** in the heading of
*Matching & render* and of *Prepare filters* puts back the whole section (not
seed, target or wallpaper size). Like any slider move it is not saved until
**Save**, so leaving the project unsaved discards it again; saved defaults of the
filters cut the tiles of every project, like any other filter change. The filter controls do not change the library: the preview keeps using the current index until
`prepare` and `index` have run again.

**Save** writes the chosen values into the project file, and the filters into
`config.yaml`, keeping their comments, and runs nothing. **Save and apply** saves and then runs the steps
the saved values need, one after the other, with progress in the page:
`prepare` + `index` when the tile size or the set of usable tiles changes, then
the full `render` into `output/<project>/`. Because `prepare` replaces every tile, the
page asks first and names the reason; while `prepare` and `index` run, the
preview pauses, and it picks up the new library by itself afterwards. A
cancelled or failed `prepare` leaves the preview paused until the next Save and
apply. A job can be cancelled like Ctrl-C on the command line; `extract` (new
films) stays on the command line, and an open page picks up what it adds (see
[Adding a film](#adding-a-film)). The server listens on 127.0.0.1 only; `--port`,
`--no-browser` and `--preview-width` change its defaults.

### Test on a small piece first

```sh
uv run mosaic extract --max-duration 300 --force   # first 5 minutes only
uv run mosaic prepare && uv run mosaic index
uv run mosaic render --grid 20x12 --out output/test
```

`--grid COLSxROWS` renders a small piece of the wallpaper with exactly the real
tile size, so the same prepared tiles serve both. Run `extract --force` without
`--max-duration` afterwards for the whole film.

### Choosing a film before adding it

`coverage` names the colour ranges the library lacks ("mid green", "light muted
blue"). `scout` estimates, within seconds per film, which candidate would supply
them, without extracting anything:

```sh
uv run mosaic scout ~/Movies/candidate1.mp4 ~/Movies/candidate2.mkv --range green --range blue
```

```
candidate1.mp4   183 of 200 samples usable · 1:52 h · 9 s · gain 2,410
    mid green                    212 of 348   poorly covered cells improved   mean ΔE  31 →  14
    light muted blue              12 of 22    poorly covered cells improved   mean ΔE  24 →  21
candidate2.mkv   …
```

It samples 200 frames evenly over each film (`--samples`), leaving out at least
the first 2 and the last 8 minutes for titles and credits (`--skip-start`,
`--skip-end`, or the film's own `skip_start_s`/`skip_end_s` if it is listed in
`sources`). It treats them like tiles: the same black-bar detection, crop and
filters as `prepare`, the same colour features as `index`. For every cell of the
target it then compares the library's best tile with the best of library plus
samples. A cell counts as improved when it is poorly covered (ΔE above
`coverage.bad_delta_e`) and gets at least 5 ΔE better. The films are ranked by
that gain, over the ranges named with `--range` (a word of the range's name;
repeatable) or over all of them. `--sheet` saves the samples that help the most
to `output/<project>/scout/<film>.jpg`, to see *what* in the film it is; `--deinterlace` is
for TV recordings. The film does not need to be in `config.yaml`, and nothing is
written to `work/`.

It is an estimate, and meant as one:

- `extract` picks scene changes, `scout` even time steps: both cover the film,
  but the counts differ.
- The samples are small, so the sharpness filter and dedupe are left out.
- It is the *best possible* match, like `coverage_library.jpg`. What the
  repetition rules leave of it in the mosaic is not part of it.
- A sample stands for a scene: "212 cells improved" means the film has these
  colours, not that it adds 212 tiles.

### What each film supplies

`scout` asks which film fills the gaps of *one* target. `profile` asks the other
way round, without a target: which colour ranges does each film supply at all?
That helps to choose films for a library that serves several targets, or to see
what the library is short of before a target is chosen.

```sh
uv run mosaic profile                           # every film of the library
uv run mosaic profile --range green             # ranked by their share of green
uv run mosaic profile Domino ~/Movies/new.mkv   # a library film and a candidate
```

```
Domino            1,582 tiles   dark muted yellow 17 % · mid muted yellow 14 % · mid muted green 14 % · …
GoldenEye         1,258 tiles   black / dark grey 71 % · grey 11 % · dark muted blue 3 % · …
new.mkv (*)         183 usable samples   mid muted blue 22 % · grey 17 % · …
```

The tiles are counted over the same named colour ranges `coverage` and `scout`
report. Films of the library are read from their index, switched-off films
included, which takes about a second; only usable tiles count. A video file is
profiled from the samples `scout` would take (same options: `--samples`,
`--skip-start`, `--skip-end`, `--deinterlace`) and marked `(*)` as an estimate.
`--range` (a word of the range's name; repeatable) ranks the films by their
share of tiles in those ranges and shows the tile count. `--image` saves a bar per
film in the colours of its ranges to `output/<project>/profile/<film>.png`.

What it does not say:

- Each tile counts by its **mean** colour: a tile half lawn, half sky is one
  mixed tone. A profile says whether a film *has* green, not whether it matches
  a given cell; that is what `scout` answers, for a target.
- Shares count tiles, and tiles come from scene changes: a film with many short
  cuts in one setting weighs that setting more.

### Every film in a folder: the catalog

`scout` and `profile` take the films you name. `catalog` takes every film in the
folders listed in `config.yaml`, so a collection of hundreds of films can be
searched for the colours a target needs:

```yaml
paths:
  catalog_dirs: [/Volumes/Films, ~/Movies]   # subfolders included
```

```sh
uv run mosaic catalog                          # sample what is new, list every film's colours
uv run mosaic catalog --range blue --limit 20  # the 20 films with the most blue
uv run mosaic catalog --match --limit 20       # the 20 that add most to the project's target
uv run mosaic catalog --no-scan --match        # from the catalog alone, drive not attached
```

Sampling is the slow part, about 3 s per film, and it does not depend on the
target. So `catalog` samples each film once, like `scout` (60 frames by default,
`--samples`), and keeps the usable samples in `work/catalog/`. A later run
samples only what is new: a film whose file changed, a run that asks for more
samples than a film was sampled with, or settings that change the samples
(`index.grid`, the tile shape, the crop and filters of `prepare`). A film that
leaves the folder leaves the catalog; a film that cannot be read is noted and not
tried again until its file changes. An interrupted run keeps every film it has
finished.

Without `--match` the list is `profile`'s, estimated from the samples and ranked
with `--range`. `--match` asks what each film would add to the project's mosaic
(`--target` for another image), over the cells of the colour ranges named with
`--range`, or all of them:

```
The Beyond (2018) HD.mp4        287 cells better   ΔE  25 →  18   2 of 59 samples · 1:32 h
    light blue 369
```

A sample counts for a cell when it is at least 5 ΔE better than the tile the
mosaic places there *now*, after the repetition rules. That covers both cases:
colours the library lacks, and colours it has but too few tiles of, so the
rules (`max_uses_per_tile`, `min_distance_cells`) leave cells with worse tiles,
where more films also mean more variety. A film counts for no more cells than
its matching samples could fill: each stands for the library's mean tiles per
film divided by its usable samples, used at most `max_uses_per_tile` times. The
second line names the colour ranges of the cells it reaches. Films the mosaic
uses already are left out; a film of the library that is switched off is
listed and marked, since switching it on is all it takes. Add the other films
that help to `sources` and run `extract`, `prepare` and `index` as for any film.

The settings page does the same on a click: see [Tuning the settings](#tuning-the-settings).

How many samples are enough: a colour that fills 5 % of a film is found by 60
samples 95 times in 100, one that fills 1 % only about half the time. 60 serve to
rank a large folder; `--samples 200` on the next run samples every film again,
more closely.

### Adding a film

Add it to `sources` and run the steps for it alone; the index of the other films
is reused:

```sh
uv run mosaic extract --film "Second Film"
uv run mosaic prepare --film "Second Film"
uv run mosaic index
uv run mosaic render
```

A settings page that is open meanwhile needs no restart: it checks every few
seconds, and when it comes back into view, whether `config.yaml` lists other
sources or `index` wrote an index file, and then loads the library again. A
project file edited by hand, or another project named in `config.yaml`, only
loads that project's values (with unsaved changes on the page, it asks first). The new
film shows up once `index` has run for it. Do not run `prepare` on the command
line for films the page shows: it replaces their tiles, and the preview misses
them until `index` has run too.

Per film, any `extract` setting can be overridden (`skip_end_s` for end credits,
`deinterlace: true` for TV recordings), and `crop` set by hand if the black-bar
detection gets it wrong.

### Leaving a film out

One library can serve several wallpapers, each its own
[project](#several-mosaics-projects): a children's room without the horror
films, a mosaic of nothing but home videos. In the settings page, *Sources →
Films* sums up how many films are in the mosaic; **Choose …** opens a panel
above the preview with every film, a search field and All/None buttons that act
on the films the search shows. Each film says how many of its tiles the current
mosaic uses and in how many cells, which points out the films that add little.
*Sort* orders the list by name, tiles used, cells in the mosaic, tiles in the
library, the share of its tiles used, or switched on first, each either way
(↑/↓); name A → Z is the default, and the browser keeps the last choice. A
switched-off film has no use to sort by and stays at the end. The list follows
a new match, except while the pointer or the keyboard is in it, so a film never
moves away under a click.
The preview leaves a switched-off film out at once; **Save** lists it under
`films_off` in the project file, so `mosaic render` and `mosaic coverage` leave
it out of that project's mosaic too:

```yaml
films_off:
  - Night of the Living Dead
```

The list holds the films switched **off**, so a film added to the library later
is in every project until one leaves it out.

A switched-off film stays in the library. `extract`, `prepare` and `index` keep
working on it, so its tiles always fit the current wallpaper and switching it on
again needs no step at all; it only costs `prepare` the time for its tiles. At
least one film (or the photo folder) has to stay on.

### Your own photos

Your photos can be tiles too, next to the film stills. They come from **one
folder**, `photos/` next to `config.yaml` (`paths.photos_dir`), with every
subfolder below it at any depth. They are used as a whole or not at all: there
is no choice of single folders. JPEG, PNG, TIFF, WebP and HEIC/HEIF (the format
phones save in) are read; other files are skipped.

1. **Copy** the photos into `photos/`. Copy rather than move, so the originals
   stay where they are: the folder is git-ignored and not a backup. A link to
   your photo library does not work, see below.
2. In the settings page, tick **My photos → include** under *Sources* and click
   **Save and apply**. It cuts the photos into tiles (`prepare` for the photos
   only; the films' tiles stay), then runs `index` and `render`. The preview
   shows the photos once `index` is done. On the command line:

   ```sh
   # photos.enabled: true in the project file, then
   uv run mosaic prepare --film photos
   uv run mosaic index
   ```

3. After adding, removing or editing photos, click **Save and apply** again (or
   run both commands again). The page notices the change and cuts the photos
   anew.

Once cut, the photos stay in the library (`work/tiles/photos/`), and the switch
works live like a film's, per project: one project can use them and another not,
and switching them off needs no step at all.

Each photo is turned upright as its EXIF orientation says and cropped centrally
to the tile aspect: a portrait photo loses its top and bottom (a 3:4 portrait
keeps about 42 % of its height in a 16:9 tile). There is no black-bar
detection and no `extract` step; the filters and the dedupe work as for films,
so blurry, dark or near-identical photos are rejected the same way. A photo
smaller than a tile is upscaled; `prepare` says how many are, and the page shows
the limit of the median photo.

**Security and privacy.** Your photos are private in a way film stills are not.

- **One fixed folder.** The folder is set in `config.yaml` only, for every project; the settings
  page can switch it on and off but never choose a path. **Links are not
  followed**, neither linked folders nor linked files: a link to your photo
  library or home folder brings in nothing. Only what you copied in is read.
- **The photos are only read.** Nothing in the folder is changed, moved or
  deleted.
- **What leaves the folder:** the tiles in `work/tiles/photos/`, re-encoded
  without the photos' metadata (no GPS position, no camera), and the photos'
  folder and file names, in `tiles.csv`, the index and `output/<project>/placement.csv`.
  Folder names can tell more than the pictures; look at `placement.csv` before
  you pass the output folder on.
- **The settings page shows them** to any browser on this computer that opens
  `http://127.0.0.1:8765/`. It is not reachable from other computers, but other
  user accounts on the same computer can reach it. Stop the server when you are
  done.
- **Every photo goes through image decoders** (Pillow, and libheif for HEIC), as
  in any image viewer. Put in photos you took or got from people you trust.

### Deleting a film after extracting it

Only `extract` reads the film file. Every later step works from what `extract`
wrote: `prepare` cuts the tiles from the frames in `work/frames/<film>/` and
reads only their `frames.csv`; `index`, `render`, `coverage` and the UI use
only the tiles. `extract` skips a film that already has `frames.csv` before it
looks for the video, so running it for all films stays safe. The film can
therefore be deleted once its frames are extracted.

**Keep `work/frames/`.** A change of the wallpaper size, the tile size or a
filter runs `prepare` again, which deletes `work/tiles/<film>/` and cuts the
tiles anew from the frames. The frames are the source; the tiles are derived from them.

**Leave the film in `sources`** even when its `path` no longer exists: its name
identifies the film in the frames, the tiles and the index, and only `extract`
uses the path.

Without the film, these are gone:

- Extracting again (`extract --force`): another scene threshold, more frames,
  `skip_end_s` against the end credits, `deinterlace`, or finishing a test run
  made with `--max-duration`. Delete a film only when its frames are final.
- Recovering a lost `work/`. It is git-ignored and exists only on this machine,
  so back it up, `work/frames/` at least.

## The steps

**1. extract** runs ffmpeg scene detection (`select='gt(scene,X)'`) on a reduced
frame rate (`analysis_fps`) with a minimum gap between frames. If a film yields
fewer than `min_frames`, it adds one frame every `fallback_interval_s`, skipping
those close to a scene frame. Optional `yadif` deinterlacing. Output:
`work/frames/<film>/` plus `frames.csv` (film, timestamp, timecode, method).

**2. prepare** detects letterboxing from a sample of the frames (rows/columns dark
in every frame), crops the picture area centrally to the tile aspect and scales it
to the tile pixel size. It rejects tiles that are almost black or white, low in
contrast, blurry (variance of the Laplacian) or look like credits (mostly black,
colourless, a little bright lettering), then removes near-duplicates by
perceptual hash, keeping the sharpest of each group. Rejected tiles are kept in
`work/tiles/<film>/_rejected/<reason>/` so the thresholds can be tuned by eye;
`tiles.csv` holds every measurement.

**3. index** computes a 3 x 3 raster of mean Lab colours per tile (27 values) and
stores it per film in `work/index/<film>.npz`. A film is only re-indexed when its
`tiles.csv` changed.

**4. render** cuts the target to the grid's format (centred at full size, or the
frame chosen on the settings page), maps it onto the grid and picks a tile per cell from a
KD-tree of the features, visiting cells in random order so no region gets first
pick. Repetition rules: `max_uses_per_tile` (a fixed number, default 8) and
`min_distance_cells` between equal tiles, where frames of one film at most
`same_shot_s` seconds apart (default 10) count as equal, so the frames of one slow
shot do not cluster; when the nearest candidates are used up
the search widens to the whole library, and the rules are only relaxed if the
grid cannot be filled otherwise. `tint` (0-0.3) shifts each tile's local colour
towards its cell while keeping its detail. The canvas is assembled row by row in a
memory-mapped file and written by libvips, so memory stays around 1 GB at 349 MP.

| Output | |
| --- | --- |
| `mosaic.tif` | Full resolution, LZW, resolution in the metadata |
| `strips/strip_NN_of_MM.tif` | Wallpaper strips: `width_mm`, `overlap_mm` (right side), `bleed_mm` (all sides, mirrored at outer edges) |
| `preview.jpg` | Downscaled preview |
| `proof.tif`, `proof.pdf` | A3 crop at full resolution for a test print; the PDF prints at exact size at 100 % |
| `placement.csv` | Per cell: position in mm, strip, film, timestamp, tile file, colour error |
| `coverage_library.jpg` | Heatmap: colour error of the *best* tile per cell, ignoring repetition rules: what the library lacks. Cut to the wallpaper like the print, so in `crop` mode the border cells show only in part |
| `coverage_mosaic.jpg` | Heatmap: colour error of the tile actually used |
| `coverage_gaps.png`, `coverage.csv` | Poorly covered cells grouped into named colour ranges: what kind of footage to add |

Colour error is the mean CIE76 ΔE over the 3 x 3 raster; around 10 is a good
match, above 20 (`coverage.bad_delta_e`) clearly off.

## Development

```sh
uv run pytest               # unit tests + an end-to-end run on a synthetic video
uv run ruff check src tests
uv run ruff format src tests
```

## Known limits

- Text burnt into a picture (titles over a scene, subtitles) passes the filters;
  only text on black is recognised. Use `skip_start_s`/`skip_end_s` for opening
  titles and credits, or delete tiles by hand and re-run `index`.
- The ffmpeg scene score is a frame difference: fast camera moves can count as
  cuts, slow dissolves may not. `min_gap_s` limits the effect.
- Colour profiles are ignored: photos in a wide gamut (Display P3 from a phone)
  are read as sRGB and look a little less saturated as tiles.
- Photos are cropped centrally; a subject at the edge of a portrait photo can be
  cut off.

## License

[MIT](LICENSE)

### Demo images

The images in `docs/images/` show a demo mosaic made from the Blender
Foundation's open movies: [Big Buck Bunny](https://peach.blender.org/),
[Sintel](https://durian.blender.org/) and [Tears of Steel](https://mango.blender.org/)
under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/),
[Elephants Dream](https://orange.blender.org/) under
[CC BY 2.5](https://creativecommons.org/licenses/by/2.5/), © Blender Foundation,
[blender.org](https://www.blender.org/). The target image, the oak, was
generated with ChatGPT. The MIT license covers the code, not these images.
