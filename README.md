# ScanLake Desktop

Desktop app that reads the Star Citizen mining-scan HUD and uploads the scans to ScanLake.
It writes exactly the data the web app ([ScanLake Capture](https://github.com/mort13/ScanLake-Capture))
writes, in the format published by [ScanLake Format](https://github.com/mort13/ScanLake-Format),
but runs the CNNs natively (ONNX Runtime with DirectML or CPU, or PyTorch), batches all ROIs of a
frame, and votes over several frames before you stage a scan.

- **Standard mode** (players): capture and upload. A session's scans upload when it closes (or
  with Upload now). While the HUD is found, the values being read are drawn over the game
  beside the scan panel (Settings → Capture; needs borderless window mode). That overlay is
  kept out of screen captures so it cannot disturb the reading, which also hides it from
  screenshots and streams.
- **Ship positions**: with the game's debug info on (`r_DisplayInfo`), each scan also records
  where the ship was. Positions stay on your computer unless you tick "Upload ship positions".
- **Overview tab**: the session's clusters as cards. Click one to fly back to it: a ring over the
  game shows a dot that sits in the middle when you face the cluster (how the game's camera
  angles work is built in: no calibration needed). A card's **Rocks** button lists each rock's
  mass, volume and materials, and a small map shows the clusters, you and the crew on the
  planet or moon you are on.
- **Map tab**: clusters with a position on a planet or moon, one dot per cluster on a
  latitude/longitude map (wheel zooms, drag pans), and you: a small ship on the planet or
  moon you are on, pointing where you fly (the map follows you there), else a line saying where you are. Everyone sees their
  own scans. Analysts (a role the admins give in the Dashboard; admins count as Analysts) also
  get the planet textures and everyone's uploaded scans, pulled from the Dashboard with the
  Discord login as they log in, and the **Old scans** list: pick a cluster (or click its dot),
  Navigate, and the Overview and the in-game compass steer to it, as to a cluster of the
  session. Guidance needs a zone in common with the scan: on a planet or moon, its zone; in a
  field, the field's (scans uploaded since 2026-11-21 keep only that line). The textures are
  kept in the data folder and deleted when the role goes; the uploads stay in memory.
- **Shared sessions**: Share → Invite copies a link, the others paste it under Share → Join….
  Everyone in the session sees each other's clusters, can mark them done or need help, and sees
  who is on the way where (Crew tab). Each member still uploads their own scans, and a rock
  another member already saved (same mass, volume and materials) is refused.
- **Hotkeys**: F9 stages the current scan, held it discards what is staged; F10 saves; Settings
  → Hotkeys changes them and the one for a new rock cluster.
- **Dev mode** (`--dev` or Settings → Advanced): profile/ROI editor, labelers, training, export.

## Layout

| Path | What |
|---|---|
| `packages/scanlake-core` | Format, profiles, anchors, ROIs, preprocessing, CTC decode, voting, validation (numpy + OpenCV only) |
| `packages/scanlake-inference` | Batched inference backends: ONNX Runtime (DirectML/CPU), PyTorch |
| `packages/scanlake-models` | PyTorch model definitions (DigitCRNN, WordCNN) and checkpoints |
| `packages/scanlake-io` | Format-driven Parquet writer, Store/Gateway clients, `scanlake-data` CLI |
| `packages/scanlake-training` | Datasets, synthetic data, training, ONNX export, `scanlake-train` CLI |
| `apps/desktop` | The PySide6 app |
| `assets/assets.lock.json` | Pinned profiles, anchors, models and format (binaries are fetched, never committed) |
| `packaging/` | Asset fetcher, PyInstaller specs, installer |

## Development

Needs [uv](https://docs.astral.sh/uv/). Python 3.13 is installed by uv if missing.

```bash
python packaging/fetch_assets.py   # download + verify pinned assets into assets/
uv sync                            # dev env: everything incl. PyTorch (CPU) and training
uv run pytest
uv run ruff check . && uv run pyright
```

`python packaging/fetch_assets.py --update` re-downloads every asset URL and re-pins the lock,
e.g. after a new model or profile was published.

The player build installs only the ORT runtime:

```bash
uv sync --package scanlake-desktop --no-dev
```

Run the app from source with `uv run scanlake-desktop` (add `--dev` for dev mode, `--replay
FOLDER` to read saved frames instead of the screen).

### Endpoints

| Service | Default | Override |
|---|---|---|
| Store (uploads) | `https://scanlake-store.mo-55d.workers.dev` | `SCANLAKE_STORE_URL` |
| Gateway (format, assets) | `https://gateway.scanlake.rocks` | `SCANLAKE_GATEWAY_URL` |
| Auth (Discord login) | `https://auth.scanlake.rocks` | `SCANLAKE_AUTH_URL` |
| Format | `{gateway}/api/format` | `SCANLAKE_FORMAT_URL` |
| FrontDesk (session pings to the landing page) | `https://scanlake.rocks` | `SCANLAKE_FRONTDESK_URL` (empty: off) |
| Crew (shared sessions) | `https://crew.scanlake.rocks` | `SCANLAKE_CREW_URL` (empty: off) |
| Dashboard (Map tab: everyone's positions, textures) | `https://dashboard.scanlake.rocks` | `SCANLAKE_DASHBOARD_URL` |

## The upload format

What is uploaded is defined in [ScanLake Format](https://github.com/mort13/ScanLake-Format)
(`format.json`), fetched at start-up. Every column is filled from the app (session, user,
location), from the HUD (a ROI of the ship profile, bound by the leaf's `column` in the
profile's `output_schema`), or computed. `scanlake-data coverage <profile.json>` shows which.

To capture something new: add the column to `format.json` (as `"required": false` first), then
in dev mode draw a ROI in the profile editor and let it fill that column. No code change.

## Dev mode

| Dev menu | What |
|---|---|
| Pipeline debug window | The frame, anchors and ROIs as the pipeline sees them; **Save snapshot** writes a golden-test fixture (frame + what was read) |
| Profile editor | Move/draw ROIs and cut anchors on a frozen frame, bind ROIs to format columns, see format coverage, test-read; saved profiles override the bundled ones |
| Labeler | Review the ROI crops kept from saved scans (Settings → Advanced → keep ROI crops) into `training/real`, the honest validation set |
| Training | Generate synthetic data, train, watch the curves, export to ONNX, compare with the current model, install it (needs PyTorch) |
| Publish ship profile | Upload one ship's profile and anchors (with your edits) to the Gateway's ship index, or withdraw it; players use it within the hour. Shown to ScanLake admins only (the Gateway checks the login) |
| Prepare asset release | Package profiles, anchors and models (with your edits) plus the manifest players update from |

Dev data lives in `%LOCALAPPDATA%\ScanLake\Desktop` (`assets/` overrides, `training/`, `publish/`).

### Training from the command line

```bash
uv run scanlake-train synth strips data/strips --per-format 1000
uv run scanlake-train train crnn --data data/strips --val-data <real crops> --epochs 40 --patience 8
uv run scanlake-train export runs/crnn-…/digit_crnn out/digit_crnn     # ONNX + verification
uv run scanlake-train evaluate out/digit_crnn --data <labelled folder>
uv run scanlake-train checkpoint convert "<Rock Capture CNN>/data/models/crnn_model.pth" assets/models/digit_crnn
```

Without `--val-data`, a fixed 15 % of the training folder (by file name hash) validates. The
exported ONNX files keep the web app's names and metadata, so they work in ScanLake Capture too.

`--data` takes several folders, and `--init <checkpoint>` fine-tunes an existing model instead of
starting from scratch, even when the alphabet grew: that is how the digit model learned the "m"
of volumes under 1 SCU ("25.26m SCU", stored as 0.02526 SCU):

```bash
uv run scanlake-train train crnn --data <old strips> data/strips --init assets/models/digit_crnn --lr 0.0003 --patience 6
```

New glyphs for synthetic strips can be cut straight from a frame (a rectangle, background
included) into `packages/scanlake-training/src/scanlake_training/resources/glyphs/`.

## Asset updates

### Ship profiles, one ship at a time

A fixed or new ship profile needs no app release. The Gateway serves an index of ships at
`/public/desktop/ships/manifest.json`; each entry lists the ship's profile and the anchor images
it uses, stored at `/public/desktop/files/<sha256>`. The app reads the index at start-up and
every hour, downloads changed ships into `updates/ships/<key>/`, checks them (hashes, the profile
loads, the anchors decode) and uses them at once (after the staged scan, if one is staged). A
published ship replaces the installed one with the same key; a new key is added to the ship
list. Withdrawing a ship sends players back to the installed profile. Dev-mode edits still win
on the machine that made them.

Publish from the dev menu (**Publish ship profile…**, shown when you are logged in to ScanLake
as an admin): the app sends the files to the Gateway's `/api/ships/<key>` with your login, and
the Gateway asks ScanLake Auth whether you are an admin before it writes anything.

Or from a shell, with the Cloudflare account's wrangler login straight into the bucket (the
files are read from the first `--assets` folder that has them):

```bash
uv run scanlake-data publish-ship prospector --assets "%LOCALAPPDATA%\ScanLake\Desktop\assets" --assets assets            # show the change
uv run scanlake-data publish-ship prospector --assets "%LOCALAPPDATA%\ScanLake\Desktop\assets" --assets assets --upload   # publish it
uv run scanlake-data publish-ship arrastra --profile arrastra.json --label Arrastra --assets <folder with anchors/> --upload
uv run scanlake-data withdraw-ship arrastra --upload
```

The index is where ship profiles live now: `packaging/fetch_assets.py` notes any pinned profile
that differs from the published one (installed apps use the published one).

### Whole asset sets

Players get new profiles, anchors and models without a new app: the app reads
`{gateway}/public/desktop/manifest.json` at start-up, downloads files it does not have from
`/public/desktop/files/<sha256>`, verifies them, and uses the new set from the next start
(Settings → Advanced resets to the installed set). Build a release in dev mode or with
`scanlake-data manifest <folder> --version <v>`, then run the printed `wrangler r2 object put`
commands (files first, manifest last). The Gateway must serve `*manifest.json` with
`Cache-Control: no-cache`.

## Packaging

```bash
python packaging/build.py ort    # player build: ONNX Runtime only (~460 MB), self-tested
python packaging/build.py full   # + PyTorch engine and dev-mode training (several GB)
```

Output in `dist/`. With [Inno Setup](https://jrsoftware.org/isinfo.php) installed the script
also builds a per-user installer (`packaging/installer/scanlake-desktop.iss`, no admin rights).
Settings and unsent scans survive an uninstall.
