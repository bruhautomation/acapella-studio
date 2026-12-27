# Packaging Acapella Studio

## Windows (tested)

```
.venv\Scripts\python -m pip install -r packaging\requirements-build.txt
.venv\Scripts\python packaging\build_windows.py
```

- `dist\AcapellaStudio\AcapellaStudio.exe`: the app, one folder (PyInstaller, `packaging\acapella_studio.spec`).
- `dist\installer\AcapellaStudio-<version>-setup.exe`: the installer (Inno Setup 6,
  `packaging\acapella_studio.iss`), made only if `ISCC.exe` is installed, with `SHA256SUMS.txt` beside it.
  Installs per user by default; the first page offers all users.
- `--console` builds the app with a console window, to see a traceback when it will not start.
- The version comes from `acapella\version.py`. Never change the `AppId` in `acapella_studio.iss`: it is
  what lets the installer upgrade the old Strata installs in place (it also removes the old `Strata.exe`
  and its shortcuts).

Before building, build the real-time engine (`engine\README.md`): the spec bundles
`engine\build\strata_audio_server_artefacts\Release\strata_audio_server.exe` into `_internal\engine`.

## macOS (built on GitHub)

`packaging/build_macos.py` makes `dist/Acapella Studio.app` and `dist/installer/AcapellaStudio-<version>.dmg`
(Apple silicon only). There's no Mac to build on locally, so `.github/workflows/macos-dmg.yml` builds it on
GitHub's Macs: it runs on every push to a `mac-*` branch, and from the Actions tab (**macOS DMG > Run
workflow**). Give it a release tag, such as `v0.2.0`, and it also attaches the DMG to that release and adds
its line to the release's `SHA256SUMS.txt`. Each run starts the packaged app, reads sheet music with it
and replaces it from the disk image as an update does (`check_packaged.py`). Notes:

- Build the engine with `--parallel <cores>`: a bare `--parallel` is unlimited `make -j` and swaps the
  runner for most of an hour (3 minutes when capped).
- The engine uses JUCE's CoreAudio backend. The first build (v0.2.0) has been launched on GitHub's Mac
  but not yet tried with a real microphone.
- **Signing.** There is no paid Apple Developer ID, so the app is signed "ad hoc" and is not notarised. macOS
  blocks the first open of a copy that a web browser downloaded: choose Done, then System Settings > Privacy &
  Security > Open Anyway. The disk image's window (`dmg_background.png`) says so. It happens once: what the app
  downloads itself is not quarantined, so updates open normally. `install-mac.sh` (the README's Terminal line)
  avoids it for the same reason.
- `build_macos.py` signs with a fixed designated requirement (the bundle identifier). macOS ties the microphone
  permission to it. Without it, every update would ask for the microphone again.
- The app must never write into its own bundle, or it stops matching its signature.

## What ships, and what "Set up AI features" adds

`extras.py` adds programs to the finished app: Audiveris with its own Java, and Tesseract's English data (scans and
photos of music), and `uv`. PDFs from music software are read by `ai\core\omr.py`, which the app runs as
`AcapellaStudio --sheet-reader`.

PyTorch and the models are too big for a GitHub release file (2 GB at most). **AI > Set up AI features**
(`acapella\core\ai_setup.py`) uses `uv` to fetch Python and the libraries in `ai\requirements-app.txt` (versions
pinned in `ai\constraints-app.txt`), then the models in `ai\setup_files.json`, each checked against its SHA-256.
They go to `%LOCALAPPDATA%\Acapella Studio AI`, or `~/Library/Application Support/Acapella Studio/ai`. After an app
update the engine gets the new version's code, and is set up again only if one of those three files changed.

An engine elsewhere is found too: `ACAPELLA_AI_DIR`, the folder chosen with "Locate the AI engine..." (kept in
preferences), `ai\` beside `AcapellaStudio.exe`, and the source tree the build was made from
(`_internal\ai_location.txt`, written by `build_windows.py`, except on GitHub). An engine like that is never changed.

The app's Python source is left out (the Claude assistant's "read the app's code" tools find nothing in a
packaged app). Songs are kept in Documents\Acapella Studio and settings in %APPDATA%\Acapella Studio,
so neither is touched by installing, upgrading or uninstalling. The first run after the rename moves
Documents\Strata and copies %APPDATA%\Strata (acapella/core/prefs.py).

## Releasing on GitHub

1. Add the new version's section to `CHANGELOG.md` and set `acapella/version.py`.
2. Merge that to `main`. **Merging publishes the release:** `.github/workflows/release.yml` builds the Windows
   installer and the Mac disk image, checks that both apps start, and publishes them with `SHA256SUMS.txt` and
   the changelog section as the notes. If a step fails, nothing is published: fix it, or press **Re-run failed
   jobs** on the run. When GitHub has no Mac free, `release-retry.yml` tries again by itself, up to 8 times.

Merges that leave the version alone release nothing. To try a build first, run the workflow on another branch
(**Actions > Release > Run workflow**): it builds and tests both installers without publishing.

The app checks `https://api.github.com/repos/bruhautomation/acapella-studio/releases/latest` once a day (Help >
Check for updates... any time). It downloads a newer version in the background, checks it against `SHA256SUMS.txt`
(an installer without a matching line is refused), and installs it when the app is closed, or at once with
**Restart now**. Windows runs the installer silently. On a Mac the new app is copied out of the disk image beside
the old one, and the two are swapped once the app has closed. A copy that cannot install by itself offers the
download instead. `ACAPELLA_UPDATE_REPO=owner/name` points it at another repository, for testing.
