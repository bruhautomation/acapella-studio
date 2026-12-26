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
its line to the release's `SHA256SUMS.txt`. Each run launches the packaged app headless for 45 seconds
as a smoke test. Notes:

- Build the engine with `--parallel <cores>`: a bare `--parallel` is unlimited `make -j` and swaps the
  runner for most of an hour (3 minutes when capped).
- The engine uses JUCE's CoreAudio backend. The first build (v0.2.0) has been launched on GitHub's Mac
  but not yet tried with a real microphone.
- The app is not signed or notarised (that needs a paid Apple Developer ID), so macOS warns on first
  open: choose Done, then System Settings > Privacy & Security > Open Anyway.
- The in-app updater cannot install on a Mac; it offers the download page instead.

## What the packaged app leaves out

The `ai\` engine (PyTorch and the voice models, about 12 GB: Arrange's melody, "From a recording", sheet
music, AI voices, speaking to the assistant), which needs its own Python environment. The installed app
looks for it in `ACAPELLA_AI_DIR`, the folder chosen with "Locate the AI engine..." (shown beside any
"not installed" message, kept in preferences), `ai\` beside `AcapellaStudio.exe`, and the source tree the
build was made from (`_internal\ai_location.txt`, written by `build_windows.py`, except on GitHub).
It also leaves out the app's Python source (the Claude assistant's "read the app's code" tools find nothing
in a packaged app). Songs are kept in Documents\Acapella Studio and settings in %APPDATA%\Acapella Studio,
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

The app checks `https://api.github.com/repos/bruhautomation/acapella-studio/releases/latest` (once a day
at most; Help > Check for updates... any time) and offers a newer version with its notes. "Update now"
downloads the installer, checks it against `SHA256SUMS.txt` (an installer without a matching line is
refused), closes the app the normal way (so unsaved songs prompt) and runs the installer silently, which
reopens the app. `ACAPELLA_UPDATE_REPO=owner/name` points it at another repository, for testing.
