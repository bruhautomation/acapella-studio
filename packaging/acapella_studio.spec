# PyInstaller spec for Acapella Studio (Windows, one-folder, windowed).
#
# Build with packaging/build_windows.py, which runs:
#     .venv\Scripts\python -m PyInstaller packaging\acapella_studio.spec --distpath dist --workpath build\pyinstaller
#
# Frozen, acapella's modules live in _internal (sys._MEIPASS), so Path(__file__).parents[2] -- the
# APP_DIR the code uses -- is _internal. Everything the app reads from its own folder is laid out there:
# resources/, library/, LICENSE, THIRD_PARTY_NOTICES.md and every non-.py file under acapella/.
# The real-time engine goes into _internal/engine (acapella/audio/realtime.py looks there).
import os
import re
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

#: ACAPELLA_CONSOLE=1 (build_windows.py --console) builds a variant with a console, to see tracebacks.
CONSOLE = os.environ.get("ACAPELLA_CONSOLE") == "1"
ROOT = Path(SPECPATH).resolve().parent
VERSION = re.search(r'__version__\s*=\s*"([^"]+)"', (ROOT / "acapella" / "version.py").read_text()).group(1)
MAC = sys.platform == "darwin"
WIN = sys.platform == "win32"
_SERVER = "strata_audio_server" + (".exe" if sys.platform == "win32" else "")
_BUILT = ROOT / "engine" / "build" / "strata_audio_server_artefacts"
# Visual Studio puts the server in Release/; single-config generators (the Mac build) do not.
ENGINE = next((p for p in (_BUILT / "Release" / _SERVER, _BUILT / _SERVER) if p.exists()), _BUILT / "Release" / _SERVER)
if not ENGINE.exists():
    raise SystemExit(f"The real-time engine is not built: {ENGINE} (see engine/README.md)")

# --- data -----------------------------------------------------------------------------------------
datas = [
    (str(ROOT / "resources"), "resources"),
    (str(ROOT / "library" / "manifest.json"), "library"),
    (str(ROOT / "library" / "README.md"), "library"),
    (str(ROOT / "library" / "LICENSES"), "library/LICENSES"),
    (str(ROOT / "library" / "pieces"), "library/pieces"),
    (str(ROOT / "LICENSE"), "."),
    (str(ROOT / "THIRD_PARTY_NOTICES.md"), "."),
    (str(ROOT / "CHANGELOG.md"), "."),
]
# The AI engine's code: the sheet-music reader runs it here (main.py --sheet-reader), and "Set up AI features"
# (acapella/core/ai_setup.py) copies it to where the models go.
AI = ROOT / "ai"
datas += [(str(AI / name), "ai") for name in ("requirements-app.txt", "constraints-app.txt", "setup_files.json")]
for folder in ("core", "thirdparty"):
    datas += [(str(f), str(f.parent.relative_to(ROOT))) for f in sorted((AI / folder).rglob("*"))
              if f.is_file() and "__pycache__" not in f.parts]
for f in sorted((ROOT / "acapella").rglob("*")):
    if f.is_file() and f.suffix not in (".py", ".pyc") and "__pycache__" not in f.parts:
        datas.append((str(f), str(f.parent.relative_to(ROOT))))

for package in ("librosa", "lazy_loader", "sounddevice", "_sounddevice_data", "soundfile", "_soundfile_data",
                "pedalboard", "pyqtgraph", "scipy", "anthropic", "certifi", "resampy", "pyloudnorm", "freetype"):
    try:
        datas += collect_data_files(package, include_py_files=False)
    except Exception:  # noqa: BLE001 - optional package not installed
        pass
# librosa loads its submodules through lazy_loader, which reads the .pyi stubs at run time.
datas += collect_data_files("librosa", includes=["**/*.pyi"])

binaries = [(str(ENGINE), "engine")]
for package in ("_sounddevice_data", "_soundfile_data", "pedalboard", "freetype"):
    binaries += collect_dynamic_libs(package)

# --- code the import scan cannot see --------------------------------------------------------------
hiddenimports = (
    collect_submodules("acapella")
    + collect_submodules("keyring.backends")
    + collect_submodules("anthropic")
    + collect_submodules("librosa")
    + collect_submodules("pedalboard")
    # what the sheet-music reader imports (its code is data here, so the import scan does not see it)
    + ["pymupdf", "freetype", "mido", "PIL.Image", "PIL.ImageChops", "PIL.ImageDraw"]
    + collect_submodules("music21", filter=lambda name: not name.startswith(
        ("music21.corpus.", "music21.demos", "music21.documentation", "music21.alpha")) or name == "music21.corpus")
    + collect_submodules("pyqtgraph", filter=lambda name: "examples" not in name and "opengl" not in name)
    + ["sklearn.utils._typedefs"]
    + ([] if MAC else ["win32ctypes.core"])  # keyring's Windows backend
)

excludes = ["torch", "torchaudio", "torchvision", "tensorflow", "tkinter", "_tkinter", "matplotlib",
            "IPython", "pytest", "_pytest", "tests", "ai", "PyQt5", "PyQt6", "PySide2"]

# --- version resource (Explorer > Properties > Details; Windows only) -----------------------------
# PyInstaller's win32 helpers need pefile, which is only installed on Windows.
if WIN:
    from PyInstaller.utils.win32.versioninfo import (FixedFileInfo, StringFileInfo, StringStruct, StringTable,
                                                      VarFileInfo, VarStruct, VSVersionInfo)
parts = tuple((list(map(int, re.findall(r"\d+", VERSION))) + [0, 0, 0, 0])[:4])
version_info = None if not WIN else VSVersionInfo(
    ffi=FixedFileInfo(filevers=parts, prodvers=parts),
    kids=[
        StringFileInfo([StringTable("040904B0", [
            StringStruct("CompanyName", "BRUH Automation"),
            StringStruct("FileDescription", "Acapella Studio"),
            StringStruct("FileVersion", VERSION),
            StringStruct("InternalName", "AcapellaStudio"),
            StringStruct("LegalCopyright", "Copyright (C) 2026 BRUH Automation. GNU GPL v3"),
            StringStruct("OriginalFilename", "AcapellaStudio.exe"),
            StringStruct("ProductName", "Acapella Studio"),
            StringStruct("ProductVersion", VERSION),
        ])]),
        VarFileInfo([VarStruct("Translation", [0x0409, 1200])]),
    ],
)

a = Analysis(
    [str(ROOT / "main.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=excludes,
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="AcapellaStudio",
    # A Mac icon is made from the PNG (needs Pillow); Windows uses the .ico and its version resource.
    icon=str(ROOT / "resources" / ("acapella_studio_256.png" if MAC else "acapella_studio.ico")),
    version=version_info,
    console=CONSOLE,
    upx=False,
)
coll = COLLECT(exe, a.binaries, a.datas, name="AcapellaStudio", upx=False)
if MAC:
    # packaging/build_macos.py: dist/Acapella Studio.app, then a .dmg.
    app = BUNDLE(
        coll,
        name="Acapella Studio.app",
        icon=str(ROOT / "resources" / "acapella_studio_256.png"),
        bundle_identifier="io.github.bruhautomation.acapellastudio",
        version=VERSION,
        info_plist={
            "CFBundleDisplayName": "Acapella Studio",
            "CFBundleShortVersionString": VERSION,
            "NSMicrophoneUsageDescription": "Acapella Studio records your singing.",
            "NSHighResolutionCapable": True,
            "LSMinimumSystemVersion": "11.0",
        },
    )
