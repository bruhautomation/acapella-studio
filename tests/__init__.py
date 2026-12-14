"""Test helpers get imported by scripts as well as by pytest.

conftest.py points the app's machine preferences at a scratch folder for a
pytest run. But a script that imports a helper such as ``tests.test_clip_edit.make``
never loads conftest, and saving a project from it writes the user's *real*
preferences file. That happened: debugging probes filled Ben's recent-projects
list with temporary folders and overwrote his saved sample rate. Setting the
variable here, whenever anything under ``tests`` is imported, covers both.

The app reads the variable when it loads or saves preferences, not at import,
so it does not matter whether ``acapella`` was imported first.
"""
import os
import tempfile

os.environ.setdefault(
    "ACAPELLA_CONFIG_DIR", tempfile.mkdtemp(prefix="acapella-test-config-")
)
