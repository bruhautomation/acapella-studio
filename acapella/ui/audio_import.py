"""Audio files onto a track: drag WAVs from Explorer onto a lane, or Tracks > Import audio files...

Before this, the only way in was File > Import from a recording, which starts a whole new song and
splits it into singers; a singer with a take already on their computer could not simply put it on
a track, although the Pitch tab told them to "drag a recording onto it".
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QFileDialog

AUDIO_FILTER = "Audio (*.wav *.flac *.aif *.aiff *.ogg *.mp3)"


def audio_paths(mime) -> list[Path]:
    """The audio files among the URLs being dragged."""
    from ..core.studio_clips import ClipsMixin

    if mime is None or not mime.hasUrls():
        return []
    out = []
    for url in mime.urls():
        p = Path(url.toLocalFile()) if url.isLocalFile() else None
        if p is not None and p.suffix.lower() in ClipsMixin.AUDIO_SUFFIXES:
            out.append(p)
    return out


def import_audio_files(window, paths=None, track_id: str = "", beat: float | None = None) -> list[str]:
    """Put ``paths`` (asked for when None) on ``track_id`` (the selected track; a new singing track
    when none is chosen or it plays notes) from ``beat`` (the playhead). Saves first if the song has
    never been saved, as recording does, because the files are copied into the song's folder."""
    studio = window.studio
    if paths is None:
        chosen, _ = QFileDialog.getOpenFileNames(window, "Import audio files", "", AUDIO_FILTER)
        paths = [Path(p) for p in chosen]
    paths = [Path(p) for p in paths]
    if not paths:
        return []
    if studio.session.folder is None and not window._save_first(
            "The audio files are copied into the song's folder."):
        return []
    project = studio.project
    track = project.track_by_id(track_id or window.arrangement.selected_track_id() or "")
    if track is None or getattr(track, "kind", "voice") == "instrument":
        track = studio.add_track(paths[0].stem[:40] or "Vocal")
    if beat is None:
        beat = float(studio.position_beat)
    clip_ids = studio.import_audio(track.id, paths, beat)
    window._refresh_all()
    window.arrangement.reveal_track(track.id)
    if clip_ids:
        window.arrangement.lanes.select(clip_ids, clip_ids[0])
        what = paths[0].name if len(clip_ids) == 1 else f"{len(clip_ids)} files"
        window.statusBar().showMessage(f"Imported {what} onto “{track.name}”.", 8000)
    else:
        window.statusBar().showMessage("Those files could not be imported (not audio Acapella Studio reads).", 8000)
    return clip_ids
