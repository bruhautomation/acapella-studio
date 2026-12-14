"""Song > Arrange my melody...: sing a melody, get an a cappella arrangement sung in your own voice.

Six guided steps:

1. Melody      a take in this song, an audio file, or a new recording -- any words or syllables;
2. Notes       transcribed, then placed on beats that follow your singing (meter, bar 1, key -- all
               changeable), straight into the song, and shown in the app's own note editor: play, scrub, loop,
               hear your take or the written notes, fix any note;
3. Style       twelve a cappella styles with a picture of each texture, and the choices;
4. Arrange     the theory engine (compose/theory) writes the other tracks in milliseconds and they drop into
               the song bar by bar; another version, redo a section, keep a voice, solo/mute, a command box
               ("make the altos simpler in the chorus"), and Claude's take as an optional alternative;
5. Voice       a voice made from your melody (or a saved one), with what to expect per track;
6. Sing        each new track sung in that voice, as a take on its own track.

All sound goes through one adapter (ui/wizard_playback.py). Long steps run off the GUI thread and can be
stopped; what is done stays. Each stage that changes the song is one undo step.
"""
from __future__ import annotations

import copy
import datetime as dt
import tempfile
import threading
from pathlib import Path

from PySide6.QtCore import QObject, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..compose import arranger as A
from ..compose.theory import commands as CMD
from ..compose.theory import director as DIR
from ..compose.theory import engine as EN
from ..compose.theory import evaluate as EV
from ..compose.theory import grid as G
from ..compose.cowriter import name_of, pitch_from_name
from ..core import ai_voice as AV
from ..core.from_recording import EngineError, _add_audio
from ..core.model import Note, PartRole, ROLE_COLORS
from . import theme
from .ai_engine_locate import show_problem
from .widgets import compact

#: Each step's one-line intro (the full text is its tooltip).
STEP_SHORT = ["Pick the melody: a take, file, or singing.", "Check the notes that were heard.",
              "Choose the style.", "Write the other tracks.", "The voice that sings them.",
              "Sing every new track."]
from .icons import icon
from .notes import NoteEditor
from .wizard_playback import WizardPlayback

STEPS = ["1  Melody", "2  Notes", "3  Style", "4  Arrange", "5  Voice", "6  Sing"]
#: Only what soundfile (libsndfile) here can read: it has no M4A/AAC decoder.
AUDIO_FILTER = "Audio (*.wav *.mp3 *.flac *.ogg)"


def plain_band(item: str) -> str:
    """One of the evaluator's band notes ("changes/bar 2.7 outside (3.2, 6.0)") in a singer's words."""
    import re

    m = re.match(r"changes/bar ([\d.]+) outside \(([\d.]+), ([\d.]+)\)", item)
    if m:
        slow = float(m.group(1)) < float(m.group(2))
        return f"The chords change {'more slowly' if slow else 'faster'} than usual for this style."
    if item.startswith("parallels/bar"):
        return "Some parts move together in fifths or octaves more than this style usually does."
    if item.startswith("chord-tone share"):
        return "The harmony lands on notes outside the chord a little often."
    name, _sep, rest = item.partition(": ")
    if rest.startswith("step share"):
        return f"{name} leaps more than usual, so it is harder to sing."
    if rest.startswith("one rhythm"):
        return f"{name} repeats one rhythm for a long stretch."
    m = re.match(r"only (\d+) pitches", rest)
    if m:
        return f"{name} hardly moves (only {m.group(1)} different notes)."
    return item[:1].upper() + item[1:] + "."


def unreadable_audio(path) -> str:
    """'' when the file can be read; otherwise a plain message saying what to do."""
    import soundfile as sf

    try:
        sf.info(str(path))
    except Exception:  # noqa: BLE001 - any failure means the same to the user
        return (f"Acapella Studio cannot read \"{Path(path).name}\". Save it as WAV, MP3, FLAC or OGG "
                "and choose it again.")
    return ""
KEYS = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
VOICE_COLOURS = ["#FFC857", "#FF8A4C", "#FF5A72", "#E5479E", "#A35CFF", "#5B7CFF", "#3FA7FF"]


class _Signals(QObject):
    progress = Signal(float, str)
    sung = Signal(str)
    directed = Signal(object)          # Claude's take: (knobs, why) or an error string
    done = Signal(object)
    failed = Signal(str)


# ============================================================================ the wizard
class ArrangeWizard(QDialog):
    def __init__(self, studio, parent: QWidget | None = None, clip_id: str = "") -> None:
        super().__init__(parent)
        self.studio = studio
        self.setWindowTitle("Arrange my melody")
        self.resize(1040, 700)
        self._signals = _Signals()
        self._signals.progress.connect(self._on_progress)
        self._signals.done.connect(self._on_done)
        self._signals.failed.connect(self._on_failed)
        self._signals.sung.connect(self._mark_sung)
        self._cancel = threading.Event()
        self._running = False
        self._then = None
        # what the steps find out
        self.clip_id = clip_id
        self.audio_file = ""
        self.transcript: dict | None = None
        self.melody: list[Note] = []
        self.key = (0, "major")
        self.tempo: float | None = None             # set when the song takes the recording's tempo
        self.clip_start: float | None = None
        self.preview_tm = None
        self.melody_track_id = ""
        self.song: A.Song | None = None
        self.spec = A.Spec.for_style("pop")
        self.arr: A.Arrangement | None = None
        self.made: list[str] = []
        self._song_tm = None                         # the song's own tempo map, while a feel has rewritten it
        self._melody_mute: bool | None = None        # the melody track's mute, while a rewritten lead stands in
        self.replaced: dict[str, str] = {}          # voice name -> an existing track the wizard writes into
        self._original_notes: dict[str, list] = {}  # those tracks' notes before (put back if unticked)
        self.voice_name = ""
        self.runs: list = []
        self.placed: list[str] = []
        self.applied_melody = False
        self.grid = None                            # theory.grid fit of the sung melody
        self.qnotes: list = []
        self.keep_tempo = False
        self.meter_choice = 0                       # 0 = as detected, else 3, 4 or 6 (6/8)
        self.meter_guess = 0                        # what the detector thought, for the badge
        self._taps: list[float] | None = None       # tap-along: downbeat times (s into the take)
        self.bar_one_note = -1                      # -1 = as detected, else the note bar 1 starts on
        self.knobs = EN.Knobs()
        self.version = 0
        self.engine_result: EN.Result | None = None
        self.claude_result: EN.Result | None = None
        self.claude_why = ""
        self._dir_cancel = threading.Event()
        self._signals.directed.connect(self._directed)
        self.playback = WizardPlayback(studio, self)
        self.playback.position.connect(self._playhead)
        self.playback.playing_changed.connect(self._play_state)
        self._drop_timer = None

        root = QHBoxLayout(self)
        self.steps = QListWidget()
        self.steps.setFixedWidth(130)
        self.steps.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.steps.setToolTip("Where you are. Back and Next move between the steps.")
        for s in STEPS:
            item = QListWidgetItem(s)
            item.setFlags(Qt.ItemFlag.ItemIsEnabled)
            self.steps.addItem(item)
        root.addWidget(self.steps)
        right = QVBoxLayout()
        root.addLayout(right, 1)
        from .ai_notes import badge_row

        right.addLayout(badge_row("arrange", self))
        self.setProperty("role", "panel")
        self.title = QLabel()
        self.title.setProperty("role", "window-title")
        self.explain = QLabel()
        self.explain.setWordWrap(True)
        self.explain.setProperty("role", "dim")
        right.addWidget(self.title)
        right.addWidget(self.explain)
        self.pages = QStackedWidget()
        right.addWidget(self.pages, 1)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.hide()
        self.status = QLabel("")
        self.status.setWordWrap(True)
        right.addWidget(self.progress)
        right.addWidget(self.status)
        nav = QHBoxLayout()
        self.back = QPushButton("Back")
        self.back.setToolTip("The step before (nothing is undone: Edit > Undo does that).")
        self.back.clicked.connect(lambda: self._go(self.pages.currentIndex() - 1))
        self.stop = QPushButton("Stop")
        self.stop.setToolTip("Stop what is running. What is already done stays.")
        self.stop.clicked.connect(self._stop)
        self.stop.hide()
        self.next = QPushButton("Next")
        self.next.setDefault(True)
        self.next.setProperty("role", "primary")              # the one primary action on every step
        self.next.clicked.connect(self._next)
        self.close_button = QPushButton("Close")
        self.close_button.setProperty("role", "ghost")
        self.close_button.setToolTip("Close the wizard. Everything already added to the song stays "
                                     "(Edit > Undo takes a stage back).")
        self.close_button.clicked.connect(self.reject)
        nav.addWidget(self.back)
        nav.addStretch(1)
        nav.addWidget(self.stop)
        nav.addWidget(self.close_button)
        nav.addWidget(self.next)
        right.addLayout(nav)

        for build in (self._page_source, self._page_notes, self._page_style, self._page_arrange,
                      self._page_voice, self._page_sing):
            self.pages.addWidget(build())
        self._go(0)

    # ------------------------------------------------------------------ plumbing
    def _go(self, index: int) -> None:
        index = max(0, min(len(STEPS) - 1, index))
        self.pages.setCurrentIndex(index)
        self.steps.setCurrentRow(index)
        titles = [
            ("Your melody", "Pick the melody to arrange: a take in this song, an audio file, or sing it now. "
                            "Any words or syllables are fine -- only the notes are used."),
            ("The notes", "This is what was heard, already in your song on beats that follow your singing. Play it "
                          "(Space), click or drag the ruler to move through it, hear your take or the written "
                          "notes, and fix any wrong note in the editor. Check the meter and where bar 1 starts."),
            ("Style", "Choose the kind of a cappella arrangement and how it should sound."),
            ("Arrange", "The arranging engine writes the other tracks from music theory -- chords that fit your "
                        "melody, smooth voice leading, the style's rhythms -- and they drop into your song as you "
                        "watch. Play, solo and loop them; ask for another version, a section again, or a change "
                        "in words. Claude can offer its own take alongside."),
            ("Your AI voice", "The new tracks are sung in an AI copy of your voice. Make it from the melody "
                              "you sang, or use a voice you already have."),
            ("Sing", "Each new track is sung in your AI voice and added to it as a take. Stop at any time: "
                     "the tracks already sung stay."),
        ]
        self.title.setText(titles[index][0])
        # One line on the page; the whole explanation is a hover away.
        self.explain.setText(STEP_SHORT[index])
        self.explain.setToolTip(titles[index][1])
        self.back.setEnabled(index > 0 and not self._running)
        self.next.setText("Finish" if index == len(STEPS) - 1 else "Next")
        tips = ["Transcribe this melody into notes.", "Go on with these notes as the melody.",
                "Arrange in this style (the new tracks go into the song: one undo step).",
                "Keep this arrangement and go on to the voice.", "Go on to singing the new tracks.",
                "Close the wizard."]
        self.next.setToolTip(tips[index])
        self.status.setText("")
        enter = [self._enter_source, self._enter_notes, self._enter_style, self._enter_arrange,
                 self._enter_voice, self._enter_sing][index]
        enter()

    def _launch(self, work, then, label: str = "") -> None:
        if self._running:
            return                        # one job at a time: a second click must not start another
        signals, cancel = self._signals, self._cancel

        def go():
            try:
                signals.done.emit(work(lambda f, m: signals.progress.emit(float(f), str(m)), cancel))
            except Exception as exc:  # noqa: BLE001 - shown to the user
                signals.failed.emit(str(exc) or exc.__class__.__name__)

        self._then = then
        self._running = True
        self._cancel.clear()
        self.progress.setValue(0)
        self.progress.show()
        self.stop.show()
        for b in (self.next, self.back):
            b.setEnabled(False)
        self.pages.setEnabled(False)      # nothing on the page changes under the job
        self._status_role("")
        self.status.setText(label)
        threading.Thread(target=go, daemon=True).start()

    def _finish_job(self) -> None:
        self._running = False
        self.pages.setEnabled(True)
        self.progress.hide()
        self.stop.hide()
        self.next.setEnabled(True)
        self.back.setEnabled(self.pages.currentIndex() > 0)

    def _on_progress(self, f: float, m: str) -> None:
        self.progress.setValue(int(1000 * max(0.0, min(1.0, f))))
        if m:
            self.status.setText(m)

    def _on_done(self, value) -> None:
        self._finish_job()
        then, self._then = self._then, None
        if then is not None:
            then(value)

    def _on_failed(self, message: str) -> None:
        self._finish_job()
        then, self._then = self._then, None
        stopped = self._cancel.is_set() or message in ("Cancelled", "Stopped.")
        text = "Stopped. What was already done stays." if stopped else message
        if self.pages.currentIndex() == 5 and then is not None:
            # The sing step still places what finished -- after a real failure too, or the
            # tracks already sung are lost -- and its button comes back for another try.
            then(None)
            self.sing_button.setEnabled(True)
            if not stopped:
                placed = getattr(self, "placed", None)
                text = (f"Singing stopped part-way: {message}. "
                        + (f"Placed: {', '.join(placed)}. " if placed else "")
                        + "Press Sing the tracks to try again.")
        self._status_role("warn")
        show_problem(self.status, text)

    def _stop(self) -> None:
        self._cancel.set()
        self.status.setText("Stopping...")

    def reject(self) -> None:
        if self._running:
            self._stop()
            return
        self._finish_drop()
        self.playback.shutdown()
        super().reject()

    def accept(self) -> None:
        self._finish_drop()
        self.playback.shutdown()
        super().accept()

    def _status_role(self, role: str) -> None:
        """The status line's look by role ("" normal, "warn"), re-polished so the theme applies it."""
        self.status.setProperty("role", role)
        self.status.style().unpolish(self.status)
        self.status.style().polish(self.status)

    def done(self, result: int) -> None:
        """However the wizard closes, nothing it started keeps sounding."""
        self._finish_drop()
        self.playback.shutdown()
        super().done(result)

    def keyPressEvent(self, event) -> None:
        """Space plays and stops (except while typing)."""
        if event.key() == Qt.Key.Key_Space and not isinstance(self.focusWidget(), (QLineEdit, QPlainTextEdit)):
            if self._taps is not None:                   # tapping along: Space marks a downbeat
                self._tap()
                return
            self._toggle_play()
            return
        if event.key() == Qt.Key.Key_Return and self._taps is not None:
            self._tap_done()
            return
        super().keyPressEvent(event)

    def closeEvent(self, event) -> None:
        if self._running:
            self._stop()
            event.ignore()
            return
        super().closeEvent(event)

    def _warn(self, text: str) -> None:
        self._status_role("warn")
        self.status.setText(text)

    def _work_dir(self, what: str) -> Path:
        folder = self.studio.session.folder
        base = Path(folder) / "arrange" if folder else Path(tempfile.gettempdir()) / "strata-arrange"
        d = base / f"{what}-{dt.datetime.now().strftime('%Y%m%d-%H%M%S')}"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _next(self) -> None:
        i = self.pages.currentIndex()
        [self._leave_source, self._leave_notes, self._leave_style, self._leave_arrange, self._leave_voice,
         self._leave_sing][i]()

    # ------------------------------------------------------------------ 1. source
    def _page_source(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        self.src_group = QButtonGroup(w)
        self.src_take = QRadioButton("A take in this song")
        self.src_take.setToolTip("A recording already on one of this song's tracks.")
        self.take_list = QComboBox()
        self.take_list.setToolTip("Which take to arrange. Its track becomes the melody track.")
        self.src_file = QRadioButton("An audio file")
        self.src_file.setToolTip("A recording of you singing the melody (WAV, MP3, FLAC, OGG). It is "
                                 "added to the song on a new \"Melody\" track.")
        self.file_label = QLabel("(none chosen)")
        browse = QPushButton("Choose file...")
        browse.setToolTip("Pick the recording of your melody.")
        browse.clicked.connect(self._browse)
        self.src_record = QRadioButton("Sing it now")
        self.src_record.setToolTip("Record the melody on a new \"Melody\" track, with the metronome if it is on.")
        self.rec_button = QPushButton("Record")
        self.rec_button.setToolTip("Start recording on a new \"Melody\" track. Sing, then press Stop recording.")
        self.rec_button.clicked.connect(self._record)
        self.rec_stop = QPushButton("Stop recording")
        self.rec_stop.setToolTip("Stop: the take appears in the list above, ready to use.")
        self.rec_stop.clicked.connect(self._record_stop)
        self.rec_stop.setEnabled(False)
        for b in (self.src_take, self.src_file, self.src_record):
            self.src_group.addButton(b)
        grid = QGridLayout()
        grid.addWidget(self.src_take, 0, 0)
        grid.addWidget(self.take_list, 0, 1, 1, 2)
        grid.addWidget(self.src_file, 1, 0)
        grid.addWidget(self.file_label, 1, 1)
        grid.addWidget(browse, 1, 2)
        grid.addWidget(self.src_record, 2, 0)
        rec = QHBoxLayout()
        rec.addWidget(self.rec_button)
        rec.addWidget(self.rec_stop)
        rec.addStretch(1)
        grid.addLayout(rec, 2, 1, 1, 2)
        grid.setColumnStretch(1, 1)
        lay.addLayout(grid)
        tips = QLabel("Tips: sing clearly, one note at a time, in a quiet room. 15-30 seconds is plenty. "
                      "The words don't matter -- \"la\" or \"doo\" works as well as lyrics. A take in this "
                      "song is read exactly as the Pitch editor shows it -- your pitch fixes and quantizing "
                      "included -- on the song's own tempo, meter and bars.")
        tips.setWordWrap(True)
        tips.setProperty("role", "dim")
        compact(tips, "Tips: sing clearly, one note at a time.")
        lay.addWidget(tips)
        self.snap = QCheckBox("Move slightly out-of-tune notes onto the key's scale")
        self.snap.setChecked(True)
        self.snap.setToolTip("An untrained voice drifts: each note goes to the scale tone nearest to what you "
                             "sang. On the five test songs this found 95% of the tune's notes instead of 88%. "
                             "Untick for melodies with chromatic notes.")
        lay.addWidget(self.snap)
        self.find_tempo = QCheckBox("I sang freely, without the click: find the tempo and meter from my singing")
        self.find_tempo.setToolTip("Off: the song keeps its tempo, meter and bar 1, and the notes go on its grid "
                                   "(right for anything recorded to the click or already quantized).\n"
                                   "On: the beats are found from your singing and the song's tempo map follows "
                                   "you -- for a file sung without a click, in a song with nothing else in it yet.")
        lay.addWidget(self.find_tempo)
        for b in (self.src_take, self.src_file, self.src_record):
            b.toggled.connect(lambda _on: self._default_find_tempo())
        self.take_list.currentIndexChanged.connect(lambda _i: self._default_find_tempo())
        lay.addStretch(1)
        return w

    def _default_find_tempo(self) -> None:
        """Keep the song's tempo unless this is a file sung freely into a song with nothing else in it."""
        project = self.studio.project
        cid = self.take_list.currentData() if self.src_take.isChecked() else ""
        clip = project.clip_by_id(cid) if cid else None
        take = next((t for t in project.takes if clip is not None and t.id == clip.take_id), None)
        imported = self.src_file.isChecked() or (take is not None and not (take.input_name or "").strip()
                                                 and not clip.has_time_edits() and not clip.quantize.enabled)
        tm = project.score.tempo_map
        untouched = len(tm.events) <= 1 and abs(tm.bpm_at(0) - 120.0) < 1e-6
        empty = not A.song_has_tempo(project, clip.track_id if clip is not None else "")
        self.find_tempo.setChecked(bool(imported and untouched and empty))

    def _fill_takes(self, select: str = "") -> None:
        self.take_list.clear()
        project = self.studio.project
        for label, cid in AV.voice_takes(self.studio):
            clip = project.clip_by_id(cid)
            take = next((t for t in project.takes if clip is not None and t.id == clip.take_id), None)
            if take is not None and take.channels == 0:
                continue
            self.take_list.addItem(label, cid)
        # The take made from an imported file is left out of voice_takes (it is not a voice
        # sample), but it is this wizard's melody: list it, or Back + Next would quietly switch
        # to the first other take in the song.
        clip = project.clip_by_id(self.clip_id) if self.clip_id else None
        if clip is not None and self.take_list.findData(clip.id) < 0:
            take = next((t for t in project.takes if t.id == clip.take_id), None)
            track = project.track_by_id(clip.track_id)
            if take is not None:
                secs = (clip.source_end or take.duration) - clip.source_start
                self.take_list.addItem(f"{track.name if track else '?'} - {clip.name or take.name} "
                                       f"({secs:.0f} s)", clip.id)
        idx = self.take_list.findData(select or self.clip_id)
        if idx >= 0:
            self.take_list.setCurrentIndex(idx)

    def _enter_source(self) -> None:
        self._fill_takes()
        if self.take_list.count():
            self.src_take.setChecked(True)
        elif not self.src_file.isChecked():
            self.src_record.setChecked(True)
        self.take_list.setEnabled(self.take_list.count() > 0)
        self.src_take.setEnabled(self.take_list.count() > 0)
        self._default_find_tempo()

    def _browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Your melody", "", AUDIO_FILTER)
        if path:
            self.audio_file = path
            self.file_label.setText(Path(path).name)
            self.src_file.setChecked(True)

    def _record(self) -> None:
        studio = self.studio
        if not studio.audio.ready:
            self._warn("Audio is not running: open Audio > Audio settings, or record the melody in the song "
                       "and pick it as a take.")
            return
        track = next((t for t in studio.project.tracks if t.name == "Melody"), None) or \
            studio.add_track("Melody", PartRole.LEAD)
        studio.session.begin("arm")
        for t in studio.project.tracks:
            t.armed = t.id == track.id
        studio.session.commit("tracks")
        self.melody_track_id = track.id
        try:
            studio.start_recording()
        except Exception as exc:  # noqa: BLE001
            self._warn(str(exc))
            return
        self.rec_button.setEnabled(False)
        self.rec_stop.setEnabled(True)
        self.status.setText("Recording... sing your melody, then press Stop recording.")

    def _record_stop(self) -> None:
        self.studio.stop()
        self.rec_button.setEnabled(True)
        self.rec_stop.setEnabled(False)
        clips = [c for c in self.studio.project.clips if c.track_id == self.melody_track_id]
        newest = clips[-1].id if clips else ""
        self._fill_takes(newest)
        self.src_take.setEnabled(self.take_list.count() > 0)
        self.take_list.setEnabled(self.take_list.count() > 0)
        if newest:
            self.src_take.setChecked(True)
            self.status.setText("Recorded. Press Next to hear what notes were sung.")

    def _leave_source(self) -> None:
        studio = self.studio
        project = studio.project
        if self.src_file.isChecked():
            if not self.audio_file:
                self._warn("Choose the audio file first.")
                return
            problem = unreadable_audio(self.audio_file)
            if problem:
                self._warn(problem)
                return
            track = studio.add_track("Melody", PartRole.LEAD)
            studio.session.begin("arrange: melody take")
            try:
                _add_audio(studio, track, Path(self.audio_file), Path(self.audio_file).stem)
            except Exception as exc:  # noqa: BLE001 - told to the user; nothing is left behind
                studio.session.cancel()
                studio.delete_track(track.id)
                self._warn(f"Could not add \"{Path(self.audio_file).name}\" to the song ({exc}). "
                           "Try a WAV copy of it.")
                return
            studio.session.commit("tracks")
            studio.emit("project")
            self.clip_id = next(c.id for c in reversed(project.clips) if c.track_id == track.id)
            self.audio_file = ""
            self.src_take.setChecked(True)
        elif self.take_list.count():
            self.clip_id = self.take_list.currentData()
        if not self.clip_id:
            self._warn("Pick a take, choose a file, or record the melody first.")
            return
        clip = project.clip_by_id(self.clip_id)
        self.melody_track_id = clip.track_id
        work = self._work_dir("melody")
        tm = project.score.tempo_map
        keep_tempo = not self.find_tempo.isChecked()
        if not keep_tempo:
            wav = AV.take_audio(studio, self.clip_id, work / "melody.wav")

            def job(prog, cancel):
                return A.transcribe(wav, work, on_progress=prog, cancel=cancel)

            self.melody_wav = wav
            self._launch(job, lambda r: self._transcribed(r, False), "Listening to your melody...")
            return
        # The song's tempo, meter and bars stay. The notes are the Pitch editor's own -- corrected and
        # quantized as you hear them -- read straight from its analysis (no second pitch tracker, so no
        # different notes); only a take it finds no notes in goes to the AI engine, as heard.
        renderer = studio.renderer
        wav = work / "melody.wav"
        bpm = tm.bpm_at(clip.start_beat)

        def heard(prog, cancel):
            import soundfile as sf

            prog(0.05, "Reading the notes the Pitch editor shows...")
            audio = renderer.warped_clip_audio(clip)   # as heard: corrected, quantized, on the song's tempo
            sf.write(str(wav), audio, renderer.sample_rate)
            result = A.heard_melody(renderer, project, clip)
            if not result.get("notes"):
                result = A.transcribe(wav, work, bpm=bpm, on_progress=prog, cancel=cancel)
            return result

        self.melody_wav = wav
        self._launch(heard, lambda r: self._transcribed(r, True), "Reading your melody...")

    def _transcribed(self, result: dict, keep_tempo: bool) -> None:
        # A new transcript (perhaps of another take): nothing fitted to the last one carries over.
        self.grid, self.qnotes = None, []
        self.meter_choice, self.bar_one_note = 0, -1
        self.transcript = result
        self.keep_tempo = keep_tempo
        rows = result.get("notes", [])
        self.key = (int(result.get("key_root", 0)), str(result.get("key_mode", "major")))
        if keep_tempo and rows:
            self.key = self._song_key_if_it_fits(rows, self.key)
        if not keep_tempo and rows:
            self.grid, self.qnotes = G.fit_result(result)
            self.meter_guess = self.grid.beats_per_bar
            remembered = self._remembered_meter()
            if remembered:
                self.meter_choice = int(remembered.get("meter", 0))
                self.bar_one_note = int(remembered.get("bar_one_note", -1))
                if self.meter_choice:
                    self.grid, self.qnotes = G.fit_result(result, self.meter_choice)
            root, mode, _r = G.detect_key([n.pitch for n in self.qnotes],
                                          [n.end - n.start for n in self.qnotes], self.qnotes[-1].pitch)
            self.key = (root, mode)
        self._place()
        self._go(1)

    def _song_key_if_it_fits(self, rows, found: tuple[int, str]) -> tuple[int, str]:
        """The song's own key when it already has music in other tracks and the melody fits that key about as
        well as the key guessed from the melody alone. A dozen bars of tune often fit two keys (D major or F#
        minor share almost every note); the guess used to replace the key of a song whose other parts were
        written in it, and the harmony came back in the wrong key."""
        import numpy as np

        project = self.studio.project
        score = project.score
        others = [t for t in project.tracks if t.id != self.melody_track_id]
        if not any((part := project.part_for_track(t)) is not None and part.notes for t in others):
            return found
        song = (int(getattr(score, "key_root", 0)) % 12, str(getattr(score, "key_mode", "major")))
        if song == found:
            return found
        hist = np.zeros(12)
        for r in rows:
            hist[int(r[2]) % 12] += max(0.0, float(r[1]) - float(r[0]))
        if hist.sum() <= 0:
            return found

        def fit(key: tuple[int, str]) -> float:
            prof = G.MAJOR if key[1] == "major" else G.MINOR
            return float(np.corrcoef(hist, np.roll(prof, key[0]))[0, 1])

        return song if fit(song) >= fit(found) - 0.12 else found

    def _place(self) -> None:
        """Put the melody into the song: its notes on the singer's beats (or the song's own tempo), the key, the
        meter and bar 1 -- one undo step each time it is placed (again)."""
        studio, project = self.studio, self.studio.project
        clip = project.clip_by_id(self.clip_id)
        track = project.track_by_id(self.melody_track_id)
        snap = self.snap.isChecked()
        root, mode = self.key
        if self.keep_tempo or self.grid is None:
            q = clip.quantize
            step = 4.0 / max(1, int(q.grid_division)) if q.enabled and q.grid_division else None
            notes = A.melody_notes(self.transcript, project.score.tempo_map, offset_beat=clip.start_beat,
                                   snap=snap, root=root, mode=mode, grid=step)
            part = A.set_melody(studio, track, notes, key=self.key)
        else:
            rows = self.transcript["notes"]
            meter = self.meter_choice or None
            want = {3: "3/4", 4: "4/4", 6: "6/8"}.get(meter or 0)
            if want and want != G.meter_label(self.grid):
                self.grid, self.qnotes = G.fit_result(self.transcript, meter)
            if 0 <= self.bar_one_note < len(self.qnotes):
                self.grid.downbeat = int(round(self.qnotes[self.bar_one_note].start))
            place = A.place_on_grid(self.grid, self.qnotes, root, mode, snap)
            part = A.set_melody(studio, track, place.notes, key=self.key, clip_id=self.clip_id,
                                clip_start=place.clip_start, tempo_map=place.tempo_map)
            del rows
        self.applied_melody = True
        self.melody = sorted(part.notes, key=lambda n: n.start_beat)
        self.song = A.song_from_project(project, part)
        if hasattr(self, "notes_editor"):
            self.notes_editor.refresh()
            self.notes_editor.show_track(self.melody_track_id)

    # ------------------------------------------------------------------ playback (one adapter)
    def _transport_row(self, with_ab: bool = True) -> tuple[QHBoxLayout, QPushButton]:
        row = QHBoxLayout()
        play = QPushButton("Play")
        play.setIcon(icon("play"))
        play.setToolTip("Play from the playhead, or stop (Space). Click or drag the ruler to move the playhead; "
                        "Shift-drag on the ruler to loop those bars.")
        play.clicked.connect(lambda: self._toggle_play())
        row.addWidget(play)
        loop = QCheckBox("Loop")
        loop.setToolTip("Repeat the melody's bars (or the bars you Shift-dragged on the ruler) while playing.")
        loop.toggled.connect(self._loop_toggled)
        row.addWidget(loop)
        if with_ab:
            ab = QComboBox()
            ab.addItem("Hear: my take", "take")
            ab.addItem("Hear: the written notes", "guide")
            ab.setToolTip("A/B: your recording, or the notes as transcribed (the guide tone) -- the quickest way "
                          "to hear a wrong note.")
            ab.currentIndexChanged.connect(lambda _i, ab=ab: self.playback.hear(self.melody_track_id,
                                                                                ab.currentData()))
            row.addWidget(ab)
        self._play_buttons = getattr(self, "_play_buttons", []) + [play]
        self._loop_boxes = getattr(self, "_loop_boxes", []) + [loop]
        return row, play

    def _toggle_play(self) -> None:
        if not self.playback.ready:
            self._warn("Audio is not running, so nothing can be heard (Audio > Audio settings).")
            return
        self.playback.toggle()

    def _play_state(self, playing: bool) -> None:
        for b in getattr(self, "_play_buttons", []):
            b.setText("Stop" if playing else "Play")
            b.setIcon(icon("stop" if playing else "play", theme.PLAY if playing else None))

    def _playhead(self, beat: float) -> None:
        for ed in (getattr(self, "notes_editor", None), getattr(self, "arr_editor", None)):
            if ed is not None and ed.isVisible():
                ed.set_playhead(beat)

    def _loop_toggled(self, on: bool) -> None:
        if on and self.song is not None:
            a, b = getattr(self, "_loop_span", None) or (self.song.start, self.song.end)
            self.playback.loop(a, b)
        else:
            self.playback.clear_loop()
        for box in getattr(self, "_loop_boxes", []):
            box.blockSignals(True)
            box.setChecked(on)
            box.blockSignals(False)

    def _editor(self) -> NoteEditor:
        ed = NoteEditor(self.studio)
        ed.setToolTip("The app's note editor: click a note to hear it, drag to move it, double-click to add one. "
                      "Other tracks are shown faintly behind it.")
        ed.ruler.installEventFilter(self)
        if hasattr(ed, "lanes"):                 # velocity and expression lanes: the Notes tab's, not the wizard's
            ed.lanes.hide()
        return ed

    def eventFilter(self, obj, event) -> bool:
        """Shift-drag on an editor's ruler sets the loop to those bars."""
        from PySide6.QtCore import QEvent

        rulers = [getattr(e, "ruler", None) for e in (getattr(self, "notes_editor", None),
                                                      getattr(self, "arr_editor", None)) if e is not None]
        if obj in rulers and event.type() in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease):
            shift = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            beat = obj.beat_at(int(event.position().x()))
            if event.type() == QEvent.Type.MouseButtonPress and shift:
                self._loop_from = beat
                return True
            if event.type() == QEvent.Type.MouseButtonRelease and getattr(self, "_loop_from", None) is not None:
                a, b = sorted((self._loop_from, beat))
                self._loop_from = None
                tm = self.studio.project.score.tempo_map
                a = tm.bar_to_beat(tm.beat_to_bar(a)[0])
                b = tm.bar_to_beat(tm.beat_to_bar(max(a, b - 1e-6))[0] + 1)
                self._loop_span = (a, b)
                self._loop_toggled(True)
                self.status.setText(f"Looping bars {tm.beat_to_bar(a)[0] + 1}-{tm.beat_to_bar(b - 1e-6)[0] + 1}. "
                                    "Untick Loop to play on.")
                return True
        return super().eventFilter(obj, event)

    # ------------------------------------------------------------------ 2. notes
    def _page_notes(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        self.notes_summary = QLabel()
        self.notes_summary.setWordWrap(True)
        lay.addWidget(self.notes_summary)
        meter_row = QHBoxLayout()
        meter_row.addWidget(self._caption("Beats in a bar"))
        self.meter_group = QButtonGroup(w)
        self.meter_group.setExclusive(True)
        self.meter_buttons: dict[int, QPushButton] = {}
        self.listen_buttons: dict[int, QPushButton] = {}
        for value, label, tip in (
            (3, "3/4", "Three beats a bar, like a waltz (Amazing Grace, Silent Night)."),
            (4, "4/4", "Four beats a bar (or two: 2/4 reads the same) -- most songs."),
            (6, "6/8", "Two beats a bar, each split in three: a lilting jig or lullaby feel."),
        ):
            b = QPushButton(label)
            b.setCheckable(True)
            b.setMinimumSize(76, theme.HEIGHT_L)
            f = b.font()
            f.setPixelSize(theme.FONT_LABEL)
            f.setBold(True)
            b.setFont(f)
            b.setToolTip(tip + " Click to use it; the notes are placed again at once.")
            b.clicked.connect(lambda _c=False, v=value: self._meter_picked(v))
            self.meter_group.addButton(b)
            self.meter_buttons[value] = b
            listen = QPushButton()
            listen.setIcon(icon("play"))
            listen.setProperty("role", "ghost")
            listen.setFixedWidth(theme.HEIGHT_L)
            listen.setToolTip(f"Listen: your take with a click in {label}, the first beat of each bar accented. "
                              "The one that clicks along with you is right. Click again to stop.")
            listen.clicked.connect(lambda _c=False, v=value: self._listen_meter(v))
            self.listen_buttons[value] = listen
            meter_row.addWidget(b)
            meter_row.addWidget(listen)
            meter_row.addSpacing(theme.SPACE_S)
        self.meter_badge = QLabel()
        self.meter_badge.setProperty("role", "badge-warn")
        self.meter_badge.setToolTip("Found from where your long notes fall. Free singing makes this hard to hear, so "
                                    "it is worth a listen.")
        meter_row.addWidget(self.meter_badge)
        meter_row.addSpacing(theme.SPACE_M)
        self.tap = QPushButton("Tap the downbeats...")
        self.tap.setIcon(icon("metronome"))
        self.tap.setToolTip("Your take plays: press Space (or this button) on the first beat of every bar for a few "
                            "bars. The bar length and where bar 1 starts are set from your taps.")
        self.tap.clicked.connect(self._tap_clicked)
        meter_row.addWidget(self.tap)
        meter_row.addStretch(1)
        lay.addLayout(meter_row)
        row = QHBoxLayout()
        self.bar_one = QSpinBox()
        self.bar_one.setRange(1, 1)
        self.bar_one.setToolTip("The note on the first strong beat. Notes before it are a pickup, sung at the end "
                                "of bar 1. E.g. \"A-MA-zing\": the 2nd note.")
        self.bar_one.valueChanged.connect(self._bar_one_changed)
        self.key_root = QComboBox()
        self.key_root.addItems(KEYS)
        self.key_root.setToolTip("The song's key, found from your melody and its last note. Change it if it is wrong.")
        self.key_mode = QComboBox()
        self.key_mode.addItems(["major", "minor"])
        self.key_mode.setToolTip("Major or minor.")
        resnap = QPushButton("Apply key")
        resnap.setToolTip("Place the notes again in this key: slightly out-of-tune notes move onto its scale "
                          "(edits you made by hand are replaced).")
        resnap.clicked.connect(self._resnap)
        for label, wdg in (("First downbeat on note", self.bar_one), ("Key", self.key_root)):
            row.addWidget(QLabel(label))
            row.addWidget(wdg)
        row.addWidget(self.key_mode)
        row.addWidget(resnap)
        row.addStretch(1)
        lay.addLayout(row)
        trow, _play = self._transport_row()
        trow.addStretch(1)
        lay.addLayout(trow)
        self.notes_editor = self._editor()
        lay.addWidget(self.notes_editor, 1)
        return w

    def _enter_notes(self) -> None:
        if self.transcript is None:
            return
        self.key_root.setCurrentIndex(self.key[0])
        self.key_mode.setCurrentText(self.key[1])
        free = self.grid is not None and not self.keep_tempo
        for b in list(self.meter_buttons.values()) + list(self.listen_buttons.values()) + [self.tap]:
            b.setEnabled(free)
        self.bar_one.setEnabled(free)
        if self.keep_tempo:
            sig = self.studio.project.score.tempo_map.signature_at_bar(0)
            mine = {(3, 4): 3, (4, 4): 4, (2, 4): 4, (6, 8): 6}.get((sig.numerator, sig.denominator))
            for v, b in self.meter_buttons.items():
                b.setChecked(v == mine)
            self.meter_badge.setText(f"the song's own {sig.numerator}/{sig.denominator}")
            self.meter_badge.setProperty("role", "badge")
            self.meter_badge.style().unpolish(self.meter_badge)
            self.meter_badge.style().polish(self.meter_badge)
        elif self.grid is not None:
            current = {"3/4": 3, "4/4": 4, "6/8": 6}[G.meter_label(self.grid)]
            self.meter_buttons[current].setChecked(True)
            if self.meter_choice:
                self.meter_badge.setText("your choice (remembered)")
                self.meter_badge.setProperty("role", "badge")
            else:
                sure = "fairly sure" if self.grid.meter_margin > 0.15 else "not sure -- listen"
                self.meter_badge.setText(f"best guess: {G.meter_label(self.grid)} ({sure})")
                self.meter_badge.setProperty("role", "badge-warn")
            self.meter_badge.style().unpolish(self.meter_badge)
            self.meter_badge.style().polish(self.meter_badge)
        if self.grid is not None and self.qnotes:
            self.bar_one.blockSignals(True)
            self.bar_one.setRange(1, len(self.qnotes))
            first = next((i for i, n in enumerate(self.qnotes) if n.start >= self.grid.downbeat - 1e-6), 0)
            self.bar_one.setValue(first + 1)
            self.bar_one.blockSignals(False)
        self.notes_editor.refresh()
        self.notes_editor.show_track(self.melody_track_id)
        self._notes_changed()

    def _notes_changed(self) -> None:
        r = self.transcript or {}
        n = self.melody
        rng = f"{name_of(min(x.pitch for x in n), False)}-{name_of(max(x.pitch for x in n), False)}" if n else "-"
        tm = self.studio.project.score.tempo_map
        bars = tm.beat_to_bar(n[-1].end_beat - 1e-6)[0] - tm.beat_to_bar(n[0].start_beat)[0] + 1 if n else 0
        if self.grid is not None and not self.keep_tempo:
            sure = "fairly sure" if self.grid.meter_margin > 0.15 else "not sure -- listen and check"
            timing = (f"Beats follow your singing (about {self.grid.bpm:.0f} BPM), in {G.meter_label(self.grid)}"
                      f"{'' if self.meter_choice else ' (' + sure + ')'}. {G.on_grid_share(self.qnotes):.0%} of the "
                      f"notes sit on a beat or half beat.")
        else:
            sig = tm.signature_at_bar(0)
            timing = (f"The song's own tempo ({tm.bpm_at(0):.0f} BPM), {sig.numerator}/{sig.denominator} and bars "
                      f"are kept{', and the notes are the Pitch editor' + chr(39) + 's, as corrected' if r.get('source') == 'pitch editor' else ''}.")
        self.notes_summary.setText(
            f"<b>{len(n)} notes</b>, {rng}, over {bars} bars, key {KEYS[self.key[0]]} {self.key[1]}. {timing}"
            + ("" if r.get("source") == "pitch editor" else
               f" {r.get('sung_seconds', 0):.0f} s of singing heard; {max(0, r.get('raw_notes', len(n)) - len(n))} "
               "scoops and slides folded into the notes they lead to."))

    def _caption(self, text: str) -> QLabel:
        lab = QLabel(text)
        lab.setProperty("role", "caption")
        return lab

    def _meter_picked(self, value: int, bar_one_beat: int | None = None) -> None:
        """A meter chosen (a toggle, or the taps): place the notes again, and remember it for this take."""
        self.playback.stop()
        self.meter_choice = value
        if self.transcript:
            self.grid, self.qnotes = G.fit_result(self.transcript, value)
        self.bar_one_note = -1
        if bar_one_beat is not None and self.qnotes:
            self.bar_one_note = min(range(len(self.qnotes)), key=lambda i: abs(self.qnotes[i].start - bar_one_beat))
        self._place()
        self._remember_meter()
        self._enter_notes()
        self.status.setText(f"Now in {G.meter_label(self.grid)}. Press Play to check.")
        self.status.setToolTip("Press Play to hear the bars, or listen to your take with the click.")

    def _bar_one_changed(self, value: int) -> None:
        self.bar_one_note = value - 1
        self._place()
        self._remember_meter()
        self._notes_changed()

    # -- hearing a meter, tapping one ----------------------------------------------------
    def _take_audio(self):
        import soundfile as sf

        y, sr = sf.read(str(self.melody_wav), dtype="float32", always_2d=True)
        return y.mean(axis=1), int(sr)

    def _listen_meter(self, value: int) -> None:
        """The take with a click in this meter (downbeats accented), through the shared playback model."""
        import numpy as np

        if getattr(self, "_listening", None) == value and self.playback.playing:
            self.playback.stop()
            self._listening = None
            return
        if not self.transcript or not getattr(self, "melody_wav", None):
            return
        audio, sr = self._take_audio()
        grid, _q = G.fit_result(self.transcript, value)
        down = grid.downbeat
        per_bar = grid.beats_per_bar
        sub = 3 if value == 6 else 1                     # 6/8: tick the three eighths of each beat, softly
        click = np.zeros_like(audio)
        n = int(0.03 * sr)
        t = np.arange(n) / sr
        for k in range(len(grid.beats)):
            for j in range(sub):
                when = grid.time_of(k + j / sub)
                a = int(when * sr)
                if a < 0 or a + n >= len(click):
                    continue
                strong = j == 0 and (k - down) % per_bar == 0
                freq, amp = (1760.0, 0.6) if strong else ((1175.0, 0.35) if j == 0 else (1175.0, 0.15))
                click[a:a + n] += amp * np.sin(2 * np.pi * freq * t) * np.exp(-t / 0.008)
        peak = float(np.max(np.abs(audio))) or 1.0
        mix = (0.7 * audio / peak + click).astype(np.float32)
        if self.playback.play_audio(f"take in {G.meter_label(grid)}", mix, sr):
            self._listening = value
            self.status.setText(f"Click in {G.meter_label(grid)}: the high click is beat 1.")
            self.status.setToolTip("Does it feel right with your singing? Click the toggle to use that meter.")
        else:
            self._warn("Audio is not running, so nothing can be heard (Audio > Audio settings).")

    def _tap_clicked(self) -> None:
        if self._taps is None:
            self._tap_start()
        else:
            self._tap(manual=True)

    def _tap_start(self) -> None:
        if not self.transcript or not getattr(self, "melody_wav", None):
            return
        audio, sr = self._take_audio()
        if not self.playback.play_audio("tap along", audio, sr):
            self._warn("Audio is off: see Audio > Audio settings.")
            return
        self._taps = []
        self.tap.setText("Tap (0)")
        self.status.setText("Tap Space on each bar's first beat.")
        self.status.setToolTip("As your take plays, tap Space on the first beat of every bar, four or more bars. "
                               "It stops by itself after eight taps (or press Return).")
        self.setFocus()

    def _tap(self, manual: bool = False) -> None:
        pb = getattr(self.studio, "playback", None)
        if self._taps is None or pb is None:
            return
        self._taps.append(float(pb.source_position()))
        self.tap.setText(f"Tap ({len(self._taps)})")
        if len(self._taps) >= 8:
            self._tap_done()

    def _tap_done(self) -> None:
        taps, self._taps = self._taps or [], None
        self.tap.setText("Tap the downbeats...")
        self.playback.stop()
        if len(taps) < 3:
            self._warn("Tap at least three downbeats to set the bars.")
            return
        grid, _q = G.fit_result(self.transcript)
        meter, first = G.meter_from_taps(taps, grid)
        fitted, _q2 = G.fit_result(self.transcript, meter)
        self._meter_picked(meter, bar_one_beat=round(fitted.beat_of(taps[0])))
        self.status.setText(f"From your taps: {G.meter_label(self.grid)}, bar 1 on note {self.bar_one_note + 1}.")

    # -- remembered per take --------------------------------------------------------------
    def _meter_file(self):
        folder = self.studio.session.folder
        return (Path(folder) / "arrange" / "meter-choices.json") if folder else None

    def _remembered_meter(self) -> dict:
        import json

        f = self._meter_file()
        try:
            return json.loads(f.read_text(encoding="utf-8")).get(self.clip_id, {}) if f and f.exists() else {}
        except (OSError, ValueError):
            return {}

    def _remember_meter(self) -> None:
        import json

        f = self._meter_file()
        if f is None or not self.meter_choice:
            return
        try:
            data = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
        except (OSError, ValueError):
            data = {}
        data[self.clip_id] = {"meter": self.meter_choice, "bar_one_note": self.bar_one_note}
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(data, indent=1), encoding="utf-8")

    def _resnap(self) -> None:
        self.key = (self.key_root.currentIndex(), self.key_mode.currentText())
        self._place()
        self._notes_changed()

    def _leave_notes(self) -> None:
        project = self.studio.project
        track = project.track_by_id(self.melody_track_id)
        part = project.score.part_by_id(track.part_id) if track and track.part_id else None
        if part is None or not part.notes:
            self._warn("There are no notes: go back and pick a take with singing in it.")
            return
        self.melody = sorted(part.notes, key=lambda n: n.start_beat)
        self.song = A.song_from_project(project, part)          # with any notes fixed by hand
        self._go(2)

    # ------------------------------------------------------------------ 3. style
    def _page_style(self) -> QWidget:
        w = QWidget()
        lay = QHBoxLayout(w)
        self.style_list = QListWidget()
        self.style_list.setToolTip("The a cappella style to arrange in.")
        for s in A.STYLES:
            item = QListWidgetItem(s.name)
            item.setData(Qt.ItemDataRole.UserRole, s.key)
            item.setToolTip(s.blurb)
            self.style_list.addItem(item)
        self.style_list.setFixedWidth(300)
        self.style_list.currentRowChanged.connect(self._style_chosen)
        lay.addWidget(self.style_list)
        right = QVBoxLayout()
        self.style_blurb = QLabel()
        self.style_blurb.setWordWrap(True)
        self.style_texture = QPlainTextEdit()
        self.style_texture.setReadOnly(True)
        self.style_texture.setFont(theme.mono_font(10))
        self.style_texture.setMaximumHeight(120)
        self.style_texture.setToolTip("What the texture looks like: a few bars, top voice first. K = kick, "
                                      "S = snare.")
        right.addWidget(self.style_blurb)
        right.addWidget(QLabel("The texture:"))
        right.addWidget(self.style_texture)
        grid = QGridLayout()
        self.n_voices = QSpinBox()
        self.n_voices.setRange(3, 6)
        self.n_voices.setToolTip("How many sung tracks in all, your melody and the bass included (vocal "
                                 "percussion is extra).")
        self.n_voices.valueChanged.connect(self._fill_melody_voice)
        self.melody_voice = QComboBox()
        self.melody_voice.setToolTip("Which voice, from the top, sings your melody. Barbershop puts it second "
                                     "(the lead), with the tenor above.")
        self.with_bass = QCheckBox("A bass voice")
        self.with_bass.setToolTip("The lowest track sings a bass line (roots, walking lines, 'dm' or 'bom').")
        self.with_bass.toggled.connect(self._fill_melody_voice)
        self.with_perc = QCheckBox("Vocal percussion")
        self.with_perc.setToolTip("Add a beatbox groove on a beat track (edit it later in the Beat Box).")
        self.complexity = QComboBox()
        for k in A.COMPLEXITY:
            self.complexity.addItem(k.capitalize(), k)
        self.complexity.setCurrentIndex(self.complexity.findData("medium"))
        self.complexity.setToolTip("Simple: easy to learn, moves with the melody. Rich: extended chords and "
                                   "moving inner voices.")
        self.feel = QComboBox()
        self.feel.addItems(A.FEELS)
        self.feel.setToolTip("The style's rhythm: its meter (4/4, 6/8, 3/4), swing, pushed beats and tempo. With "
                             "the box below ticked it rewrites the whole song, your melody included.")
        # Off by default: arranging must not quietly change the tune you sang. Ticked, it says what happens.
        self.restyle_box = QCheckBox("Restyle my melody too (changes its rhythm)")
        self.restyle_box.setChecked(False)
        self.restyle_note = QLabel("Your melody is re-rhythmed into this feel on a new track; your own take "
                                   "is kept, muted.")
        self.restyle_note.setProperty("role", "dim")
        self.restyle_note.setWordWrap(True)
        self.restyle_note.setVisible(False)
        self.restyle_box.toggled.connect(self.restyle_note.setVisible)
        self.restyle_box.setToolTip(
            "Ticked: the whole song is rewritten into the style -- your melody's rhythm moves into the feel "
            "(swing, a 6/8 lilt, a waltz, pushed beats), the song takes the feel's meter and tempo, and the new "
            "melody goes on a track of its own to be sung with the rest. Your own take is muted, not changed.\n"
            "Unticked: your melody stays exactly as sung and the parts are written around it, straight.")
        self.syllables = QComboBox()
        for k, label in A.SYLLABLES.items():
            self.syllables.addItem(f"{k} -- {label}", k)
        self.syllables.setToolTip("What the backing sings: your melody's words, rhythmic syllables, or open "
                                  "vowels. Claude never writes lyrics.")
        self.extra = QLineEdit()
        self.extra.setPlaceholderText("Anything else? e.g. \"build into the last chorus\", \"keep it sparse\"")
        self.extra.setToolTip("Your own direction for the arrangement, in plain words.")
        rows = [("Voices", self.n_voices), ("Melody sung by", self.melody_voice), ("", self.with_bass),
                ("", self.with_perc), ("Complexity", self.complexity), ("Feel", self.feel), ("", self.restyle_box),
                ("", self.restyle_note), ("Syllables", self.syllables), ("Notes", self.extra)]
        for r, (label, widget) in enumerate(rows):
            grid.addWidget(QLabel(label), r, 0)
            grid.addWidget(widget, r, 1)
        right.addLayout(grid)
        self.plan_label = QLabel()
        self.plan_label.setWordWrap(True)
        self.plan_label.setProperty("role", "dim")
        right.addWidget(self.plan_label)
        right.addStretch(1)
        for wdg in (self.n_voices, self.melody_voice, self.with_bass):
            sig = getattr(wdg, "valueChanged", None) or getattr(wdg, "currentIndexChanged", None) or wdg.toggled
            sig.connect(lambda *_: self._show_plan())
        lay.addLayout(right, 1)
        return w

    def _style_chosen(self, row: int) -> None:
        if row < 0:
            return
        s = A.STYLES[row]
        # The name and its gist; the full description is the tooltip (and the list item's).
        gist = s.blurb.split(":")[0].strip()
        if len(gist.split()) > 8:
            gist = " ".join(gist.split()[:7]) + "…"
        self.style_blurb.setText(f"<b>{s.name}</b><br>{gist}")
        self.style_blurb.setToolTip(s.blurb)
        self.style_texture.setPlainText(s.texture)
        spec = A.Spec.for_style(s.key)
        self.n_voices.blockSignals(True)
        self.n_voices.setValue(spec.voices)
        self.n_voices.blockSignals(False)
        self.with_bass.setChecked(spec.bass)
        self.with_perc.setChecked(spec.perc)
        self._fill_melody_voice()
        import statistics

        median = statistics.median([n.pitch for n in self.song.melody]) if self.song and self.song.melody else 60
        self.melody_voice.setCurrentIndex(min(A.default_melody_voice(spec, median), self.melody_voice.count() - 1))
        self.feel.setCurrentText(spec.feel)
        self.syllables.setCurrentIndex(max(0, self.syllables.findData(spec.syllables)))
        self._show_plan()

    def _fill_melody_voice(self) -> None:
        keep = self.melody_voice.currentIndex()
        self.melody_voice.blockSignals(True)
        self.melody_voice.clear()
        n = self.n_voices.value() - (1 if self.with_bass.isChecked() else 0)
        for i in range(max(1, n)):
            self.melody_voice.addItem(["The top voice", "The 2nd voice", "The 3rd voice", "The 4th voice",
                                       "The 5th voice", "The 6th voice"][i], i)
        self.melody_voice.setCurrentIndex(max(0, min(keep, self.melody_voice.count() - 1)))
        self.melody_voice.blockSignals(False)
        self._show_plan()

    def _spec(self) -> A.Spec:
        row = max(0, self.style_list.currentRow())
        return A.Spec(style=A.STYLES[row].key, voices=self.n_voices.value(),
                      melody_from_top=max(0, self.melody_voice.currentIndex()), bass=self.with_bass.isChecked(),
                      perc=self.with_perc.isChecked(), complexity=self.complexity.currentData(),
                      feel=self.feel.currentText(), syllables=self.syllables.currentData(), notes=self.extra.text(),
                      restyle=self.restyle_box.isChecked())

    def _plans(self, spec: A.Spec) -> list[A.VoicePlan]:
        ps = [n.pitch for n in self.song.melody] if self.song and self.song.melody else [60, 67]
        return A.plan_voices(spec, min(ps), max(ps))

    def _show_plan(self) -> None:
        if not hasattr(self, "plan_label") or self.song is None:
            return
        plans = self._plans(self._spec())
        import statistics

        low = statistics.median([n.pitch for n in self.song.melody]) < A.LOW_MELODY if self.song.melody else False
        self.plan_label.setText(("Your melody is low, so by default it sits in the middle, with voices above "
                                 "it as well as below. " if low else "") + "The tracks, top to bottom: " + ", ".join(
            f"{p.name} ({name_of(p.lo, False)}-{name_of(p.hi, False)}{', your melody' if p.melody else ''})"
            for p in plans))

    def _enter_style(self) -> None:
        if self.style_list.currentRow() < 0:
            self.style_list.setCurrentRow(0)
        self._show_plan()

    def _leave_style(self) -> None:
        self.spec = self._spec()
        self._go(3)

    # ------------------------------------------------------------------ 4. arrange
    def _page_arrange(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        top = QHBoxLayout()
        self.again = QPushButton("Another version")
        self.again.setIcon(icon("wand"))
        self.again.setToolTip("A different arrangement in the same style: other chords where the melody allows, "
                              "other rhythms. Kept tracks stay as they are.")
        self.again.clicked.connect(self._another)
        self.section_pick = QComboBox()
        self.section_pick.setToolTip("A section (or a few bars) to write again.")
        self.redo_section = QPushButton("Redo this section")
        self.redo_section.setToolTip("New chords for the chosen section; everything else stays as it is.")
        self.redo_section.clicked.connect(self._redo_section)
        self.ask = QPushButton("Ask Claude for a take")
        self.ask.setIcon(icon("sparkles"))
        self.ask.setToolTip("Claude reads the engine's options and directs it (which chords per section, how full "
                            "each section is). Runs in the background on your Claude plan; the engine's version stays "
                            "until you choose Claude's.")
        self.ask.clicked.connect(self._ask_claude)
        self.use_claude = QPushButton("Use Claude's take")
        self.use_claude.setToolTip("Put Claude's take in the song instead (one undo step).")
        self.use_claude.clicked.connect(lambda: self._use(self.claude_result, "Claude's take"))
        self.use_engine = QPushButton("Back to the engine's")
        self.use_engine.setToolTip("Put the engine's own version back.")
        self.use_engine.clicked.connect(lambda: self._use(self.engine_result, "the engine's version"))
        for b in (self.again, self.section_pick, self.redo_section, self.ask, self.use_claude, self.use_engine):
            top.addWidget(b)
        top.addStretch(1)
        lay.addLayout(top)
        cmd = QHBoxLayout()
        self.command = QLineEdit()
        self.command.setPlaceholderText("Tell it what to change, e.g. \"make the altos simpler in the chorus\", "
                                        "\"busier bass\", \"more energy at the end\", \"different chords in "
                                        "the verse\"")
        self.command.setToolTip("Plain words, read by the app (no Claude call): who (a track, \"everyone\"), where "
                                "(a section, \"the end\"), and what (simpler, busier, higher, lower, more energy, "
                                "more or fewer chords, different chords, pads, sing the words together).")
        self.command.returnPressed.connect(self._command)
        apply_cmd = QPushButton("Change it")
        apply_cmd.setToolTip("Apply the change and arrange again (instant).")
        apply_cmd.clicked.connect(self._command)
        cmd.addWidget(self.command, 1)
        cmd.addWidget(apply_cmd)
        lay.addLayout(cmd)
        self.replace_box = QCheckBox()
        self.replace_box.setToolTip("Your song already has tracks for some of these voices. Ticked: the arrangement's "
                                    "notes are written into those tracks (their recordings stay as they are). "
                                    "Unticked: new tracks are added beside them, named \"(arranged)\".")
        self.replace_box.toggled.connect(self._replace_toggled)
        self.replace_box.hide()
        lay.addWidget(self.replace_box)
        trow, _play = self._transport_row()
        self.chords_label = QLabel()
        self.chords_label.setWordWrap(True)
        self.chords_label.setProperty("role", "dim")
        self.chords_label.setToolTip("The chords, bar by bar.")
        trow.addWidget(self.chords_label, 1)
        lay.addLayout(trow)
        self.arr_editor = self._editor()
        lay.addWidget(self.arr_editor, 1)
        bottom = QHBoxLayout()
        self.voice_table = QTableWidget(0, 5)
        self.voice_table.setHorizontalHeaderLabels(["Keep", "Solo", "Mute", "Track", "What it sings"])
        self.voice_table.verticalHeader().setVisible(False)
        self.voice_table.horizontalHeader().setStretchLastSection(True)
        self.voice_table.setToolTip("Keep: hold a track as it is while the others change. Solo / Mute: what you "
                                    "hear (the song itself is not changed). Click a track's name to edit its notes.")
        self.voice_table.setMinimumHeight(170)
        self.voice_table.setMaximumHeight(200)
        self.voice_table.cellClicked.connect(self._voice_clicked)
        bottom.addWidget(self.voice_table, 3)
        self.check_report = QPlainTextEdit()
        self.check_report.setReadOnly(True)
        self.check_report.setMinimumHeight(170)
        self.check_report.setMaximumHeight(200)
        self.check_report.setToolTip("How the arrangement measures up: the checks, and the numbers the engine is "
                                     "tested against.")
        bottom.addWidget(self.check_report, 2)
        lay.addLayout(bottom)
        return w

    def _sections(self) -> list[tuple[str, float, float]]:
        return EN._sections(self.song) if self.song is not None else []

    def _enter_arrange(self) -> None:
        self.section_pick.clear()
        if self.song is not None:
            spans = self._sections()
            if len(spans) <= 1:
                tm = self.song.tempo_map
                b0 = tm.beat_to_bar(self.song.start)[0]
                b1 = tm.beat_to_bar(self.song.end - 1e-6)[0]
                spans = [(f"Bars {b + 1}-{min(b + 4, b1 + 1)}", tm.bar_to_beat(b),
                          min(self.song.end, tm.bar_to_beat(b + 4))) for b in range(b0, b1 + 1, 4)]
            for name, a, b in spans:
                self.section_pick.addItem(name, (name, a, b))
        spec_now = self._arrange_key()
        if self.engine_result is None or getattr(self, "_arranged_spec", None) != spec_now:
            self.knobs, self.version = EN.Knobs(), 0
            self._solve()
        else:
            self._show_arrangement()

    def _arrange_key(self):
        """What the arrangement was written against: the style and the melody. A melody note fixed (or
        another take picked) after going Back must re-arrange, not keep harmony for the old tune."""
        melody = tuple((round(n.start_beat, 4), round(n.duration, 4), n.pitch)
                       for n in (getattr(self, "melody", None) or []))
        return (self.spec, melody)

    def _locked(self) -> dict[str, list]:
        if self.arr is None:
            return {}
        return {v.plan.name: list(v.notes) for v in self.arr.voices if v.locked and not v.plan.melody}

    def _solve(self, section: tuple | None = None, label: str = "") -> None:
        """Arrange with the engine (milliseconds) and put it in the song, dropping in bar by bar."""
        if self.song is None:
            return
        plans = self._plans(self.spec)
        try:
            res = EN.arrange(self.song, self.spec, self.knobs, self.version, plans, self._locked())
        except A.ArrangeError as exc:
            self._warn(str(exc))
            return
        if section is not None and self.engine_result is not None:   # only this section changes
            _n, a, b = section
            old = {v.plan.name: v for v in self.engine_result.arrangement.voices}
            for v in res.arrangement.voices:
                if v.plan.melody or v.plan.name not in old:
                    continue
                keep = [x for x in old[v.plan.name].notes if not (a - 1e-6 <= x[0] < b - 1e-6)]
                new = [x for x in v.notes if a - 1e-6 <= x[0] < b - 1e-6]
                v.notes = sorted(keep + new)
            A.check(self.song, res.arrangement)
        self._arranged_spec = self._arrange_key()
        self.engine_result = res
        self.claude_result = None
        self._use(res, label or "the engine's version", drop=True)

    def _use(self, res: "EN.Result | None", label: str, drop: bool = True) -> None:
        if res is None:
            return
        # A drop-in still running holds the previous version's notes and would put them back over
        # this one (outside undo): finish it before anything is written.
        self._finish_drop()
        studio = self.studio
        self.arr = res.arrangement
        self._current = res
        project = studio.project
        matches = A.existing_matches(project, self.arr, set(self.made) | {self.melody_track_id})
        self.replace_box.setVisible(bool(matches))
        if matches:
            names = ", ".join(project.track_by_id(t).name for t in matches.values())
            self.replace_box.blockSignals(True)
            self.replace_box.setText(f"Write into my existing tracks ({names}) instead of adding new ones")
            self.replace_box.blockSignals(False)
        wanted = matches if (matches and self.replace_box.isChecked()) else {}
        with studio.session.group("arrange: harmony tracks", reason="tracks"):
            for t in self.made:
                if project.track_by_id(t) is not None:
                    studio.delete_track(t)
            # tracks written into before but not now: their own notes go back
            for tid in [t for t in self._original_notes if t not in wanted.values()]:
                track = project.track_by_id(tid)
                if track is not None and track.part_id:
                    studio.session.begin("arrange: harmony tracks")
                    project.score.part_by_id(track.part_id).notes = self._original_notes.pop(tid)
                    studio.session.commit("score")
                else:
                    self._original_notes.pop(tid, None)
            for tid in wanted.values():
                track = project.track_by_id(tid)
                if tid not in self._original_notes and track is not None and track.part_id:
                    self._original_notes[tid] = [copy.deepcopy(n) for n in
                                                 project.score.part_by_id(track.part_id).notes]
            self._apply_feel(res)
            self.made = A.apply_arrangement(studio, self.arr, self.song, wanted,
                                            melody_label=self._feel_label(res))
            self.replaced = dict(wanted)
        self._show_arrangement()
        if drop:
            self._drop_in()
        self._status_role("")
        self.status.setText(f"Arranged in {res.ms.get('total', 0):.0f} ms ({label}). Play it (Space), solo a track, "
                            "or ask for a change. Next keeps it.")

    @staticmethod
    def _feel_label(res) -> str:
        """The feel's name when it rewrote the song (its melody goes on a track of its own), else ""."""
        from ..compose.theory import feel as FE

        key = getattr(res, "feel", "")
        return FE.FEELS[key].label if key and key != "straight" else ""

    def heard_song(self):
        """The song as the arrangement has it: rewritten into the feel, or the song itself."""
        res = getattr(self, "_current", None)
        return getattr(res, "song", None) or self.song

    def _apply_feel(self, res) -> None:
        """The song's meter and tempo to the feel's (or back to its own), and the sung melody muted while a
        rewritten lead stands in for it (or unmuted again). Inside the caller's undo step."""
        studio, project = self.studio, self.studio.project
        if self._song_tm is None:
            self._song_tm = copy.deepcopy(project.score.tempo_map)
        if self.song is not None and self.song.tempo_map is project.score.tempo_map:
            # the wizard keeps arranging from the song as it was: changing the song's meter must not move it
            import dataclasses

            self.song = dataclasses.replace(self.song, tempo_map=copy.deepcopy(self._song_tm))
        restyled = bool(self._feel_label(res))
        tm = res.song.tempo_map if restyled and getattr(res, "song", None) is not None else self._song_tm
        studio.set_song_settings(
            bar_origin=tm.bar_origin_beat,
            tempos=[(max(0, tm.beat_to_bar(e.beat + 1e-6)[0]), e.bpm) for e in tm.events],
            signatures=[(s.bar, s.numerator, s.denominator) for s in tm.signatures])
        track = project.track_by_id(self.melody_track_id)
        if track is None:
            return
        if restyled and not track.mute:
            self._melody_mute = False
            studio.session.begin("arrange: melody muted")
            track.mute = True
            studio.session.commit("tracks")
        elif not restyled and self._melody_mute is not None:
            studio.session.begin("arrange: melody back")
            track.mute = self._melody_mute
            studio.session.commit("tracks")
            self._melody_mute = None

    def _replace_toggled(self, _on: bool) -> None:
        self._finish_drop()
        res = getattr(self, "_current", None)
        if res is not None:
            self._use(res, "written into your tracks" if _on else "on new tracks", drop=False)

    def _arranged_track_ids(self) -> list[str]:
        """Every track holding an arranged voice: the new ones and the existing ones written into."""
        return list(self.made) + [t for t in self.replaced.values() if t not in self.made]

    # -- notes dropping in --------------------------------------------------------
    def _drop_in(self) -> None:
        """Show the new tracks filling in bar by bar. The song already holds the whole arrangement (one undo
        step); the later bars are taken out without an undo step and put back one bar every 50 ms, ending exactly
        as saved. Playback can start at any time."""
        from PySide6.QtCore import QTimer

        self._finish_drop()
        project = self.studio.project
        parts = []
        for tid in self._arranged_track_ids():
            t = project.track_by_id(tid)
            p = project.score.part_by_id(t.part_id) if t is not None and t.part_id else None
            if p is not None and p.notes:
                parts.append((p, list(p.notes)))
        if not parts or self.song is None:
            return
        song = self.heard_song()
        tm = song.tempo_map
        bars = []
        b = tm.beat_to_bar(song.start)[0]
        while tm.bar_to_beat(b) < song.end - 1e-6:
            bars.append(tm.bar_to_beat(b + 1))
            b += 1
        for p, _full in parts:
            p.notes = []
        self._drop = {"parts": parts, "bars": bars, "i": 0}
        timer = QTimer(self)
        timer.setInterval(50)
        timer.timeout.connect(self._drop_step)
        self._drop_timer = timer
        timer.start()
        self._drop_step()

    def _drop_step(self) -> None:
        d = getattr(self, "_drop", None)
        if not d:
            return
        i = d["i"]
        edge = d["bars"][i] if i < len(d["bars"]) else 1e9
        for p, full in d["parts"]:
            p.notes = [n for n in full if n.start_beat < edge - 1e-6]
        d["i"] += 1
        self.studio.emit("score")
        if getattr(self, "arr_editor", None) is not None:
            self.arr_editor.canvas.update()
        if i >= len(d["bars"]):
            self._finish_drop()

    def _finish_drop(self) -> None:
        d = getattr(self, "_drop", None)
        if self._drop_timer is not None:
            self._drop_timer.stop()
            self._drop_timer = None
        if d:
            for p, full in d["parts"]:
                p.notes = full
            self._drop = None
            self.studio.emit("score")
            self.studio.request_render("arrangement")
            if getattr(self, "arr_editor", None) is not None:
                self.arr_editor.refresh()

    # -- showing it ------------------------------------------------------------------
    def _show_arrangement(self) -> None:
        have = self.arr is not None
        for b in (self.again, self.redo_section, self.section_pick, self.ask):
            b.setEnabled(have)
        self.use_claude.setVisible(self.claude_result is not None and getattr(self, "_current", None)
                                   is not self.claude_result)
        self.use_engine.setVisible(self.claude_result is not None and getattr(self, "_current", None)
                                   is self.claude_result)
        self.next.setEnabled(have and not self._running)
        self.arr_editor.refresh()
        if not have:
            self.voice_table.setRowCount(0)
            self.check_report.setPlainText("")
            return
        res = getattr(self, "_current", None) or self.engine_result
        tm = self.heard_song().tempo_map
        by_bar: dict[int, list[str]] = {}
        flats = KEYS[res.tonic] in ("F", "Bb", "Eb", "Ab")
        for a, _b, name in res.chord_names(flats):
            by_bar.setdefault(tm.beat_to_bar(a)[0] + 1, []).append(name)
        self.chords_label.setText("  ".join(f"<b>{bar}</b> {' '.join(ns)}" for bar, ns in sorted(by_bar.items())))
        summary = A.texture_summary(self.arr, self.heard_song()).splitlines()
        self.voice_table.setRowCount(len(self.arr.voices))
        project = self.studio.project
        track_for = dict(self.replaced)
        new_tracks = [project.track_by_id(t) for t in self.made]
        restyled = bool(self._feel_label(res))
        new_voices = [v for v in self.arr.voices if (restyled or not v.plan.melody)
                      and v.plan.name not in self.replaced]
        for v, t in zip(new_voices, new_tracks):
            if t is not None:
                track_for[v.plan.name] = t.id
        if not restyled:
            track_for[self.arr.voices[[v.plan.melody for v in self.arr.voices].index(True)].plan.name] = \
                self.melody_track_id
        for r, v in enumerate(self.arr.voices):
            keep = QCheckBox()
            keep.setChecked(v.locked)
            keep.setEnabled(not v.plan.melody)
            keep.setToolTip("Your melody is always kept." if v.plan.melody else
                            "Keep this track as it is when the others change.")
            keep.toggled.connect(lambda on, v=v: setattr(v, "locked", on))
            self.voice_table.setCellWidget(r, 0, keep)
            tid = track_for.get(v.plan.name, "")
            for col, (tip, fn) in enumerate((("Hear only this track (with any other soloed one).",
                                              self.playback.set_solo),
                                             ("Silence this track while you listen.", self.playback.set_mute)), 1):
                box = QCheckBox()
                box.setToolTip(tip)
                box.setEnabled(bool(tid))
                box.toggled.connect(lambda on, tid=tid, fn=fn: fn(tid, on))
                self.voice_table.setCellWidget(r, col, box)
            item = QTableWidgetItem(v.plan.name)
            item.setData(Qt.ItemDataRole.UserRole, tid)
            t = project.track_by_id(tid)
            item.setForeground(QColor(t.color if t is not None else theme.TEXT))
            self.voice_table.setItem(r, 3, item)
            self.voice_table.setItem(r, 4, QTableWidgetItem(summary[r].split(":", 1)[1].strip()))
        self.voice_table.resizeColumnsToContents()
        self.voice_table.horizontalHeader().setStretchLastSection(True)
        self.check_report.setPlainText(self._report_text(res))
        self.check_report.setToolTip("How the arrangement measures up, in words. The engine's numbers:\n"
                                     + (getattr(self, "_report_numbers", "") or "(none for fewer than three parts)"))

    def _report_text(self, res) -> str:
        arr = res.arrangement
        parts = [(v.plan.name, [(n[0], n[1], n[2]) for n in v.notes]) for v in arr.voices if v.notes]
        mel = next(v.plan.name for v in arr.voices if v.plan.melody)
        bass = next((v.plan.name for v in arr.voices if v.plan.bass), None)
        lines = [arr.why]
        if self.claude_why and res is self.claude_result:
            lines.append(f"Claude: {self.claude_why}")
        self._report_numbers = ""
        if len(parts) >= 3:
            bpb = int(round(self.heard_song().tempo_map.beats_per_bar(0)))
            m = EV.analyse(parts, mel, bpb)
            band = EV.check_band(m, self.spec.style, mel, bass, bpb)
            # Plain words on the page; the engine's numbers are for the curious, in the tooltip.
            lines.append(f"{m['chord_tone_share']:.0%} of the harmony notes fit the chords.")
            lines.append("It sounds like the style: nothing stands out." if not band else
                         "Compared with the style: " + " ".join(plain_band(b) for b in band))
            self._report_numbers = (f"Chords per bar {m['chord_changes_per_bar']}, parallel 5ths/8ves per bar "
                                    f"{m['parallels_per_bar']}, chord tones {m['chord_tone_share']:.0%}."
                                    + ("\nOutside the style's bands: " + "; ".join(band) if band else
                                       "\nInside the style's measured bands."))
        if arr.problems:
            lines += ["Worth a look:"] + [f"  - {p}" for p in arr.problems]
        if self.knobs.log:
            lines.append("Changes asked for: " + "; ".join(self.knobs.log[-4:]))
        return "\n".join(x for x in lines if x)

    def _voice_clicked(self, row: int, col: int) -> None:
        item = self.voice_table.item(row, 3)
        if item is not None and item.data(Qt.ItemDataRole.UserRole):
            self.arr_editor.show_track(item.data(Qt.ItemDataRole.UserRole))

    # -- changes ---------------------------------------------------------------------
    def _another(self) -> None:
        self.version += 1
        self._solve(label=f"version {self.version + 1}")

    def _redo_section(self) -> None:
        data = self.section_pick.currentData()
        if not data or self.engine_result is None:
            return
        name, a, b = data
        if name not in self.engine_result.alternatives:       # bar groups: rotate the whole song's choice there
            self.version += 1
            self._solve(section=(name, a, b), label=f"{name} written again")
            return
        self.knobs.progression[name] = self.engine_result.chosen.get(name, 0) + 1
        self._solve(section=(name, a, b), label=f"{name} written again")

    def _command(self) -> None:
        text = self.command.text().strip()
        if not text or self.arr is None:
            return
        voices = [v.plan.name for v in self.arr.voices if not v.plan.melody]
        sections = [n for n, _a, _b in self._sections()]
        got = CMD.apply(text, self.knobs, voices, sections, self.engine_result.chosen if self.engine_result else {})
        if got is None:
            self._warn("I didn't understand that. Try naming a track (\"the bass\", \"altos\", \"everyone\"), a "
                       "section (\"in the chorus\") and a change (simpler, busier, higher, lower, more energy, "
                       "different chords).")
            return
        self.knobs, understood = got
        self.command.clear()
        self._solve(label=f"understood: {understood}")

    # -- Claude, the director (never in the way) ---------------------------------------
    def _ask_claude(self) -> None:
        if self.engine_result is None or self.song is None:
            return
        voices = [v.plan.name for v in self.arr.voices]
        song, spec, base, prefs = self.song, self.spec, self.engine_result, self.studio.prefs
        knobs = self.knobs.copy()
        cancel = self._dir_cancel
        cancel.clear()
        signals = self._signals

        def go():
            try:
                k, why = DIR.direct(song, spec, base, prefs, voices, cancel=cancel, base=knobs)
                signals.directed.emit((k, why))
            except Exception as exc:  # noqa: BLE001 - shown to the user, the engine's version stays
                signals.directed.emit(str(exc) or exc.__class__.__name__)

        self.ask.setEnabled(False)
        self.ask.setText("Claude is thinking...")
        self.status.setText("Claude is reading the engine's options in the background. Keep listening or editing; "
                            "its take will be offered here when it arrives.")
        threading.Thread(target=go, daemon=True).start()

    def _directed(self, value) -> None:
        self.ask.setEnabled(True)
        self.ask.setText("Ask Claude for a take")
        if isinstance(value, str):
            self._warn(f"Claude's take did not arrive ({value}). The engine's version stays.")
            return
        knobs, why = value
        try:
            res = EN.arrange(self.song, self.spec, knobs, self.version, self._plans(self.spec), self._locked())
        except A.ArrangeError as exc:
            self._warn(str(exc))
            return
        self.claude_result, self.claude_why = res, why
        self.claude_knobs = knobs
        self._show_arrangement()
        self._status_role("")
        self.status.setText(f"Claude's take is ready: {(why or 'its choice of chords and energy').rstrip('.')}. Press "
                            "\"Use Claude's take\" to hear it in the song.")

    def _play_voices(self, melody_only: bool = False) -> None:
        """Kept for old callers: play the song from the melody's start."""
        if self.song is not None:
            self.playback.play(self.song.start)

    def _leave_arrange(self) -> None:
        self._finish_drop()
        if self.arr is None:
            return
        self.playback.stop()
        self._go(4)

    # ------------------------------------------------------------------ 5. voice
    def _page_voice(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        self.voice_group = QButtonGroup(w)
        self.use_new = QRadioButton("Make a new voice from my melody")
        self.use_new.setToolTip("A quick copy of your voice from the melody take (about a minute).")
        self.new_name = QLineEdit()
        self.new_name.setToolTip("The new voice's name (it can be used in every song).")
        self.use_saved = QRadioButton("Use a voice I already have")
        self.use_saved.setToolTip("A voice made before (AI > Make or Train an AI voice).")
        self.saved = QComboBox()
        self.saved.setToolTip("Your saved voices; a trained one sounds most like you.")
        for b in (self.use_new, self.use_saved):
            self.voice_group.addButton(b)
            b.toggled.connect(lambda *_: self._voice_report())
        self.saved.currentIndexChanged.connect(lambda *_: self._voice_report())
        grid = QGridLayout()
        grid.addWidget(self.use_new, 0, 0)
        grid.addWidget(self.new_name, 0, 1)
        grid.addWidget(self.use_saved, 1, 0)
        grid.addWidget(self.saved, 1, 1)
        grid.setColumnMinimumWidth(0, 260)
        grid.setColumnStretch(1, 1)
        lay.addLayout(grid)
        self.quality_label = QLabel()
        self.quality_label.setWordWrap(True)
        lay.addWidget(self.quality_label)
        self.fit_table = QTableWidget(0, 3)
        self.fit_table.setHorizontalHeaderLabels(["Track", "Notes", "What to expect"])
        self.fit_table.verticalHeader().setVisible(False)
        self.fit_table.horizontalHeader().setStretchLastSection(True)
        self.fit_table.setToolTip("How each new track sits against the range the voice was made from.")
        self.fit_table.setWordWrap(True)
        lay.addWidget(self.fit_table, 1)
        ex = QFrame()
        ex.setProperty("role", "card")
        exl = QVBoxLayout(ex)
        self.exercise_label = QLabel()
        self.exercise_label.setWordWrap(True)
        exl.addWidget(self.exercise_label)
        exb = QHBoxLayout()
        self.ex_play = QPushButton("Play the exercise")
        self.ex_play.setToolTip("Hear the notes to sing, slowly, one after another.")
        self.ex_play.clicked.connect(self._play_exercise)
        self.ex_add = QPushButton("Add my recording of it...")
        self.ex_add.setToolTip("A recording of you singing the exercise: it is added to what the voice is made "
                               "from. Record it on any track in the song (then export it) or with your phone.")
        self.ex_add.clicked.connect(self._add_exercise)
        exb.addWidget(self.ex_play)
        exb.addWidget(self.ex_add)
        exb.addStretch(1)
        exl.addLayout(exb)
        lay.addWidget(ex)
        self.make_voice = QPushButton("Make the voice")
        self.make_voice.setToolTip("Make the AI voice now (about a minute).")
        self.make_voice.clicked.connect(self._make_voice)
        lay.addWidget(self.make_voice, 0, Qt.AlignmentFlag.AlignLeft)
        self.exercise_file = ""
        return w

    def _enter_voice(self) -> None:
        problem = AV.voice_problem()
        self.saved.clear()
        for v in AV.list_voices():
            trained = (AV.VOICES / v["name"] / "rvc" / "model.pth").exists()
            self.saved.addItem(f"{v['name']}  ({v.get('range') or '?'}{', trained' if trained else ''})", v["name"])
        if not self.new_name.text():
            self.new_name.setText(f"{self.studio.project.name} melody voice"[:40])
        if self.voice_name and self.saved.findData(self.voice_name) >= 0:
            self.saved.setCurrentIndex(self.saved.findData(self.voice_name))
            self.use_saved.setChecked(True)
        elif not self.voice_group.checkedButton():
            self.use_new.setChecked(True)
        self.use_saved.setEnabled(self.saved.count() > 0)
        self._voice_report()
        if problem:
            self._warn(problem)
            self.make_voice.setEnabled(False)
            self.next.setEnabled(False)

    def _voice_range(self) -> tuple[int | None, int | None, float | None, bool, float]:
        """(lowest, highest, median, trained, seconds) of the voice chosen -- for a new voice, the melody."""
        if self.use_saved.isChecked() and self.saved.currentData():
            name = self.saved.currentData()
            info = AV.voice_info(name)
            parts = [pitch_from_name(x.strip()) for x in str(info.get("range", "")).split("-")]
            lo, hi = (parts + [None, None])[:2] if len(parts) >= 2 else (None, None)
            trained = (AV.VOICES / name / "rvc" / "model.pth").exists()
            return lo, hi, info.get("median_pitch"), trained, float(info.get("seconds") or 0)
        ps = [n.pitch for n in self.melody] or [60]
        import statistics

        return min(ps), max(ps), float(statistics.median(ps)), False, float((self.transcript or {}).get("sung_seconds", 0))

    def _voice_report(self) -> None:
        if not hasattr(self, "fit_table"):
            return
        lo, hi, median, trained, secs = self._voice_range()
        new = self.use_new.isChecked()
        self.make_voice.setVisible(new)
        self.next.setEnabled(not new or bool(self.voice_name and self.saved.findData(self.voice_name) >= 0
                                              and self.voice_name == self.new_name.text().strip()))
        level, text = A.voice_quality(secs if new else max(secs, 10), trained)
        self.quality_label.setText(f"<b>Expected quality: {level}.</b>")
        self.quality_label.setToolTip(text)
        project = self.studio.project
        tracks = [project.track_by_id(t) for t in self._arranged_track_ids()]
        tracks = [t for t in tracks if t is not None and t.part_id]
        self.fit_table.setRowCount(len(tracks))
        for r, t in enumerate(tracks):
            ps = [n.pitch for n in project.score.part_by_id(t.part_id).notes]
            _k, how = A.track_fit(ps, lo, hi, median)
            self.fit_table.setItem(r, 0, QTableWidgetItem(t.name))
            self.fit_table.setItem(r, 1, QTableWidgetItem(
                f"{name_of(min(ps), False)}-{name_of(max(ps), False)}" if ps else "-"))
            self.fit_table.setItem(r, 2, QTableWidgetItem(how))
        self.fit_table.resizeColumnToContents(0)
        self.fit_table.resizeColumnToContents(1)
        self.fit_table.horizontalHeader().setStretchLastSection(True)
        self.fit_table.resizeRowsToContents()
        ex = A.exercise_notes(self.arr, lo, hi) if (self.arr and lo is not None) else []
        self._exercise = ex
        if ex:
            self.exercise_label.setText(
                f"<b>Sing this range</b> to improve the voice (optional, about 20 s): on \"ah\", one note a "
                f"second, from {name_of(ex[0], False)} up to {name_of(ex[-1], False)} and back down "
                f"({', '.join(name_of(p, False) for p in ex)}). The new tracks need notes outside the range you "
                f"sang; a recording of them makes those tracks sound more like you.")
        else:
            self.exercise_label.setText("Within the voice's range: no exercise needed.")
        self.ex_play.setEnabled(bool(ex))
        self.ex_add.setEnabled(bool(ex) and new)

    def _play_exercise(self) -> None:
        ex = getattr(self, "_exercise", [])
        if not ex:
            return
        seq = ex + ex[-2::-1]
        arr = A.Arrangement(self.spec, [A.Voice(A.VoicePlan("x", PartRole.OTHER, 0, 127),
                                                [(2.0 * i, 2.0 * i + 1.8, p, 90, "") for i, p in enumerate(seq)])])
        from ..core.timebase import TempoMap

        sr = self.studio.project.settings.sample_rate
        audio = A.preview_audio(arr, TempoMap(), sr=sr)
        if not self.playback.play_audio("range exercise", audio, sr):
            self._warn("Audio is not running, so nothing can be heard (Audio > Audio settings).")

    def _add_exercise(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Your range exercise", "", AUDIO_FILTER)
        if path:
            self.exercise_file = path
            self.status.setText(f"Added {Path(path).name}: it goes into the voice with your melody.")

    def _make_voice(self) -> None:
        name = self.new_name.text().strip()
        if not name:
            self._warn("Give the voice a name.")
            return
        src = Path(self.melody_wav)
        if self.exercise_file:
            try:
                src = self._join_audio([src, Path(self.exercise_file)])
            except Exception as exc:  # noqa: BLE001 - told to the user
                self._warn(unreadable_audio(self.exercise_file)
                           or f"Could not use the range exercise ({exc}). Try a WAV copy of it.")
                return

        def job(prog, cancel):
            return AV.build_voice(src, name, "", on_progress=prog, cancel=cancel)

        def then(info):
            self.voice_name = (info or {}).get("name", name)
            self.new_name.setText(self.voice_name)
            self._enter_voice()
            idx = self.saved.findData(self.voice_name)
            if idx >= 0:
                self.saved.setCurrentIndex(idx)
                self.use_saved.setChecked(True)
            self.status.setText(f"Your voice \"{self.voice_name}\" is ready ({(info or {}).get('seconds', '?')} s "
                                f"used, range {(info or {}).get('range', '?')}). Press Next to sing the tracks.")
            self.next.setEnabled(True)

        self._launch(job, then, "Making your AI voice (about a minute)...")

    def _join_audio(self, files: list[Path]) -> Path:
        """The melody, then the exercise (the exercise first: it covers the range the singer needs)."""
        import numpy as np
        import soundfile as sf

        parts = []
        sr = 44100
        for f in reversed(files):
            y, s = sf.read(str(f), dtype="float32", always_2d=True)
            y = y.mean(axis=1)
            if s != sr:
                import librosa  # noqa: F401 - only when needed

                y = librosa.resample(y, orig_sr=s, target_sr=sr)
            parts += [y, np.zeros(int(0.3 * sr), np.float32)]
        out = self._work_dir("voice") / "melody-and-exercise.wav"
        sf.write(str(out), np.concatenate(parts), sr)
        return out

    def _leave_voice(self) -> None:
        if self.use_saved.isChecked() and self.saved.currentData():
            self.voice_name = self.saved.currentData()
        if not self.voice_name:
            self._warn("Make the voice first (or choose a saved one).")
            return
        self._go(5)

    # ------------------------------------------------------------------ 6. sing
    def _page_sing(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        self.sing_table = QTableWidget(0, 4)
        self.sing_table.setHorizontalHeaderLabels(["Sing", "Track", "Octave", "Done"])
        self.sing_table.verticalHeader().setVisible(False)
        self.sing_table.horizontalHeader().setStretchLastSection(True)
        self.sing_table.setToolTip("The new tracks to sing. Octave: sung this far from the page, nearer your "
                                   "voice, then moved back to the written pitch.")
        lay.addWidget(self.sing_table, 1)
        row = QHBoxLayout()
        self.sing_quality = QComboBox()
        for label in AV.QUALITY:
            self.sing_quality.addItem(label)
        self.sing_quality.setCurrentIndex(1)
        self.sing_quality.setToolTip("Draft is quickest; Best about 3× slower and a little cleaner.")
        self.sing_button = QPushButton("Sing the tracks")
        self.sing_button.setToolTip("Sing each ticked track in your AI voice; each lands on its track as a take.")
        self.sing_button.clicked.connect(self._sing)
        row.addWidget(QLabel("Quality"))
        row.addWidget(self.sing_quality)
        row.addWidget(self.sing_button)
        row.addStretch(1)
        lay.addLayout(row)
        return w

    def _enter_sing(self) -> None:
        project = self.studio.project
        info = AV.voice_info(self.voice_name)
        median = info.get("median_pitch")
        tracks = [project.track_by_id(t) for t in self._arranged_track_ids()]
        tracks = [t for t in tracks if t is not None and t.part_id]
        self.sing_table.setRowCount(len(tracks))
        self._sing_rows = []
        for r, t in enumerate(tracks):
            ps = [n.pitch for n in project.score.part_by_id(t.part_id).notes]
            tick = QCheckBox()
            tick.setChecked(True)
            tick.setToolTip("Sing this track.")
            octave = QSpinBox()
            octave.setRange(-2, 2)
            octave.setValue(AV.fit_octave(ps, median))
            octave.setToolTip("Octaves away from the page to sing it (0 = as written). Set from your voice's "
                              "range; the result is moved back to the written pitch.")
            self.sing_table.setCellWidget(r, 0, tick)
            self.sing_table.setItem(r, 1, QTableWidgetItem(t.name))
            self.sing_table.setCellWidget(r, 2, octave)
            self.sing_table.setItem(r, 3, QTableWidgetItem(""))
            self._sing_rows.append((t.id, tick, octave, r))
        self.sing_table.resizeColumnsToContents()
        self.sing_table.horizontalHeader().setStretchLastSection(True)
        if self.studio.session.folder is None:
            self._warn("Save the song first (File > Save): the sung takes are stored in its folder.")
            self.sing_button.setEnabled(False)

    def _sing(self) -> None:
        ids = [t for t, tick, _o, _r in self._sing_rows if tick.isChecked()]
        octaves = {t: o.value() for t, _tick, o, _r in self._sing_rows}
        steps = AV.QUALITY[self.sing_quality.currentText()]
        studio, voice = self.studio, self.voice_name
        self._sung: list = []

        def done_one(track_id, run):                               # (the worker thread: no widgets here)
            self._sung.append(run)
            self._signals.sung.emit(track_id)

        def job(prog, cancel):
            return A.sing_tracks(studio, voice, ids, steps, prog, cancel, done_one, octaves)

        def then(runs):
            runs = runs if runs is not None else list(self._sung)
            self.placed = A.apply_sung(self.studio, runs)
            self.sing_button.setEnabled(True)
            if self.placed:
                self._status_role("")
                self.status.setText(f"Sung in \"{voice}\": {', '.join(self.placed)}. Each is a take named "
                                    f"\"AI voice\" on its track; press Finish, then play the song.")

        self.sing_button.setEnabled(False)
        self._launch(job, then, "Singing the tracks in your voice...")

    def _mark_sung(self, track_id: str) -> None:
        for t, _tick, _o, r in getattr(self, "_sing_rows", []):
            if t == track_id:
                self.sing_table.setItem(r, 3, QTableWidgetItem("sung"))

    def _leave_sing(self) -> None:
        self.accept()
