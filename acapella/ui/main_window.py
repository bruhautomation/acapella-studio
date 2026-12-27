"""The main window: transport on top, arrangement in the middle, work below."""
from __future__ import annotations

import os
import sys
from pathlib import Path

from PySide6.QtCore import QEvent, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QApplication,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ..audio.engine import EngineError, TransportState
from ..core.prefs import songs_dir
from ..core.session import PROJECT_SUFFIX, Session, song_name_for
from ..core.studio import Studio
from . import theme
from .arrangement import ArrangementView
from .beatbox_editor import BeatBoxEditor
from .step_sequencer import StepSequencer
from .dialogs import (
    AudioSettingsDialog,
    ExportDialog,
    MidiImportDialog,
    SongSettingsDialog,
    SongStartDialog,
)
from .fx_rack import FxRack
from .inspector import ClipInspector
from .mixer import MixerView
from .notes import NoteEditor
from .pitch_editor import PitchEditor
from .takes import TakesPanel
from .transport import TransportBar
from .workflow import SectionList

RECENT_LIMIT = 8

#: Widgets that are being typed into. A plain keystroke belongs to whatever is
#: being typed, not to a transport command: Return in the count-in box stopped
#: the transport instead of committing the number, and a space typed nothing,
#: because Stop and Play / pause are application-wide shortcuts.
TYPING_WIDGETS = (QLineEdit, QAbstractSpinBox, QTextEdit, QPlainTextEdit)

#: A keystroke held with one of these is a command, not typing.
COMMAND_MODIFIERS = (
    Qt.KeyboardModifier.ControlModifier
    | Qt.KeyboardModifier.AltModifier
    | Qt.KeyboardModifier.MetaModifier
)

#: Commands whose menu or name changed: a key the user set under the old name moves to the new one.
RENAMED_COMMANDS = {
    # (old names spelt in pieces so a find-and-replace of menu paths never rewrites them)
    "AI Voice" + " > Sing parts in my AI voice...": "AI > Sing tracks in an AI voice...",
    "AI Voice" + " > Make my AI voice...": "AI > Make an AI voice...",
    "AI Voice" + " > Train my AI voice...": "AI > Train an AI voice...",
    "AI Voice" + " > Manage voices...": "AI > Manage AI voices...",
    "Claude" + " > Check the notes against the sheet music...": "AI > Check notes against the sheet music...",
    "Claude" + " > Open the log of features Claude added": "AI > Log of features Claude added",
    "Claude" + " > Talk to Claude": "AI > Talk to Claude",
    "Claude" + " > Claude settings...": "AI > Claude settings...",
    "Help" + " > Tutorial": "Help > Quick tour",
}

#: A plain explanation for every menu command, keyed by its menu text. It is
#: shown as the item's tooltip and in the status bar while the item is hovered.
ACTION_TIPS = {
    # View: track heights
    "Taller tracks": "Make every track taller: bigger waveforms and notes (also Ctrl+Alt+wheel over the tracks)",
    "Shorter tracks": "Make every track shorter, to see more of them at once (also Ctrl+Alt+wheel)",
    "Collapse all tracks": "Every track down to one line: its name and Mute / Solo / Record",
    "Expand all tracks": "Every track back to its usual height",
    # Help
    "Reset &hints": "Show the first-use hints again, each the next time you reach its feature",
    "&Keyboard shortcuts": "Every command and its key, in one list -- and where to change them "
                           "(or switch to FL Studio or Ableton Live keys)",
    "Keyboard &map": "A picture of your keyboard with what every key does, and the keys that play notes in blue",
    "&Find a command...": "Type a few letters of anything you want to do, then press Enter (Ctrl+K)",
    "&Glossary": "What the words mean -- take, comp, punch in, bus, LUFS and the rest -- in plain English, "
                 "with a search box",
    "Report a &bug...": "Describe what went wrong and copy or save a bug report with Acapella Studio's logs "
                        "(nothing is sent anywhere)",
    "Open &logs folder": "Open the folder where Acapella Studio keeps its logs, crash details and engine dumps",
    # File
    "&New song": "Start a new, empty song",
    "&Open...": "Open a song you saved before",
    "&Save": "Save the song",
    "Save &as...": "Save the song under a new name or in a new place",
    "&Import MIDI score...": "Bring in a MIDI file of the arrangement; each voice "
                             "becomes a track with its written notes",
    "Sing tracks in an AI voice...": "Hear the written parts sung in your own voice: each track you choose "
                                    "is sung with its lyrics and added to its track as a take",
    "Command palette...": "Search every command by name and run it, or type a question for Claude (Ctrl+K)",
    "Undo history": "A list of every change you can go back to; click one to return to it",
    "Set up AI features...": "Download and set up everything the AI features need: AI voices, importing from a "
                             "recording, Arrange my melody and speaking to the assistant",
    "Talk to Claude": "Open the Claude panel: ask for anything in the song, typed or spoken, and Claude does it "
                      "(each change can be undone)",
    "Check notes against the sheet music...": "Claude reads the PDF and every track as read, lists what "
                                                  "differs, and fixes the pitches and lyrics you tick",
    "Claude settings...": "Turn the Claude assistant on, add your Anthropic API key, choose the model",
    "Log of features Claude added": "The record of every feature Claude added to the app, with its "
                                             "code, for the developer",
    "Train an AI voice...": "Record a guided session (about 8 minutes of singing across your range) and train "
                            "a model of your voice on your graphics card, for an AI voice that sounds much "
                            "more like you.",
    "Co-writer": "Ideas for the selected bars -- harmony, what comes next, a variation, an answer, a bass "
                 "line, a groove -- as ghost notes to hear in the song before you keep one",
    "Co-writer on a whole section": "The Co-writer on the selected section or loop (Ctrl+Shift+H): ideas "
                                    "written across your tracks, drawn in the song",
    "Harmonize selection": "Three harmonies for the selected notes, as ghost notes in the co-writer: hear "
                           "them, pick one, choose where it goes",
    "Arrange my melody...": "Sing a melody (any words), pick an a cappella style, and Acapella Studio writes the other "
                            "parts at once, on this computer; then they are sung in an AI copy of your voice",
    "Make an AI voice...": "Make a copy of your singing voice from 10-20 seconds of you singing "
                           "(a take in this song, or any recording)",
    "Switch editor / mixer": "Switch the bottom zone between the Editor and the Mixer (Tab)",
    "Manage AI voices...": "See every AI voice -- where it came from, its range, size and the songs that use it -- "
                        "and rename, edit, re-make, copy, export, remove or restore them.",
    "New song from sheet &music...": "One step from a PDF or MusicXML score to a new song: every track on "
                                     "its own track with its notes and lyrics, saved, and (if you have an "
                                     "AI voice) sung in your voice",
    "Song &library...": "Open a very simple song in four-part harmony (Soprano, Alto, Tenor, Bass): Happy "
                        "Birthday, Jingle Bells, Silent Night and more, each voice on its own track with its words",
    "Import &sheet music (PDF or MusicXML)...": "Turn sheet music into parts: a PDF of printed music is "
                                                "read note by note, a MusicXML file (MuseScore, Finale, "
                                                "Sibelius, Dorico) converts exactly",
    "Import from a &recording...": "Turn an a cappella song (MP3, WAV...) into a new song: "
                                   "the singers are separated and each one's notes written "
                                   "into a track you can see, edit, solo and sing",
    "&Export...": "Make an audio file of the song, a section, or each track separately",
    "E&xit": "Close Acapella Studio",
    "What's &new": "What changed in this version of Acapella Studio (the changelog)",
    "Check for &updates...": "Look for a newer Acapella Studio on GitHub; it shows what is new and can install it",
    "Check for updates automatically": "Look for a newer version once a day, download it, and install it when you "
                                       "close Acapella Studio "
                                       "(only asks GitHub which version is the latest)",
    "&About Acapella Studio": "The version, the licence (free and open source, GNU GPL v3) and what the app is built on",
    # Edit
    "&Undo": "Take back the last change",
    "&Redo": "Put back the change you just undid",
    "Split clips at the playhead": "Cut the selected clips in two where the playhead is",
    "Copy clips": "Copy the selected clips, to paste with Ctrl+V",
    "Cut clips": "Take the selected clips out of the song, to paste with Ctrl+V",
    "Paste clips at the playhead": "Put the copied or cut clips at the playhead, on the selected track "
                                   "(clips copied from several tracks go back to their own tracks)",
    "Duplicate clips": "Copy the selected clips and place the copies right after them",
    "Mute / unmute clips": "Silence the selected clips without deleting them, "
                           "or bring them back",
    "Delete clips": "Remove the selected clips from the song",
    "Select all clips": "Select every clip in the arrangement",
    # Song
    "Tempo, time signature and &key...": "Set how fast the song is, how beats are "
                                         "grouped into bars, and its key",
    "Where the song &starts (lead-in)...": "Tell the app about a pickup: singing that "
                                           "starts before the first strong beat",
    "&Bar 1 starts at the playhead": "Make bar 1 begin where the playhead is. The bar "
                                     "lines move; the music does not",
    # Transport
    "Play / pause": "Start or stop playback from the playhead",
    "Stop": "Stop and jump back to the start of the section",
    "Record": "Record the armed tracks from the playhead, after the count-in. "
              "Press again to stop",
    "Play section": "Play the selected section from its start",
    "Loop section": "Switch between playing the whole song and looping the selected "
                    "section",
    "Metronome": "Turn the click track on or off",
    "Previous section": "Select the section before this one and jump to it",
    "Next section": "Select the section after this one and jump to it",
    # Parts
    "&Add a track": "Add a track: a vocal track to sing into, an instrument track (synth or VST3, patterns, MIDI keyboard) or a beat track",
    "&Duplicate this track": "Make a copy of the selected part, with its notes",
    "Edit this track's &notes": "Open the selected track's written notes in the Notes tab",
    "Move track &up": "Move the selected part one row up",
    "Move track do&wn": "Move the selected part one row down",
    "Show or hide &takes for comping": "Show every take of the selected part in lanes "
                                       "underneath, to pick the best bits (comping)",
    "De&lete this track...": "Remove the selected part and its notes from the song "
                            "(asks first)",
    # Sections
    "&Add a section": "Add a new section after the selected one",
    "&Split at the playhead": "Cut the selected section in two where the playhead is",
    "&Merge with the next one": "Join the selected section with the one after it",
    "&Rename...": "Give the selected section a new name",
    "&Delete this section...": "Remove the selected section; its time is given to the "
                               "section beside it (asks first)",
    # Tune
    "Tune this section": "Turn on standard pitch and timing correction for every "
                         "clip in the selected section, aiming at the written notes",
    "Tune the whole song": "Turn on standard pitch and timing correction for every "
                           "clip in the song, aiming at the written notes",
    # View
    "Zoom in": "Show less of the song in more detail",
    "Zoom out": "Show more of the song at once",
    "Fit song": "Zoom so the whole song fits on screen",
    "Step sequencer": "Open the step sequencer (F6): rows of kit, pad and instrument sounds by steps",
    "Play from the mouse": "Play from the spot under the mouse pointer (the timeline or the notes)",
    "Write automation": "While the song plays, moving a MIDI-learned control (a fader, pan, or a "
                        "plug-in knob) records its moves onto that track's automation lane",
    "Loop the selection": "Loop what is selected: the notes, the clips, or else the current section "
                          "(whole bars); Loop mode then repeats exactly that",
    "Follow the playhead": "Scroll the timeline and the notes to keep the playhead in sight while playing",
    "Fit section": "Zoom so the selected section fills the screen",
    "Edit the notes of this track": "Open the selected track's written notes in the "
                                   "Notes tab",
    # Audio
    "Audio settings...": "Choose your audio interface, buffer size and latency, and "
                         "test your setup",
    "Re-render everything": "Rebuild all the processed audio from scratch, if something "
                            "sounds out of date",
    "De&tect sections automatically": "Find the song's verses, choruses and other sections "
                                      "from the music and mark them on the timeline",
    "Mixer": "Open the Mixer: each track's volume, pan, effects and routing",
    "Arrangement": "Put the keyboard focus on the arrangement (the tracks and their clips)",
    "Reset layout": "Put every panel and divider back where Acapella Studio first had them",
    "Fold or unfold the sidebar": "The left sidebar (Sections, Claude, Undo history) down to its icon strip, "
                                  "or open again",
    "Fold or unfold the editors": "The editors and the Mixer down to their tab bar, giving the song the room "
                                  "(Esc), or open again",
    "Clip settings": "Open the selected clip in the Pitch editor with its Tools: tuning, timing, gain and fades",
    "&Learn Acapella Studio (lessons)": "Hands-on lessons for someone new to recording: find your way around, record, "
                               "comp the best takes, tune, harmonize, mix and export, one step at a time",
    "Quick &tour": "Ten quick stops on the real window: play, record, comp, edit, harmonize, import, "
                   "effects, vocal tools, mixing and Ctrl+K",
    "Open &demo song": "Open Harmony Road, a short demo song that uses every feature (a fresh copy, "
                       "so change it freely)",
    "Quantize clips...": "Pull the timing of the selected clips (or the whole selected track) "
                         "onto the written notes or a grid, with a strength",
    "Reverse clips": "Play the selected clips backwards (do it again to undo it)",
    "Freeze / unfreeze this track": "Render the track to audio and switch off its instrument and "
                                    "effects to save CPU; again to make it live",
    "Bounce this track in place": "Render the track to a new audio track and mute the original",
    "Track groups...": "Make groups of tracks that share one fader, mute and solo",
    "Discard last take": "Throw away the take you just recorded and put back what was there",
    "Practice": "Practice on/off: sing along with your live pitch shown on the editor; "
                "Play/Stop run passes, each scored",
    "Stop practice": "Leave Practice mode (the editor is left as it was)",
    "Punch on / off": "Record only between the red markers on the ruler. Drag along the bar numbers "
                      "to choose where; otherwise they start on the selected clips, the loop or the section",
    "Punch-record the selection": "Record only the part you dragged out on the ruler (or the selected "
                                  "clips, or the loop), after the count-in",
}

#: Menu commands that only Advanced mode lists (the header's Simple | Advanced switch).
ADVANCED_COMMANDS = (
    "File > Save as template...",
    "Edit > Quantize clips...", "Edit > Reverse clips",
    "Song > Tempo, time signature and key...", "Song > Where the song starts (lead-in)...",
    "Song > Bar 1 starts at the playhead", "Song > Co-writer on a whole section",
    "Transport > Write automation",
    "Tracks > Freeze / unfreeze this track", "Tracks > Bounce this track in place", "Tracks > Track groups...",
    "View > Taller tracks", "View > Shorter tracks", "View > Collapse all tracks", "View > Expand all tracks",
    "Audio > Re-render everything",
)

#: What each tab at the bottom of the window is for.
#: Commands that open a tool that guesses (AI, listening, the co-writer): their tooltips say so, and the
#: window they open has a "How this works" badge (ui/ai_notes.py).
EXPERIMENTAL_COMMANDS = (
    "Sing tracks in an AI voice...", "Talk to Claude", "Check notes against the sheet music...",
    "Train an AI voice...", "Co-writer", "Co-writer on a whole section", "Harmonize selection",
    "Arrange my melody...", "Make an AI voice...", "Import from a &recording...",
)
for _command in EXPERIMENTAL_COMMANDS:
    if _command in ACTION_TIPS:
        from .ai_notes import MENU_SUFFIX as _SUFFIX

        ACTION_TIPS[_command] = ACTION_TIPS[_command].rstrip(".") + _SUFFIX


TAB_TIPS = {
    "Notes": "Write and edit the notes each track should sing (Ctrl+M)",
    "Pitch": "Fix one take note by note: drag notes into tune and tidy their "
             "vibrato and level. Double-click a clip to open it here",
    "Beat Box": "Make drum patterns from your own beatbox sounds",
    "Steps": "Step sequencer (F6): rows of kit, pad and instrument sounds by steps",
    "Mixer": "Set each track's volume and position between the speakers, and route "
             "parts into groups",
    "Effects": "Add and adjust effects such as EQ, compression and reverb for a "
               "part, a group or the whole mix",
    "Editor": "Edit what you selected: the notes of a part, the pitch of a sung clip, or a beat "
              "pattern -- with the track's effects underneath. Tab switches to the Mixer; Esc folds "
              "this away.",
}


def _reason(exc: BaseException) -> str:
    """One plain line saying why something failed, for a message box.

    The first line of the error only: a whole traceback, or a bare class name,
    tells a singer nothing they can act on.
    """
    text = str(exc).strip().splitlines()[0].strip() if str(exc).strip() else ""
    return text or "The reason was not reported."


def _failed(parent, title: str, what: str, exc: BaseException, next_step: str) -> None:
    """An error box that says what happened, why, and what to do about it."""
    QMessageBox.critical(parent, title, f"{what}\n\n{_reason(exc)}\n\n{next_step}")


def _breadcrumb(text: str) -> None:
    from ..core import diagnostics

    diagnostics.breadcrumb(text)


class _ClipSettings:
    """A clip's settings (timing, level, fades) are the Pitch editor's Tools drawer: this answers the
    calls the old Clip panel took, by opening the Pitch editor on the clip with its Tools showing."""

    def __init__(self, window) -> None:
        self.window = window

    def _showing(self) -> bool:
        w = self.window
        return w.tabs.currentWidget() is w.pitch_editor and not w.pitch_editor.drawer.folded             and not w._bottom_collapsed

    def isHidden(self) -> bool:  # noqa: N802 - Qt naming
        return not self._showing()

    def isVisible(self) -> bool:  # noqa: N802 - Qt naming
        return self._showing() and self.window.isVisible()

    def show(self) -> None:
        w = self.window
        clip_id = getattr(w.inspector, "clip_id", "") or w.arrangement.selected_clip_id() or ""
        if clip_id:
            w._open_pitch_editor(clip_id)
        else:
            w._reveal_tab(w.pitch_editor)
        w.pitch_editor.panel_button.setChecked(True)

    raise_ = show

    def hide(self) -> None:
        pass                               # the drawer stays as the user left it

    def setVisible(self, shown: bool) -> None:  # noqa: N802 - Qt naming
        if shown:
            self.show()

    def width(self) -> int:
        return self.window.pitch_editor.drawer.width() if self._showing() else 0

    def widget(self):
        return self.window.pitch_editor.side_panel


class MainWindow(QMainWindow):
    #: Studio events arrive on background threads (render, recording, device
    #: calibration). Qt widgets may only be touched from the GUI thread, so
    #: every event is bounced through this signal -- Qt queues it across the
    #: thread boundary automatically.
    studioEvent = Signal(str)

    MIN_WIDTH, MIN_HEIGHT = 940, 500

    def __init__(self, studio: Studio | None = None) -> None:
        super().__init__()
        self.studio = studio or Studio()
        #: The song the timeline was last fitted to; another one (New, Open) is fitted on arrival.
        self._shown_session = self.studio.session
        self.setWindowTitle("Acapella Studio")
        self._size_to_screen()
        # A floor: dragged narrower than this the transport was chopped mid-word and the menus lost
        # Audio, AI and Help. 940 x 500 still fits the smallest supported desktop (1280 x 720 at 125%).
        self.setMinimumSize(self.MIN_WIDTH, self.MIN_HEIGHT)

        self._build_ui()
        self._build_menu()
        self._connect()

        self.studioEvent.connect(self._on_studio_event)
        self.studio.subscribe(self.studioEvent.emit)
        # The built-in sampler's window, one per track, opened from its Plugin button.
        self._sampler_windows: dict = {}
        self.studio.sampler_editor_opener = self.open_sampler_editor
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(33)

        # Anything the app needs to say that happened before there was a window
        # to say it in -- a project named on the command line that would not
        # open. Taken now, shown once the event loop is running.
        self._startup_messages = self.studio.take_messages()

        application = QApplication.instance()
        if application is not None:
            application.installEventFilter(self)

        QTimer.singleShot(60, self._start_audio)
        QTimer.singleShot(3000, self._prepare_demo_in_background)
        QTimer.singleShot(0, lambda: self._apply_tab_visibility(self.arrangement.selected_track_id()))
        self._refresh_all()
        if self._startup_messages:
            QTimer.singleShot(0, self._report_startup_messages)
        self.assistant_dock = None
        self._restore_layout()
        self.arrangement.restore_narrow()             # the narrow track list, if chosen last time
        self._restore_window_state()
        self._load_extensions()
        # "Show this when Acapella Studio starts" off: a fresh, empty song starts as one empty singing track.
        if (not getattr(self.studio.prefs, "start_card", True) and not self.studio.project.tracks
                and self.studio.session.folder is None):
            QTimer.singleShot(0, lambda: self._empty_song(quiet=True))

    # ------------------------------------------------------------------
    # Window layout, kept between runs
    # ------------------------------------------------------------------
    def _restore_window_state(self) -> None:
        """Every dialog resizable and remembered; the bottom section's splits remembered (ui/window_state.py:
        window-layout.ini, not preferences.json). Nothing opens in a window of its own any more: a tab that
        was out in a window last time is simply back in its place."""
        from . import window_state

        window_state.install()
        window_state.remember_splitter(self.mixer_pane.split, "mixer/chain")
        roll = getattr(self.note_editor, "roll_split", None)
        if roll is not None:
            window_state.remember_splitter(roll, "notes/expression")
        store = window_state.store()
        if store.contains("panes/detached"):           # the old pop-out windows: forget them for good
            store.remove("panes/detached")
            store.remove("panes")
            store.sync()

    def _reset_layout(self) -> None:
        """View > Reset layout: every panel and divider back where Acapella Studio first put it."""
        self.arrangement.narrow_button.setChecked(False)
        from . import window_state

        window_state.reset()
        for panel in (self.left_panel,):
            panel.open_width = panel.DEFAULT_WIDTH
            panel.fold()
        self._split_user = False
        self._split_restored = False
        self._expand_bottom()
        self.tabs.setCurrentWidget(self.editor.focus or self.note_editor)
        self._apply_default_split()
        # The mixer's effects chain starts folded away (a strip's FX opens it): the strips get it all.
        self.mixer_pane.show_chain(False)
        split = self.mixer_pane.split
        total = sum(split.sizes()) or split.height()
        split.setSizes([total, 0])
        roll = getattr(self.note_editor, "roll_split", None)
        if roll is not None:
            total = sum(roll.sizes()) or roll.height()
            roll.setSizes([total * 6 // 7, total - total * 6 // 7])
        self.statusBar().showMessage("Layout reset", 3000)

    def _restore_layout(self) -> None:
        """Size, the side panels and the Arrange / bottom split as you left them. Layouts saved before the
        fixed sections (dock positions, floating docks) are not restored: the panels start folded, so
        nothing comes back somewhere you cannot find it."""
        import base64
        import json

        from PySide6.QtCore import QByteArray

        prefs = self.studio.prefs
        try:
            saved = json.loads(prefs.window_state) if prefs.window_state else {}
        except ValueError:
            saved = {}
        if not isinstance(saved, dict):
            saved = {}
        if prefs.window_geometry:
            try:
                self.restoreGeometry(QByteArray(base64.b64decode(prefs.window_geometry)))
            except ValueError:
                pass                # a damaged saved layout must not stop Acapella Studio starting
        panels = saved.get("panels") or {}
        self.left_panel.restore(panels.get("left") or {})
        if saved.get("split") and saved.get("version", 0) >= self.LAYOUT_VERSION:
            try:
                self.splitter.restoreState(QByteArray(base64.b64decode(saved["split"])))
                self._split_restored = True
            except (ValueError, TypeError):
                pass
        if saved.get("bottom") == "mixer":
            self.tabs.setCurrentWidget(self.mixer)
        self._sync_divider()

    #: Saved layouts from before this version (docks, the five-tab bottom zone) are not restored.
    LAYOUT_VERSION = 2

    def _save_layout(self) -> None:
        import base64
        import json

        prefs = self.studio.prefs
        prefs.window_geometry = base64.b64encode(bytes(self.saveGeometry())).decode("ascii")
        if self._bottom_collapsed:
            self._expand_bottom()                # saved unfolded: a folded section is a moment, not a layout
        prefs.window_state = json.dumps({
            "version": self.LAYOUT_VERSION,
            "split": base64.b64encode(bytes(self.splitter.saveState())).decode("ascii"),
            "panels": {"left": self.left_panel.state()},
            "bottom": "mixer" if self._mixer_showing() else "editor",
        })
        prefs.save()

    # ------------------------------------------------------------------
    # Claude
    # ------------------------------------------------------------------
    def _load_extensions(self) -> None:
        """Features Claude added (core/assistant.py): loaded at every start; a broken one is reported, not fatal."""
        from ..core.assistant import extensions_dir, load_extensions

        if not any(extensions_dir().glob("*.py")):
            return
        errors = load_extensions(self, self.studio)
        if errors:
            QTimer.singleShot(0, lambda: QMessageBox.warning(
                self, "An extension did not load",
                "These features Claude added could not be loaded (the app works without them; ask Claude to "
                "fix them, or delete the file from the extensions folder):\n\n" + "\n\n".join(errors)[:3000]))

    def _assistant_panel(self):
        """The Claude panel, made the first time it is wanted."""
        if self.assistant_dock is None:
            from .assistant_panel import AssistantPanel

            panel = AssistantPanel(self.studio, self)
            panel.changed_song.connect(self._refresh_all)
            self.assistant_dock = self.left_panel.set_widget("claude", panel)
        return self.assistant_dock.widget()

    #: The Co-writer's page in the Notes editor's drawer, made the first time it is wanted.
    cowriter_dock = None

    def _arrange_cowriter(self, intent: str | None = None, scope: str = "section"):
        """The one Co-writer, in the drawer at the right edge of the piano roll (the Notes tab, which
        this opens). ``scope`` "section": the selected section (or the loop) across tracks, its ideas
        drawn in the song above on the tracks they would land on; "notes": the notes selected in the
        roll, its ideas drawn in the roll. Returns the panel."""
        self._expand_bottom()
        if self.tabs.currentWidget() is not self.note_editor:
            self.tabs.setCurrentWidget(self.note_editor)
        if self.cowriter_dock is None:
            from .arrange_cowriter import make_panel

            panel = make_panel(self.studio, self.arrangement, self.note_editor)
            self.note_editor.connect_cowriter(panel)
            panel.host.changed.connect(self._refresh_light)
            # It was a fixed 330 px (narrower than its own row of idea buttons): in the panel it fills
            # the page, whatever width the panel is dragged to.
            panel.setMinimumWidth(0)
            panel.setMaximumWidth(16777215)
            dock = self.note_editor.drawer.set_widget("cowriter", panel)
            self.cowriter_dock = dock
            for signal in (self.arrangement.sectionSelected, self.arrangement.trackSelected):
                signal.connect(lambda *_a, p=panel: p.selection_changed())
            dock.visibilityChanged.connect(lambda shown, p=panel: None if shown else p.discard())
        dock = self.cowriter_dock
        dock.show()
        dock.raise_()
        panel = dock.widget()
        panel.set_scope(scope)
        panel.selection_changed()
        if intent:
            panel.run(intent)
        return panel

    def _palette_commands(self) -> list[tuple[str, object, str]]:
        """Every menu command, by its menu path, with what it does."""
        out = []
        for name, (action, _menu, text, _default, _originals) in self._commands.items():
            if action.text().replace("&", "") in ("Command palette...",):
                continue
            out.append((name, action, ACTION_TIPS.get(text, "") or action.toolTip()))
        out.extend(self._effect_commands())
        return out

    def _effect_commands(self) -> list[tuple[str, object, str]]:
        """"reverb" in Ctrl+K found only "Ask Claude": effects live in a menu inside the chain, not in the
        window's menus. One command per built-in effect adds it to the selected track and shows it."""
        from PySide6.QtGui import QAction

        from ..fx import builtins as bi

        cached = getattr(self, "_effect_actions", None)
        if cached is None:
            cached = self._effect_actions = []
            for specs in bi.by_category().values():
                for spec in specs:
                    action = QAction(f"Add {spec.label}", self)
                    action.setToolTip(spec.description or f"Add {spec.label} to the selected track")
                    action.triggered.connect(lambda _c=False, key=spec.key: self._add_effect_here(key))
                    cached.append((f"Effects > {spec.label}", action,
                                   spec.description or f"Add {spec.label} to the selected track's effects"))
        has_track = bool(self.arrangement.selected_track_id())
        for _name, action, _tip in cached:
            action.setEnabled(has_track)
        # Greyed with a reason, not just greyed.
        return [(name, action, tip if has_track else f"{tip} — select a track first")
                for name, action, tip in cached]

    def _add_effect_here(self, key: str) -> None:
        track_id = self.arrangement.selected_track_id()
        if not track_id:
            return
        self._show_fx("track", track_id)
        self.fx_rack._add_builtin(key)

    def _command_palette(self) -> None:
        from .command_palette import CommandPalette

        self._update_actions()          # greyed as they are now: the menus only refresh this as they open
        palette = CommandPalette(self._palette_commands(), self)
        palette.askClaude.connect(self._ask_claude)
        self._palette = palette
        palette.show_over(self)

    def _ask_claude(self, text: str) -> None:
        self._show_assistant()
        panel = self.assistant_dock.widget() if self.assistant_dock is not None else None
        if panel is not None and text:
            panel.input.setPlainText(text)
            panel.send(text)

    def _toggle_undo_history(self) -> None:
        self.history_dock.setVisible(self.history_dock.isHidden())
        if not self.history_dock.isHidden():
            self.undo_history.refresh()

    def _show_assistant(self, settings: bool = True) -> None:
        """AI > Talk to Claude: the Claude page of the right panel, focused. ``settings``: with Claude off,
        open its settings too (not from the rail icon, which only shows the page)."""
        panel = self._assistant_panel()
        dock = self.assistant_dock
        if dock.isVisible() and panel.input.hasFocus():
            dock.hide()
            return
        dock.show()
        dock.raise_()
        if settings and not self.studio.prefs.claude_enabled:
            panel.open_settings()
        panel.input.setFocus()

    def _claude_check(self, pdf: str = "") -> None:
        from .claude_check import ClaudeCheckDialog

        dialog = ClaudeCheckDialog(self.studio, self, pdf=pdf)
        dialog.exec()
        if dialog.fixed:
            self._refresh_all()
            self.statusBar().showMessage(f"Claude's corrections: {dialog.fixed} made (Ctrl+Z to undo)", 10000)

    def _remember_score(self, source: str) -> None:
        """Keep which sheet music the song came from, so Claude can check against it later."""
        if source:
            self.studio.session.begin("score source")
            self.studio.project.score.source_file = str(source)
            self.studio.session.commit("score")

    def _assistant_settings(self) -> None:
        self._assistant_panel().open_settings()

    def _open_claude_changes(self) -> None:
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        from ..core.assistant import changelog_path, extensions_dir

        target = changelog_path() if changelog_path().exists() else extensions_dir()
        if target == extensions_dir():
            self.statusBar().showMessage("Claude has not added any features yet; opening the extensions folder.", 6000)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(target)))

    def _size_to_screen(self) -> None:
        """Open at a size that suits the actual display.

        A hard-coded 1660x980 is a window that is too big on a laptop and a
        postage stamp on a large monitor -- and the note editor, which is the
        part most worth having room for, is the thing that loses out.
        """
        screen = QApplication.primaryScreen()
        if screen is None:
            self.resize(1660, 980)
            return
        space = screen.availableGeometry()
        self.resize(
            max(1100, int(space.width() * 0.9)),
            max(700, int(space.height() * 0.9)),
        )
        # The layout's own minimum can still be wider than the display, in which
        # case Qt ignores the resize. Centring on the size we *asked* for then
        # put the left edge at (1366 - 1897) // 2 = -266, so the Sections dock,
        # the part headers and the left of the menu bar were off the screen for
        # good. Whatever size we actually got, the top-left corner stays on it.
        self.move(
            max(space.left(), space.left() + (space.width() - self.width()) // 2),
            max(space.top(), space.top() + (space.height() - self.height()) // 2),
        )

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.transport = TransportBar(self.studio)
        layout.addWidget(self.transport)

        # Three fixed sections (ui/sections_layout.py): a folding panel at each side, and between them
        # Arrange over one bottom section that shows the Editor or the Mixer. Nothing floats or detaches.
        from .sections_layout import GripSplitter, SidePanel

        self.columns = GripSplitter(Qt.Orientation.Horizontal)
        self.left_panel = SidePanel("left")
        self.splitter = GripSplitter(Qt.Orientation.Vertical, bar=True)
        self.arrangement = ArrangementView(self.studio)
        self.splitter.addWidget(self.arrangement)

        from .bottom_zone import BottomTabs, EditorPane

        # The bottom section: the Editor (Notes, Pitch, Beat Box or Steps, whichever the selection needs)
        # or the Mixer with the selected track's effects as a device chain under its strips.
        self.tabs = BottomTabs()
        self.note_editor = NoteEditor(self.studio)
        self.pitch_editor = PitchEditor(self.studio)
        self.beatbox = BeatBoxEditor(self.studio)
        self.steps_view = StepSequencer(self.studio)
        self.mixer = MixerView(self.studio)
        self.fx_rack = FxRack(self.studio, horizontal=True)
        self.editor = EditorPane([
            (self.note_editor, "Notes", "music", TAB_TIPS["Notes"]),
            (self.pitch_editor, "Pitch", "tune", TAB_TIPS["Pitch"]),
            (self.beatbox, "Beat Box", "drum", TAB_TIPS["Beat Box"]),
            (self.steps_view, "Steps", "grip", TAB_TIPS["Steps"]),
        ])
        # One pitch range in view, shared by the Notes and Pitch editors (and their piano keys).
        from .piano_keys import PitchView

        self.pitch_view = PitchView(self)
        self.note_editor.set_pitch_view(self.pitch_view)
        if hasattr(self.pitch_editor, "set_pitch_view"):
            self.pitch_editor.set_pitch_view(self.pitch_view)
        self.mixer_pane = EditorPane([(self.mixer, "Mixer", "mixer", TAB_TIPS["Mixer"])], chain=self.fx_rack)
        self.mixer_pane.head.hide()                  # one page: the divider's switch already says Mixer
        self.tabs.add_pane(self.editor, "Editor")
        self.tabs.add_pane(self.mixer_pane, "Mixer")
        # Opens on the Editor: what is selected, editable at once.
        self.tabs.setCurrentWidget(self.note_editor)
        self.tabs.collapseRequested.connect(self._collapse_bottom)
        self.tabs.revealRequested.connect(self._expand_bottom)
        self._bottom_collapsed = False
        self._bottom_sizes: list[int] = []
        self.splitter.addWidget(self.tabs)
        # Any height, as the user drags: below its editors' own floor the section clips rather than
        # stopping the divider, and dragged to a sliver it folds to its bar (_split_dragged).
        self.tabs.setMinimumHeight(1)
        self.tabs.currentChanged.connect(self._tab_changed)
        self._build_divider()

        # Beat Box and the playlist, FL-style: the chosen pattern is the brush,
        # picking up a block shows its pattern, double-clicking one opens it.
        self.beatbox.patternChosen.connect(self._brush_chosen)
        self.beatbox.recordRequested.connect(self._record_beatbox)
        self.beatbox.dubRequested.connect(self._dub_sound)
        self.beatbox.changed.connect(self.arrangement.lanes.update)
        self.arrangement.lanes.patternSelected.connect(self.beatbox.set_pattern)
        self.arrangement.lanes.patternActivated.connect(self._open_pattern)
        self.arrangement.patternEditRequested.connect(self._open_pattern)
        self._brush_chosen(self.beatbox.current_pattern_id())
        # The step sequencer: its rows' notes open in the piano roll, and it drops into the song.
        self.steps_view.openInPianoRoll.connect(self._open_pattern)
        self.steps_view.changed.connect(self.arrangement.lanes.update)
        self.steps_view.placed.connect(self._step_pattern_placed)
        self.steps_view.playhead_beat = lambda: float(self.studio.playback.position)
        self.arrangement.lanes.stepPatternDropped.connect(self._step_pattern_dropped)
        self.arrangement.lanes.audioFilesDropped.connect(self.import_audio_files)
        # The editors are where the work happens, so they get the larger share
        # and both panes stretch with the window. Fixed pixel sizes gave the
        # editors 420 px whatever the screen was.
        # About two thirds to the arrangement, a third to the bottom zone, as the window grows or shrinks.
        self.splitter.setStretchFactor(0, 2)
        self.splitter.setStretchFactor(1, 1)
        # Even split: at 42 / 58 a 768 px laptop showed only 2 1/2 of 7 parts. Dragged sizes are kept
        # between runs (_restore_layout).
        # The arrangement gets the room: the bottom zone starts at about a third (dragged sizes are kept
        # between runs, see _restore_layout).
        self.splitter.setSizes([
            int(self.height() * 0.65), int(self.height() * 0.35),
        ])
        self.splitter.setChildrenCollapsible(False)
        self.splitter.splitterMoved.connect(self._split_dragged)
        self.columns.addWidget(self.left_panel)
        self.columns.addWidget(self.splitter)
        self.columns.setStretchFactor(0, 0)
        self.columns.setStretchFactor(1, 1)
        self.columns.splitterMoved.connect(lambda *_a: self.left_panel.remember_width())
        layout.addWidget(self.columns, 1)
        for panel in (self.left_panel,):
            panel._apply_fold()                  # now that it is in the splitter: no grip beside a folded rail

        self.setCentralWidget(central)

        # -- the side panels ------------------------------------------------------------------
        # Left: the song's shape (its sections). Right: helpers for the
        # selection (the Clip inspector, the Co-writer, Claude, the undo history). Each folds to its rail.
        self.inspector = ClipInspector(self.studio)
        # Its Clip actions button shows the clip's right-click menu, built by the same function.
        self.inspector.clip_menu = lambda menu, clip: self.arrangement.lanes.clip_actions(menu, clip)
        self.sections = SectionList(self.studio)
        from .undo_history import UndoHistory

        self.undo_history = UndoHistory(self.studio)
        # One sidebar, at the left: the song's sections, Claude and the undo history, one page at a
        # time, folding to its icon rail. The clip's settings are the Pitch editor's Tools drawer, and the
        # Co-writer is the Notes editor's drawer: each beside what it changes.
        left = self.left_panel
        from .lessons import LearnPage

        self.learn_page = LearnPage(list(getattr(self.studio.prefs, "lessons_done", []) or []))
        self.learn_page.startRequested.connect(self.start_lesson)
        self.learn_page.tourRequested.connect(self.show_tour)
        self.learn_page.glossaryRequested.connect(lambda: self._show_glossary())
        self.learn_dock = left.add_page(
            "learn", "Learn", "graduation-cap", "Learn: hands-on lessons, for anyone new to recording",
            widget=self.learn_page)
        self.section_dock = left.add_page(
            "sections", "Sections", "sections", "Sections: the song's verse, chorus... Click one to work on it",
            widget=self.sections)
        left.add_page("claude", "Claude", "voice", "Claude: your producer and sound engineer",
                      opener=lambda: self._show_assistant(settings=False))
        self.history_dock = left.add_page(
            "history", "Undo history", "undo", "Undo history: every change you can go back to",
            widget=self.undo_history)
        self.inspector_dock = _ClipSettings(self)
        self.note_editor.attach_cowriter(lambda intent=None: self._cowriter(intent))
        self.note_editor.drawer._openers["cowriter"] = (
            lambda: self._arrange_cowriter(scope=self._cowriter_scope()))
        self.history_dock.visibilityChanged.connect(lambda shown: shown and self.undo_history.refresh())

        # -- status bar ----------------------------------------------------
        status = self.statusBar()
        # Compact badges, DAW-style: engine, sample rate, buffer/latency, CPU. The full story (device
        # names, warnings) is in each badge's tooltip and in Audio > Audio settings.
        self.audio_label = QLabel("Audio starting")
        self.audio_label.setProperty("role", "badge")
        self.audio_label.setToolTip("Whether the audio interface is running, and at what settings")
        self.rate_badge = QLabel("")
        self.rate_badge.setProperty("role", "badge")
        self.rate_badge.setToolTip("Sample rate: how many times a second the sound is measured.")
        self.buffer_badge = QLabel("")
        self.buffer_badge.setProperty("role", "badge")
        self.buffer_badge.setToolTip("Buffer size and the delay it adds. Smaller is quicker to respond but "
                                     "can crackle. Change it in Audio > Audio settings.")
        self.cpu_badge = QLabel("")
        self.cpu_badge.setProperty("role", "badge")
        self.cpu_badge.setToolTip("How much of each audio buffer's time the real-time engine needs. "
                                  "Near 100% it starts to crackle.")
        # With no audio running: a clear way in, not a diagnostic.
        self.setup_audio_badge = QPushButton("Set up audio")
        self.setup_audio_badge.setProperty("role", "badge-button")
        self.setup_audio_badge.setToolTip("Choose your microphone, speakers and buffer, step by step")
        self.setup_audio_badge.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setup_audio_badge.setMinimumHeight(theme.HEIGHT_S)
        self.setup_audio_badge.clicked.connect(lambda: self._setup_audio_wizard())
        # At the right, with the other permanent badges: the left is where messages are written, and a
        # message used to be painted underneath these badges, both unreadable.
        for badge in (self.audio_label, self.setup_audio_badge, self.rate_badge, self.buffer_badge,
                      self.cpu_badge):
            badge.hide()
            status.addPermanentWidget(badge)
        self.audio_label.show()
        self._cpu_timer = QTimer(self)
        self._cpu_timer.setInterval(1000)
        self._cpu_timer.timeout.connect(self._update_cpu_badge)
        self.render_bar = QProgressBar()
        self.render_bar.setFixedWidth(130)
        self.render_bar.setTextVisible(False)
        self.render_bar.setToolTip(
            "The app is updating the processed audio after your changes. You can keep "
            "working; playback catches up when it finishes."
        )
        self.render_bar.hide()
        status.addPermanentWidget(self.render_bar)
        self.render_label = QLabel("")
        self.render_label.setToolTip(
            "What the app is processing in the background, or a problem it ran into"
        )
        status.addPermanentWidget(self.render_label)
        self.xrun_label = QLabel("")
        self.xrun_label.setToolTip(
            "Dropouts: how many times the computer could not keep up with the audio, "
            "which can cause clicks. If this keeps rising, choose a larger buffer "
            "size in Audio settings."
        )
        status.addPermanentWidget(self.xrun_label)

    def _build_divider(self) -> None:
        """The bar between the song and the editor zone: one row of tabs (Notes, Pitch, Beat Box, Steps,
        then the Mixer set apart), the grip, and a chevron that folds the zone away."""
        from PySide6.QtWidgets import QToolButton

        from .sections_layout import ZoneTabs

        bar = self.splitter.handle(1)
        self.divider = bar
        pages = [(self.note_editor, "Notes", "music", TAB_TIPS["Notes"]),
                 (self.pitch_editor, "Pitch", "tune", TAB_TIPS["Pitch"]),
                 (self.beatbox, "Beat Box", "drum", TAB_TIPS["Beat Box"]),
                 (self.steps_view, "Steps", "grip", TAB_TIPS["Steps"])]
        self.zone_tabs = ZoneTabs(pages, (self.mixer, "Mixer", "mixer", TAB_TIPS["Mixer"]))
        self.zone_tabs.chosen.connect(self._zone_chosen)
        #: The old name (the tour points at it).
        self.section_switch = self.zone_tabs
        bar.left.addWidget(self.zone_tabs)
        # The Editor's own segmented switch is replaced by the tabs above.
        self.editor.head.hide()
        self.editor.pageChanged.connect(lambda _w: self._tab_changed(0))
        fold = QToolButton()
        fold.setAutoRaise(True)
        fold.setIconSize(QSize(16, 16))
        fold.setToolTip("Fold the Editor / Mixer away, or open it again")
        fold.setStyleSheet("QToolButton { padding: 1px; }")
        fold.setFixedSize(26, 24)
        fold.setAccessibleName("Fold the editor and mixer")
        fold.setCursor(Qt.CursorShape.PointingHandCursor)
        fold.clicked.connect(self._toggle_bottom_fold)
        bar.right.addWidget(fold)
        self.bottom_fold = fold
        bar.doubleClicked.connect(self._toggle_bottom_fold)
        bar.released.connect(self._divider_released)
        self._sync_divider()

    def _choose_section(self, key: str) -> None:
        self._zone_chosen(self.mixer if key == "mixer" else (self.editor.focus or self.note_editor))

    def _zone_chosen(self, widget) -> None:
        """A tab on the divider bar: that workspace, unfolding the zone if it was folded."""
        self._expand_bottom()
        if widget is self.mixer:
            self._show_mixer()
        else:
            self.tabs.setCurrentWidget(widget)
        self._sync_divider()

    def _sync_divider(self) -> None:
        """The switch, the page switch and the chevron say what the bottom section shows."""
        if not hasattr(self, "bottom_fold"):
            return
        from .icons import icon

        mixing = self._mixer_showing()
        for page in self.editor.pages:
            self.zone_tabs.set_available(page, self.editor.available(page))
        self.zone_tabs.set_current(self.mixer if mixing else (self.editor.focus or self.note_editor))
        self.bottom_fold.setIcon(icon("chevron-up" if self._bottom_collapsed else "chevron-down",
                                      theme.TEXT_DIM, active=theme.TEXT))
        self.bottom_fold.setToolTip("Unfold the editors (or double-click the bar)" if self._bottom_collapsed
                                    else "Fold the editors away, giving the song the room (Esc)")
        self.bottom_fold.setAccessibleName("Unfold the editor and mixer" if self._bottom_collapsed
                                           else "Fold the editor and mixer")

    def _mixer_showing(self) -> bool:
        return self.tabs.pane_of(self.tabs.currentWidget()) is self.mixer_pane

    def _toggle_bottom_fold(self) -> None:
        if self._bottom_collapsed:
            self._expand_bottom()
        else:
            self._collapse_bottom()

    def _build_menu(self) -> None:
        bar = self.menuBar()
        #: Every key registered, and who registered it. Two actions on one key
        #: make Qt refuse to trigger either -- "Ambiguous shortcut overload" to
        #: a stderr the shipped launcher does not have -- so Ctrl+M and
        #: Ctrl+Shift+S were both dead while both menus went on printing the
        #: key beside the item. Collected as they are registered so the next
        #: clash is caught at startup rather than by a user pressing it.
        self._shortcut_owners: dict[str, list[str]] = {}
        #: Command name ("Transport > Play / pause") -> (action, menu, Acapella Studio's key).
        #: Keyboard schemes and the user's own keys are applied over these.
        self._commands: dict[str, tuple] = {}
        self._keyboard_map = None               # made the first time it is opened

        file_menu = bar.addMenu("&File")
        self._action(file_menu, "&New song", "Ctrl+N", self._new_project)
        self._action(file_menu, "New song from sheet &music...", "Ctrl+Alt+N", lambda: self._song_from_sheet())
        self._action(file_menu, "Song &library...", "Ctrl+Alt+L", lambda: self._open_from_library())
        self._action(file_menu, "New song from a &template...", "", self._new_from_template)
        self._action(file_menu, "&Open...", "Ctrl+O", self._open_project)
        # The songs opened lately, as in every other program: before, they were only on the start card,
        # which is gone as soon as a song has a track.
        self._recent_menu = file_menu.addMenu("Open &recent")
        self._recent_menu.setToolTipsVisible(True)
        self._recent_menu.aboutToShow.connect(self._fill_recent_menu)
        self._fill_recent_menu()
        self._action(file_menu, "Open &demo song", "", self.open_demo_song)
        self._action(file_menu, "&Save", "Ctrl+S", self._save_project)
        self._action(file_menu, "Save &as...", "Ctrl+Shift+S", self._save_project_as)
        self._action(file_menu, "Save as &template...", "", self._save_as_template)
        file_menu.addSeparator()
        # lambdas: QAction.triggered passes checked=False, which must not land in the optional path arguments
        self._action(file_menu, "&Import MIDI score...", "Ctrl+I", lambda: self._import_midi())
        self._action(file_menu, "Import &sheet music (PDF or MusicXML)...", "Ctrl+Shift+P",
                     lambda: self._import_sheet_music())
        self._action(file_menu, "Import from a &recording...", "Ctrl+Shift+I", lambda: self._import_recording())
        self._action(file_menu, "&Export...", "Ctrl+E", self._export)
        file_menu.addSeparator()
        self._action(file_menu, "E&xit", "Ctrl+Q", self.close)

        edit_menu = bar.addMenu("&Edit")
        self._undo_action = self._action(
            edit_menu, "&Undo", QKeySequence.StandardKey.Undo, self._undo
        )
        self._redo_action = self._action(
            edit_menu, "&Redo", QKeySequence.StandardKey.Redo, self._redo
        )
        edit_menu.addSeparator()
        arrangement = self.arrangement
        self._scoped(edit_menu, "Split clips at the playhead", "S", arrangement.split_selected)
        self._scoped(edit_menu, "Copy clips", "Ctrl+C", arrangement.copy_selected)
        self._scoped(edit_menu, "Cut clips", "Ctrl+X", arrangement.cut_selected)
        self._scoped(edit_menu, "Paste clips at the playhead", "Ctrl+V", arrangement.paste_at_playhead)
        self._scoped(edit_menu, "Duplicate clips", "Ctrl+D", arrangement.duplicate_selected)
        self._scoped(edit_menu, "Mute / unmute clips", "M", arrangement.toggle_mute_selected)
        self._scoped(edit_menu, "Delete clips", "Del", arrangement.delete_selected)
        self._action(edit_menu, "Quantize clips...", "", self._quantize_clips)
        self._action(edit_menu, "Reverse clips", "", self._reverse_clips)
        self._scoped(edit_menu, "Select all clips", "Ctrl+A", arrangement.select_all_clips)
        edit_menu.addSeparator()
        self._action(edit_menu, "&Keyboard shortcuts...", "", self._edit_shortcuts)
        edit_menu.addSeparator()
        # One box for every command and for Claude (Ctrl+K was the Claude chat alone).
        self._action(edit_menu, "Command palette...", "Ctrl+K", self._command_palette)
        self._action(edit_menu, "Undo history", "Ctrl+Alt+Z", self._toggle_undo_history)

        song_menu = bar.addMenu("S&ong")
        self._action(song_menu, "Tempo, time signature and &key...", "Ctrl+Shift+B",
                     self._song_settings)
        self._action(song_menu, "Where the song &starts (lead-in)...", "",
                     self._song_start)
        self._action(song_menu, "&Bar 1 starts at the playhead", "Ctrl+Shift+1",
                     self._set_bar_origin_here)
        song_menu.addSeparator()
        self._action(song_menu, "Arrange my melody...", "", lambda: self._arrange_melody())
        self._action(song_menu, "Co-writer", "Ctrl+H", lambda: self._cowriter())
        self._action(song_menu, "Harmonize selection", "", lambda: self._cowriter("harmonize"))
        # The same panel on a whole section (kept for its key: Ctrl+Shift+H).
        self._action(song_menu, "Co-writer on a whole section", "Ctrl+Shift+H", lambda: self._arrange_cowriter())

        transport_menu = bar.addMenu("&Transport")
        self._action(transport_menu, "Play / pause", "Space", lambda: self._toggle_play())
        self._action(transport_menu, "Play from the mouse", "Shift+Space", self._play_from_mouse)
        self._action(transport_menu, "Loop the selection", "Ctrl+Shift+L", self._loop_selection)
        write = self._action(transport_menu, "Write automation", "",
                             lambda on=False: self.studio.set_automation_write(bool(on)))
        write.setCheckable(True)
        write.toggled.connect(lambda on: self.studio.set_automation_write(bool(on)))
        self._action(transport_menu, "Stop", "Return", self._stop)
        self._action(transport_menu, "Discard last take", "Ctrl+Backspace", lambda: self._discard_take())
        self._action(transport_menu, "Practice", "Alt+P", self._toggle_practice)
        # Esc leaves Practice -- only while it is on, so Esc keeps its other jobs.
        self._exit_practice_action = self._action(transport_menu, "Stop practice", "Esc", self._exit_practice)
        self._exit_practice_action.setEnabled(False)
        self._action(transport_menu, "Punch on / off", "Shift+P", lambda: self._set_punch(None))
        self._action(transport_menu, "Punch-record the selection", "Shift+R", self._punch_record_selection)
        self._record_action = self._action(transport_menu, "Record", "R", self._record_command)
        self._action(transport_menu, "Play section", "P", self._play_section)
        self._action(transport_menu, "Loop section", "L", self._toggle_loop)
        self._action(transport_menu, "Metronome", "C", self._toggle_click)
        transport_menu.addSeparator()
        self._action(transport_menu, "Previous section", "Alt+Left", lambda: self._step(-1))
        self._action(transport_menu, "Next section", "Alt+Right", lambda: self._step(1))

        parts_menu = bar.addMenu("&Tracks")
        self._action(parts_menu, "&Add a track", "Ctrl+Shift+N", self._add_part)
        self._action(parts_menu, "Add an &instrument track...", "", self._add_instrument_part)
        self._action(parts_menu, "Import audio &files...", "", lambda: self.import_audio_files())
        # These need a part selected, which is not the state at startup: each of
        # their slots used to return in silence, with no greyed-out item to say
        # why. Ctrl+M is deliberately not among them -- with no part selected it
        # still opens the Notes tab, which is what the tab's tooltip promises.
        self._part_actions = [
            self._action(parts_menu, "&Duplicate this track", "Ctrl+Shift+D",
                         self._duplicate_part),
        ]
        self._action(parts_menu, "Edit this track's &notes", "Ctrl+M", self._show_notes)
        self._action(parts_menu, "Freeze / unfreeze this track", "", self._toggle_freeze)
        self._action(parts_menu, "Bounce this track in place", "", self._bounce_track)
        self._action(parts_menu, "Track groups...", "", self._show_groups)
        self._part_actions += [
            self._action(parts_menu, "Move track &up", "Ctrl+Alt+Up",
                         lambda: self._move_part(-1)),
            self._action(parts_menu, "Move track do&wn", "Ctrl+Alt+Down",
                         lambda: self._move_part(1)),
            self._action(parts_menu, "Show or hide &takes for comping", "",
                         self._toggle_takes),
        ]
        parts_menu.addSeparator()
        self._part_actions.append(
            self._action(parts_menu, "De&lete this track...", "", self._delete_part)
        )

        sections_menu = bar.addMenu("&Sections")
        self._action(sections_menu, "&Add a section", "Ctrl+Shift+A", self._add_section)
        self._action(sections_menu, "De&tect sections automatically", "", self._detect_sections)
        # Not Ctrl+Shift+S: that is Save As, and sharing it killed both.
        self._section_actions = [
            self._action(sections_menu, "&Split at the playhead", "Ctrl+Shift+X",
                         self._split_section),
            self._action(sections_menu, "&Merge with the next one", "",
                         self._merge_section),
            self._action(sections_menu, "&Rename...", "F2", self._rename_section),
        ]
        sections_menu.addSeparator()
        self._section_actions.append(
            self._action(sections_menu, "&Delete this section...", "",
                         self._delete_section)
        )

        tune_menu = bar.addMenu("T&une")
        self._section_actions.append(
            self._action(tune_menu, "Tune this section", "Ctrl+T", self._tune_section)
        )
        self._action(tune_menu, "Tune the whole song", "Ctrl+Shift+T", self._tune_song)

        view_menu = bar.addMenu("&View")
        self._action(view_menu, "Zoom in", "Ctrl+=", lambda: self.arrangement.zoom(1.25))
        self._action(view_menu, "Zoom out", "Ctrl+-", lambda: self.arrangement.zoom(0.8))
        self._action(view_menu, "Fit song", "Ctrl+0", lambda: self.arrangement.zoom_to_fit())
        self._action(view_menu, "Step sequencer", "F6", self._open_steps)
        follow = self._action(view_menu, "Follow the playhead", "Ctrl+Shift+F",
                              lambda on=False: setattr(self.studio.playback, "follow", bool(on)))
        follow.setCheckable(True)
        follow.setChecked(True)
        follow.setToolTip("Scroll the timeline and the notes to keep the playhead in sight while playing")
        follow.toggled.connect(lambda on: setattr(self.studio.playback, "follow", bool(on)))
        self._section_actions.append(
            self._action(view_menu, "Fit section", "Ctrl+9", self._zoom_section)
        )
        # Track heights, as in Ableton and FL (also: drag a header's bottom edge, Ctrl+Alt+wheel).
        from .arrangement import COLLAPSED_LANE_HEIGHT, DEFAULT_LANE_HEIGHT

        self._action(view_menu, "Taller tracks", "Ctrl+Alt+=", lambda: self.arrangement.scale_heights(1.25))
        self._action(view_menu, "Shorter tracks", "Ctrl+Alt+-", lambda: self.arrangement.scale_heights(0.8))
        self._action(view_menu, "Collapse all tracks", "",
                     lambda: self.arrangement.set_all_heights(COLLAPSED_LANE_HEIGHT))
        self._action(view_menu, "Expand all tracks", "",
                     lambda: self.arrangement.set_all_heights(DEFAULT_LANE_HEIGHT))
        view_menu.addSeparator()
        # Same slot as the Parts entry, which keeps Ctrl+M: a second action on
        # the key would make the key do nothing at all.
        self._action(view_menu, "Edit the notes of this track", "", self._show_notes)
        self._action(view_menu, "Mixer", "Ctrl+Alt+M", self._show_mixer)
        self._action(view_menu, "Switch editor / mixer", "", self._toggle_mixer)
        self._action(view_menu, "Arrangement", "", lambda: self.arrangement.setFocus())
        view_menu.addSeparator()
        # The side panels' pages, by name (each also has an icon on its panel's rail).
        for dock, text in ((self.section_dock, "Sections"), (self.history_dock, "Undo history")):
            toggle = dock.toggleViewAction()
            toggle.setText(text)
            toggle.setToolTip(f"Show or hide {text} in the sidebar")
            view_menu.addAction(toggle)
        self._action(view_menu, "Clip settings", "", lambda: self.inspector_dock.show())
        self._action(view_menu, "Fold or unfold the sidebar", "", self.left_panel.toggle_fold)
        self._action(view_menu, "Fold or unfold the editors", "", self._toggle_bottom_fold)
        self._action(view_menu, "Reset layout", "", self._reset_layout)

        audio_menu = bar.addMenu("&Audio")
        self._action(audio_menu, "Audio settings...", "Ctrl+,", self._audio_settings)
        self._action(audio_menu, "MIDI keyboard...", "", self._midi_settings)
        self._action(audio_menu, "Re-render everything", "Ctrl+Shift+R", self._force_render)

        # One AI menu (it was two: AI Voice and Claude): voices first, then Claude.
        ai_menu = bar.addMenu("&AI")
        self._action(ai_menu, "Sing tracks in an AI voice...", "Ctrl+Shift+V", lambda: self._sing_ai_voice())
        self._action(ai_menu, "Make an AI voice...", "", lambda: self._make_ai_voice())
        self._action(ai_menu, "Train an AI voice...", "", lambda: self._train_ai_voice())
        self._action(ai_menu, "Manage AI voices...", "", lambda: self._manage_ai_voices())
        ai_menu.addSeparator()
        self._action(ai_menu, "Set up AI features...", "", lambda: self.show_ai_setup())
        ai_menu.addSeparator()
        self._action(ai_menu, "Talk to Claude", "Ctrl+Shift+K", lambda: self._show_assistant())
        self._action(ai_menu, "Check notes against the sheet music...", "",
                     lambda: self._claude_check())
        self._action(ai_menu, "Claude settings...", "", lambda: self._assistant_settings())
        self._action(ai_menu, "Log of features Claude added", "",
                     lambda: self._open_claude_changes())

        help_menu = bar.addMenu("&Help")
        self._action(help_menu, "&Learn Acapella Studio (lessons)", "F1", self.show_lessons)
        self._action(help_menu, "Quick &tour", "", self.show_tour)
        self._action(help_menu, "Open &demo song", "", self.open_demo_song)
        self._action(help_menu, "Set up &audio and MIDI...", "", self._setup_audio_wizard)
        help_menu.addSeparator()
        # Where people look for them: the sheet of every key (and where to change them), and Ctrl+K.
        self._action(help_menu, "&Keyboard shortcuts", "Ctrl+/", self._edit_shortcuts)
        self._action(help_menu, "Keyboard &map", "F3", self._toggle_keyboard_map)
        self._action(help_menu, "Reset &hints", "", self._reset_hints)
        self._action(help_menu, "&Find a command...", "", self._command_palette)
        self._action(help_menu, "&Glossary", "", self._show_glossary)
        help_menu.addSeparator()
        # When something goes wrong: the logs and a report to send (ui/diagnostics_ui.py).
        self._action(help_menu, "Report a &bug...", "", self._report_bug)
        self._action(help_menu, "Open &logs folder", "", self._open_logs_folder)
        help_menu.addSeparator()
        self._action(help_menu, "What's &new", "", self._show_whats_new)
        self._action(help_menu, "Check for &updates...", "", self._check_for_updates)
        auto = self._action(help_menu, "Check for updates automatically", "", self._toggle_update_check)
        auto.setCheckable(True)
        auto.setChecked(bool(getattr(self.studio.prefs, "check_updates", True)))
        self._action(help_menu, "&About Acapella Studio", "", self._show_about)

        for menu in (edit_menu, parts_menu, sections_menu, tune_menu, view_menu):
            menu.aboutToShow.connect(self._update_actions)
        self.apply_shortcuts()
        self._advanced_places: list[tuple] = []
        self._fit_menus_to_mode()

    def _action(self, menu, text: str, shortcut, slot) -> QAction:
        action = QAction(text, self)
        if shortcut:
            action.setShortcut(shortcut)
        # First, so the trail in a bug report has the command even when the command is what fails.
        name = self._command_name(menu, text)
        action.triggered.connect(lambda *_: _breadcrumb(name))
        action.triggered.connect(slot)
        action.setShortcutContext(Qt.ShortcutContext.ApplicationShortcut)
        self._register(menu, action, text)
        menu.addAction(action)
        self.addAction(action)
        return action

    # -- Simple and Advanced -----------------------------------------------
    def _fit_menus_to_mode(self) -> None:
        """Take the Advanced commands out of the menus in Simple mode, and put them back where they were.
        Only out of the menus: their keys and Ctrl+K go on working."""
        for menu, action, before in reversed(self._advanced_places):
            menu.insertAction(before, action)                # before None: at the end
        self._advanced_places = []
        if getattr(self.studio.prefs, "advanced_mode", False):
            return
        for name in ADVANCED_COMMANDS:
            action, menu = self._commands[name][:2]
            items = menu.actions()
            after = items[items.index(action) + 1:]
            self._advanced_places.append((menu, action, after[0] if after else None))
            menu.removeAction(action)

    def _mode_switched(self, advanced: bool) -> None:
        self._fit_menus_to_mode()
        self.arrangement.refresh()
        self.statusBar().showMessage(
            "Advanced mode: every control and menu command is showing" if advanced else
            "Simple mode: the extra controls are put away. Your song has not changed", 4000)

    @staticmethod
    def _command_name(menu, text: str) -> str:
        return f"{menu.title().replace('&', '')} > {text.replace('&', '')}"

    def _register(self, menu, action: QAction, text: str) -> None:
        default = action.shortcut().toString(QKeySequence.SequenceFormat.PortableText)
        # Undo and redo come with the platform's alternatives (Ctrl+Y as well as
        # Ctrl+Shift+Z): kept whenever the key is left as it was.
        self._commands[self._command_name(menu, text)] = (action, menu, text, default,
                                                          list(action.shortcuts()))

    def _note_shortcut(self, menu, action: QAction, text: str) -> None:
        keys = action.shortcut().toString()
        if not keys:
            return
        self._shortcut_owners.setdefault(keys, []).append(self._command_name(menu, text))

    def shortcut_defaults(self) -> dict[str, str]:
        """Every command with a menu entry, and Acapella Studio's own key for it."""
        return {cmd: entry[3] for cmd, entry in self._commands.items()}

    def apply_shortcuts(self) -> None:
        """Set every command's key from the chosen scheme and the user's own keys."""
        from . import shortcuts

        prefs = self.studio.prefs
        own = dict(getattr(prefs, "shortcuts", {}) or {})
        for old, new in RENAMED_COMMANDS.items():     # keys set under the old menu names still apply
            if old in own and new not in own:
                own[new] = own.pop(old)
        keys = shortcuts.resolve(self.shortcut_defaults(), getattr(prefs, "shortcut_scheme", "Acapella Studio"), own)
        if not shortcuts.single_keys_on(own):          # Keyboard shortcuts > Single-key shortcuts, unticked
            keys = shortcuts.without_single_keys(keys)
        self._shortcut_owners = {}
        for cmd, (action, menu, text, default, originals) in self._commands.items():
            if keys[cmd] == default and originals:
                action.setShortcuts(originals)
            else:
                action.setShortcut(QKeySequence(keys[cmd]))
            self._describe(menu, action, text)
            self._note_shortcut(menu, action, text)
        self._warn_about_duplicate_shortcuts()
        if self._keyboard_map is not None:
            self._keyboard_map.refresh()

    def _toggle_keyboard_map(self) -> None:
        """The picture of the keyboard (ui/keyboard_map.py), beside the studio until closed."""
        from .keyboard_map import KeyboardMap

        if self._keyboard_map is None:
            keys = self.transport.computer_keys
            self._keyboard_map = keys.map_window = KeyboardMap(self._commands, keys, self._edit_shortcuts, self)
        shown = self._keyboard_map
        if shown.isVisible():
            shown.close()
        else:
            shown.show()
            shown.raise_()
            shown.activateWindow()

    def _edit_shortcuts(self) -> None:
        from . import shortcuts

        prefs = self.studio.prefs
        dialog = shortcuts.ShortcutsDialog(self.shortcut_defaults(), prefs.shortcut_scheme,
                                           prefs.shortcuts, self)
        if dialog.exec():
            prefs.shortcut_scheme = dialog.scheme.currentText()
            prefs.shortcuts = dict(dialog.overrides)
            prefs.save()
            self.apply_shortcuts()

    def _show_mixer(self) -> None:
        self.tabs.setCurrentWidget(self.mixer)
        self.mixer.setFocus()

    def duplicate_shortcuts(self) -> dict[str, list[str]]:
        """Keys claimed by more than one menu command. Should always be empty."""
        return {
            keys: owners
            for keys, owners in getattr(self, "_shortcut_owners", {}).items()
            if len(owners) > 1
        }

    def _warn_about_duplicate_shortcuts(self) -> None:
        for keys, owners in self.duplicate_shortcuts().items():
            # Loud, not fatal: a dead key is a defect, not a reason to refuse
            # to start a song the user wants to work on.
            print(f"shortcut {keys} is claimed by {' and '.join(owners)} "
                  f"-- it will do nothing", file=sys.stderr)

    @staticmethod
    def _describe(menu, action: QAction, text: str) -> None:
        """Explain a menu command on hover, naming its shortcut if it has one."""
        menu.setToolTipsVisible(True)
        tip = ACTION_TIPS.get(text)
        if not tip:
            return
        keys = action.shortcut().toString(QKeySequence.SequenceFormat.NativeText)
        full = f"{tip}   ({keys})" if keys else tip
        action.setToolTip(full)
        action.setStatusTip(full)

    def _scoped(self, menu, text: str, shortcut, slot) -> QAction:
        """An arrangement command whose key only fires while the arrangement
        has focus, so Delete or S pressed in the note editor stay there."""
        action = QAction(text, self.arrangement)
        action.setShortcut(shortcut)
        action.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        action.triggered.connect(lambda _checked=False: slot())
        self._register(menu, action, text)
        menu.addAction(action)
        self.arrangement.addAction(action)
        return action

    def _connect(self) -> None:
        self.transport.playPressed.connect(self._toggle_play)
        self.transport.stopPressed.connect(self._stop)
        self.transport.recordPressed.connect(self._toggle_record)
        self.transport.practicePressed.connect(self._toggle_practice)
        self.transport.punchToggled.connect(self._set_punch)
        self.transport.sectionChanged.connect(self._section_selected)
        self.transport.songRequested.connect(self._song_settings)
        self.transport.mapRequested.connect(self._toggle_keyboard_map)
        self.transport.modeChanged.connect(lambda _mode: self._refresh_light())
        self.transport.tourRequested.connect(self.show_tour)
        # First-use hints: a small bubble the first time each main feature is reached (ui/hints.py).
        from . import hints

        self.hints = hints.HintManager(self)
        self.mixer.changed.connect(lambda: hints.used("mixer"))
        self.mixer.levelsChanged.connect(lambda: hints.used("mixer"))        # a fader or pan moved
        self.fx_rack.changed.connect(lambda: hints.used("effects"))
        self.pitch_editor.changed.connect(lambda: hints.used("pitch"))
        # Opening Auto-tune is using the Pitch editor too: its bubble sat over the panel's sliders.
        autotune = getattr(self.pitch_editor, "autotune_button", None)
        if autotune is not None:
            autotune.toggled.connect(lambda on: on and hints.used("pitch"))
        self.steps_view.changed.connect(self._steps_used)

        self.arrangement.seek.connect(self.studio.seek_beat)
        self.arrangement.rangeChosen.connect(self._range_chosen)
        self.arrangement.range_bar.recordRequested.connect(self._punch_record_selection)
        self.arrangement.range_bar.loopRequested.connect(self._loop_range)
        self.transport.advancedChanged.connect(self._mode_switched)
        self.arrangement.clipSelected.connect(self._clip_selected)
        self.arrangement.clipActivated.connect(self._open_pitch_editor)
        self.arrangement.clipActivated.connect(lambda _id: self._show_clip_drawer(True))
        self.arrangement.clipSettingsRequested.connect(
            lambda clip_id: (self._clip_selected(clip_id), self._show_clip_drawer(True)))
        if hasattr(self.arrangement, "arrangeRequested"):
            self.arrangement.arrangeRequested.connect(self._arrange_melody)
        self.arrangement.sectionSelected.connect(self._section_selected)
        self.arrangement.sectionActivated.connect(self._play_section_id)
        self.arrangement.trackSelected.connect(self._track_selected)
        # The part selected while the window was being built (the song's first) was never told to the
        # studio: Practice on a just-opened song said "arm (or select) a vocal track" over a selected Lead.
        self.studio.select_track(self.arrangement.selected_track_id() or "")
        self.arrangement.changed.connect(self._refresh_light)
        self.arrangement.addPartRequested.connect(self._add_part)
        self.arrangement.startRequested.connect(self._start_card_chosen)
        self.arrangement.emptySongRequested.connect(self._empty_song)
        self.arrangement.editNotes.connect(self._show_notes_for)


        self.sections.sectionChosen.connect(self._section_selected)
        self.sections.sectionPlayed.connect(self._play_section_id)
        self.sections.sectionsChanged.connect(self._refresh_light)

        self.note_editor.changed.connect(self._refresh_light)
        self.inspector.changed.connect(self._refresh_light)
        self.inspector.openPitchEditor.connect(self._open_pitch_editor)
        self.pitch_editor.changed.connect(self._refresh_light)
        # The Pitch editor's side panel holds the same Timing and Clip controls as the Clip panel:
        # whichever is moved, the other shows it.
        self.pitch_editor.changed.connect(lambda: self.inspector.set_clip(self.inspector.clip_id))
        self.inspector.changed.connect(
            lambda: self.pitch_editor.clip_settings.set_clip(self.pitch_editor.clip_settings.clip_id))
        self.pitch_editor.seekRequested.connect(self._seek_from_editor)
        # Zooming the timeline zooms the Pitch editor's time axis to the same scale.
        self.arrangement.zoomChanged.connect(self.pitch_editor.follow_timeline_zoom)
        self.pitch_editor.playRequested.connect(lambda beat: self.studio.playback.play(beat))
        self.pitch_editor.openBeatBox.connect(self._open_beatbox)

        self.mixer.fxRequested.connect(self._show_fx)
        self.mixer.changed.connect(self._refresh_light)
        self.mixer.levelsChanged.connect(self._mixer_levels_changed)
        self.fx_rack.changed.connect(self._refresh_light)

    # ------------------------------------------------------------------
    # State
    # ------------------------------------------------------------------
    @property
    def current_section(self):
        return self.studio.project.section_by_id(self.transport.selected_section_id())

    def _start_audio(self) -> None:
        if os.environ.get("ACAPELLA_NO_AUDIO"):
            self.audio_label.setText("Audio off")
            self.audio_label.setToolTip("Audio is switched off for this run (ACAPELLA_NO_AUDIO is set).")
            self.setup_audio_badge.show()
            return
        self.audio_label.setText("Starting audio…")
        self.audio_label.setToolTip("The audio engine is starting. You can already work on the song.")
        self.studio.start_engine_then(self._open_audio)

    def _open_audio(self) -> None:
        # Already open if you pressed Play or opened Audio settings while the engine started.
        status = self.studio.audio if self.studio.audio.ready else self.studio.apply_audio_settings()
        if not status.ready:
            self.statusBar().showMessage(status.message, 8000)
        if not getattr(self.studio.prefs, "audio_configured", True):
            # First launch: walk through picking the right device and driver.
            QTimer.singleShot(300, self._first_audio_setup)

    def _first_audio_setup(self) -> None:
        from .audio_setup import AudioSetupWizard

        AudioSetupWizard(self.studio, self).exec()

    def open_sampler_editor(self, track_id: str) -> None:
        from . import hints
        from .sampler_editor import SamplerEditor

        hints.used("sampler")

        editor = self._sampler_windows.get(track_id)
        try:
            if editor is not None and editor.isVisible():
                from . import window_state

                editor.showNormal()
                window_state.keep_on_screen(editor)
                editor.raise_()
                editor.activateWindow()
                return
        except RuntimeError:
            editor = None
        editor = SamplerEditor(self.studio, track_id, self)
        editor.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self._sampler_windows[track_id] = editor
        editor.show()
        editor.raise_()
        editor.activateWindow()
        from . import window_state

        # Like a plug-in's window: its own, but always on a screen and in front, never lost.
        QTimer.singleShot(0, lambda e=editor: window_state.keep_on_screen(e))

    #: Below this window height a song with several tracks opens with the editors folded.
    SHORT_WINDOW = 820

    def _on_studio_event(self, event: str) -> None:
        """Always runs on the GUI thread, whatever thread emitted the event."""
        if event == "transport":
            self.arrangement._place_range_bar()          # out of the way while recording
        if event in ("project", "saved"):
            self._refresh_all()
            if self.studio.session is not self._shown_session:
                # Another song (New, Open, the demo): show all of it. The last song's zoom carried
                # over, so a new song could open showing two bars, or a long one a sliver.
                self._shown_session = self.studio.session
                if self.isVisible():
                    # At least eight bars across, so an empty or short song isn't blown up.
                    end = self.studio.project.end_beat()
                    bars8 = 8 * self.studio.project.score.tempo_map.beats_per_bar(0)
                    self.arrangement.zoom_to_fit(0.0, max(end, bars8))
                    # On a laptop the editors took most of the height: a song with several voices
                    # opened looking like one. Its tracks come first; the editor tabs stay one click away.
                    if (self.height() < self.SHORT_WINDOW and len(self.studio.project.tracks) > 2
                            and not self._bottom_collapsed):
                        self._toggle_bottom_fold()
        elif event == "score":
            self.arrangement.refresh()
            # The roll may now hold notes outside the rows it framed (a
            # transpose moves them further than the margin), and the pitch
            # editor is still aiming at the written notes it loaded with.
            if self.note_editor.canvas.reframe():
                self.note_editor.canvas.recompute_size()
                self.note_editor._sync_rows()
            self.note_editor.canvas.update()
            self.pitch_editor.refresh_reference()
        elif event == "clips":
            self._after_clip_edit()
        elif event == "patterns":
            # Step toggles happen constantly while editing. They need the blocks
            # redrawn and the Beat Box brought up to date -- not the rebuild of
            # every panel in the window that "project" asks for.
            self.arrangement.refresh()
            self.beatbox.refresh()
            self.steps_view.refresh()
            self.pitch_editor.refresh_beats()
        elif event == "plugin-opening":
            self._show_plugin_opening()
        elif event in ("automation", "instrument"):
            # "instrument": a sound check finished (the header's "No sound loaded").
            self._refresh_light()
        elif event == "transport" and self.studio.recording and getattr(self, "take_toast", None) is not None:
            # Recording again answers the last take's card: its Discard can do nothing now.
            self.take_toast.hide()
        elif event == "take-finished":
            # After the stop has finished unwinding, never inside it.
            QTimer.singleShot(0, self._ask_keep_take)
        elif event == "audio":
            self._update_audio_label()
        elif event in ("render-started", "render-finished", "warning"):
            # No invalidate_peaks here: the peaks come from the raw take file
            # sliced by the clip's source window (Renderer.clip_source), which a
            # render cannot change, and the cache key already holds that window
            # so a trim invalidates itself. A render finishes 0.18 s after every
            # edit, so clearing the whole cache here cost +103 ms on the next
            # arrangement paint after a fader move, a note edit or a knob. A new
            # take still invalidates: it emits "project", and rebuild() does it.
            self._update_render_label()

    def _refresh_all(self) -> None:
        self._update_title()
        self.arrangement.rebuild()
        # A track added or removed: re-fit the arrangement to its lanes (unless the user set the split).
        count = len(self.studio.project.tracks)
        if count != getattr(self, "_fitted_tracks", count) and self._split_applied:
            QTimer.singleShot(0, self._apply_default_split)
        self._fitted_tracks = count
        self.transport.refresh()
        self.note_editor.refresh()
        self.beatbox.refresh()
        self.steps_view.refresh()
        self.sections.refresh()
        # refresh(), not rebuild(): it rebuilds by itself when the set of
        # channels changed and re-reads the values in place when it has not.
        # "project" comes from 23 places -- every undo, redo, section edit,
        # rename and Ctrl+S -- and destroying and rebuilding twelve channel
        # strips cost 133.9 ms of frozen window each time, against 0.7 ms here.
        self.mixer.refresh()
        # After New song or Open, the remembered FX target belonged to the
        # project just closed, so the rack's title named a part that was gone
        # and every editing path returned silently on a None chain.
        self.fx_rack.revalidate()
        self.fx_rack.refresh()
        # Panels that show one clip read it again: after an undo the inspector
        # otherwise kept showing the value that had just been undone.
        self.inspector.set_clip(self.inspector.clip_id)
        if self.pitch_editor.clip_id:
            self.pitch_editor.load(self.pitch_editor.clip_id)
        self._update_audio_label()
        # The selected track's type changed (singing / vocal percussion): the editor switch follows it.
        from ..core.model import track_type

        selected = self.arrangement.selected_track_id()
        track = self.studio.project.track_by_id(selected) if selected else None
        if track is not None and getattr(self, "_shown_type", None) not in (None, (selected, track_type(track))):
            self._apply_tab_visibility(selected)
        self._follow_selected_section()
        self._update_actions()
        self._report_recovery()
        self._shown_track_names = tuple((t.id, t.name) for t in self.studio.project.tracks)

    def _refresh_light(self) -> None:
        self.arrangement.refresh()
        self.sections.refresh()
        self.mixer.refresh()
        # The transport's SOURCE slider reads the average blend across the
        # parts, which one strip's blend slider changes -- and that is the one
        # path that emits no "project", so the slider sat at a value that was
        # never true and then wrote it to every part. 0.24 ms.
        self.transport.refresh()
        self._update_title()
        self._update_actions()
        # A track renamed in its header (or recoloured, retyped) emits no "project": the Notes editor's
        # track box and the effects chain's title kept the old name until something else rebuilt them.
        names = tuple((t.id, t.name) for t in self.studio.project.tracks)
        if names != getattr(self, "_shown_track_names", names):
            self.note_editor.refresh()
            self.fx_rack.refresh()
        self._shown_track_names = names

    def _mixer_levels_changed(self) -> None:
        """A fader, pan or blend notch: nothing to rebuild.

        The full _refresh_light ran the arrangement, the workflow board, the
        section list, every channel strip and the takes table for each notch of
        a drag -- 12-18 ms each on a 12-part song, so the fader could not keep
        up with the mouse. None of those show a fader value. The strip has
        already moved its own readout; the transport's SOURCE slider and the
        title's unsaved mark are all that follow from here -- and the track headers' own volume and pan,
        which showed the old value until the next full refresh.
        """
        for header in self.arrangement.headers.headers.values():
            header.sync_levels()
        self.transport.refresh()
        self._update_title()

    def _update_title(self) -> None:
        """ "Harmony Road* - Acapella Studio": the song's name, and * while it has changes not yet saved.

        Also called from the window's timer, because a note, clip or pattern edit sends no event
        that reaches here, and an undo back to the saved state clears the mark without one."""
        title = (f"{self.studio.project.name or 'Untitled Song'}"
                 f"{'*' if self.studio.session.dirty else ''} - Acapella Studio")
        if title != self.windowTitle():
            self.setWindowTitle(title)

    def _follow_selected_section(self) -> None:
        """Keep every view on the section the transport is showing.

        Deleting the selected section drops its id from the transport's combo,
        which silently lands on another one -- but the arrangement highlight,
        the Takes panel's filter, ``studio.focus_range`` and the engine's loop
        range all kept the dead id, so the Takes tab went empty and stayed
        empty and the renderer went on focusing a span that was no longer a
        section.
        """
        selected = self.transport.selected_section_id()
        if not selected:
            first = self.studio.project.ordered_sections()
            if first:
                self._section_selected(first[0].id)
            return
        if self.arrangement.lanes.selected_section != selected:
            self._section_selected(selected)

    def _update_actions(self) -> None:
        """Grey what cannot do anything, so nothing fails in silence."""
        session = self.studio.session
        self._undo_action.setEnabled(session.can_undo)
        self._redo_action.setEnabled(session.can_redo)
        # Say what will be taken back ("Undo Resize track"), as every DAW does; a bare "Undo" left people
        # guessing whether it would undo the step they meant.
        try:
            done, ahead = session.history()
        except Exception:  # noqa: BLE001 - a label must never break the menu
            done, ahead = [], []

        from .undo_history import human

        def named(verb: str, steps: list[str]) -> str:
            name = human(steps[0]) if steps else "Edit"
            if name.lower() == "edit":
                return f"&{verb}"
            name = name.replace("&", "&&")
            return f"&{verb} {name[:1].lower() + name[1:]}"

        self._undo_action.setText(named("Undo", list(reversed(done))))
        self._redo_action.setText(named("Redo", ahead))
        has_part = bool(self.arrangement.selected_track_id())
        for action in self._part_actions:
            action.setEnabled(has_part)
        has_section = self.current_section is not None
        for action in self._section_actions:
            action.setEnabled(has_section)

    def _report_recovery(self) -> None:
        """Say so when a damaged song was opened from a backup.

        Session.open falls back to the newest readable backup, which looks
        exactly like opening the wrong project -- and the next edit plus an
        autosave makes that older state permanent. Somebody has to say the
        word "backup".
        """
        notice = self.studio.session.recovery_notice
        if not notice or notice == self._recovery_shown:
            return
        self._recovery_shown = notice
        self.statusBar().showMessage(notice, 30000)
        QTimer.singleShot(0, self._show_recovery)

    def _show_recovery(self) -> None:
        if self._recovery_shown:
            QMessageBox.warning(self, "Opened from a backup", self._recovery_shown)

    def _show_plugin_opening(self) -> None:
        """A chip in the status bar while a plug-in window is on its way (a plug-in's
        first load can take a few seconds), instead of a frozen window."""
        names = list(dict.fromkeys(self.studio.plugin_opening.values()))
        chip = getattr(self, "_plugin_chip", None)
        if chip is None:
            from PySide6.QtWidgets import QLabel

            chip = QLabel()
            chip.setObjectName("pluginOpeningChip")
            chip.setStyleSheet(f"QLabel {{ background: {theme.ACCENT_DIM}; color: {theme.TEXT}; "
                               f"border-radius: 9px; padding: 1px 10px; }}")
            chip.setToolTip("A plug-in window is opening. Acapella Studio keeps working meanwhile.")
            self.statusBar().addPermanentWidget(chip)
            self._plugin_chip = chip
        chip.setText(("⏳  Opening " + ", ".join(names) + "…") if names else "")
        chip.setVisible(bool(names))

    def _report_startup_messages(self) -> None:
        """Whatever went wrong before the window existed, said at last."""
        said, self._startup_messages = self._startup_messages, []
        if said:
            QMessageBox.critical(self, "Could not open that song", "\n".join(said))

    def _update_audio_label(self) -> None:
        status = self.studio.audio
        realtime = bool(getattr(self.studio, "realtime", False))
        if status.ready:
            text = "Real-time engine" if realtime else "Audio on"
            role = "badge-warn" if status.warning else "badge"
        else:
            text, role = "Audio off", "badge-bad"
        self.audio_label.setText(text)
        self.audio_label.setProperty("role", role)
        self.audio_label.setStyleSheet("")          # re-polish for the new role
        # A temporary status message would sit on top of this label, so the
        # warning lives in the tooltip and the dialog instead.
        self.audio_label.setToolTip(
            (status.warning + "\n\n" if status.warning else "") + status.message
            + "\n\nWhether the audio interface is running, and at what settings. "
            "Change them in Audio > Audio settings (Ctrl+,)."
        )
        self.rate_badge.setVisible(status.ready)
        self.buffer_badge.setVisible(status.ready)
        self.setup_audio_badge.setVisible(not status.ready)
        if status.ready:
            self.rate_badge.setText(f"{status.sample_rate / 1000:g} kHz")
            ms = 1000.0 * status.block_size / max(1, status.sample_rate)
            self.buffer_badge.setText(f"{status.block_size} \u00b7 {ms:.1f} ms")
        if realtime and status.ready:
            self._cpu_timer.start()
            self._update_cpu_badge()
        else:
            self._cpu_timer.stop()
            self.cpu_badge.hide()

    def _update_cpu_badge(self) -> None:
        cpu = getattr(getattr(self.studio, "engine", None), "cpu", None)
        if cpu is None:
            self.cpu_badge.hide()
            return
        pct = float(cpu) * 100 if float(cpu) <= 1.5 else float(cpu)
        self.cpu_badge.setText(f"CPU {pct:.0f}%")
        role = "badge-warn" if pct >= 75 else "badge"
        if self.cpu_badge.property("role") != role:
            self.cpu_badge.setProperty("role", role)
            self.cpu_badge.setStyleSheet("")
        if self.statusBar().currentMessage() and not self.cpu_badge.isVisible():
            # The status bar hides its badges while it shows a message and brings
            # them back afterwards. Showing this one every second put it on top of
            # the message, so "Write notes in the Notes tab..." read "otes in the...".
            return
        self.cpu_badge.show()

    def _update_render_label(self) -> None:
        state = self.studio.render_state
        if state.running:
            self.render_bar.show()
            self.render_bar.setValue(int(state.progress * 100))
            # A warning outlives the render that started, so it is shown beside
            # the progress message rather than hidden behind it for 0.2 s.
            warnings = state.warnings
            self.render_label.setText(
                f"{warnings[0]}  ·  {state.message}" if warnings else state.message
            )
            self.render_label.setStyleSheet(
                f"color:{theme.WARN};" if warnings else f"color:{theme.TEXT_DIM};"
            )
        else:
            self.render_bar.hide()
            warnings = state.warnings
            self.render_label.setText(warnings[0] if warnings else "")
            self.render_label.setStyleSheet(
                f"color:{theme.WARN};" if warnings else f"color:{theme.TEXT_DIM};"
            )

    def _tick(self) -> None:
        self.studio.playback.tick()
        if getattr(self, "undo_history", None) is not None:
            self.undo_history.refresh_if_changed()
        # One box at a time. The box runs its own event loop, in which this timer
        # keeps firing: showing each message as it came stacked modal boxes on top
        # of each other while the device was failing repeatedly.
        waiting = getattr(self, "_audio_notices", [])
        waiting.extend(self.studio.service())
        self._audio_notices = waiting
        if waiting and not getattr(self, "_audio_notice_open", False):
            self._audio_notice_open = True
            try:
                text, self._audio_notices = "\n\n".join(dict.fromkeys(waiting)), []
                QMessageBox.warning(self, "Audio", text)
            finally:
                self._audio_notice_open = False
        # Things the app has to say that the renderer did not produce: a take
        # recorded off an input that was not there, an autosave that failed.
        # Nothing read them, so the next background render -- 0.2 s later --
        # replaced the list with its own and the message was never seen.
        said = self.studio.take_messages()
        if said:
            self.statusBar().showMessage(" · ".join(said), 12000)
            self._update_render_label()
        beat = self.studio.position_beat
        follow = self.studio.playback.follow and self.studio.engine.state is not TransportState.STOPPED
        self.arrangement.set_playhead(beat, follow=follow)
        self.transport.update_position(beat)
        if self.studio.listening or self.studio.practice_mode or getattr(self, "practice_layer", None):
            self._practice_layer().sync()
        action = getattr(self, "_exit_practice_action", None)
        if action is not None and action.isEnabled() != bool(self.studio.practice_mode):
            action.setEnabled(bool(self.studio.practice_mode))
        bar = getattr(self.arrangement, "pattern_bar", None)
        if bar is not None and hasattr(bar, "update_banner"):
            bar.update_banner(self.current_section)
        self.transport.update_meters()
        self.arrangement.update_meters()
        # A take starting or ending: its lane ("Take 4") appears under the track at once, or goes.
        self.arrangement.sync_recording()
        if self.studio.recording:
            # Just the lane the take is growing in: a whole-canvas update here
            # repaints every clip's waveform in the song, 18.5 ms against this
            # timer's 33 ms, while the callback needs the GIL every 1.33 ms.
            self.arrangement.lanes.update_recording()
        # Both editors follow even while hidden, so switching to one shows where play is.
        self.note_editor.set_playhead(beat)
        self.pitch_editor.set_playhead(beat)
        if self._mixer_showing() and not self._bottom_collapsed:
            self.mixer.update_meters()

        if self.studio.autosave_if_due():
            self.statusBar().showMessage("Autosaved", 1500)
        self._update_title()

        xruns = self.studio.engine.xruns
        self.xrun_label.setText(f"{xruns} dropout{'s' if xruns != 1 else ''}" if xruns else "")
        self.xrun_label.setStyleSheet(f"color:{theme.WARN if xruns else theme.TEXT_DIM};")

    # ------------------------------------------------------------------
    # Selection
    # ------------------------------------------------------------------
    def _section_selected(self, section_id: str) -> None:
        self.transport.set_selected_section(section_id)
        self.arrangement.set_selected_section(section_id)
        self.sections.set_current(section_id)
        section = self.studio.project.section_by_id(section_id)
        self.studio.set_focus_range(
            section.start_beat if section else None,
            section.end_beat if section else None,
        )
        if section is not None and getattr(self.studio.playback, "loop_range", None) is None:
            # Not over a loop the user drew on the ruler: the ruler would go on
            # showing their brace while the engine looped the whole section.
            self.studio.engine.set_loop(
                self.studio.beat_to_frame(section.start_beat),
                self.studio.beat_to_frame(section.end_beat),
                self.studio.project.settings.loop_enabled,
            )

    #: Tabs that only mean something for some kinds of part.
    def _tabs_for(self, kind: str) -> dict:
        """kind: a track type (core/model.track_type) -- "singing", "percussion" or "instrument".
        Singing: Notes and Pitch. Vocal percussion: Beat Box and Steps. Instrument: Notes."""
        kind = {"voice": "singing", "beat": "percussion"}.get(kind, kind)
        return {
            self.note_editor: kind in ("singing", "instrument"),
            self.pitch_editor: kind == "singing",
            self.beatbox: kind == "percussion",
            self.steps_view: kind == "percussion",
        }

    def _apply_tab_visibility(self, track_id: str) -> None:
        """Show only the tabs the selected part uses: no Beat Box for an instrument,
        no Pitch or Takes for a track that is never sung. Opening a pattern or a
        clip still brings its editor up (see _reveal_tab)."""
        from ..core.model import track_type

        track = self.studio.project.track_by_id(track_id) if track_id else None
        kind = track_type(track) if track is not None else "singing"
        self._shown_type = (track_id, kind)
        current = self.tabs.currentWidget()
        mixing = self._mixer_showing() if hasattr(self, "mixer_pane") else False
        for widget, show in self._tabs_for(kind).items():
            self.tabs.set_widget_visible(widget, show)
        self._sync_divider()
        fallback = {"instrument": self.note_editor, "percussion": self.beatbox}.get(kind, self.note_editor)
        if mixing:
            # The Mixer stays the Mixer; the Editor's page is ready for when you switch back.
            if not self.editor.available(self.editor.focus or self.note_editor):
                self.editor.show_page(fallback)
        elif current is not None and not self.tabs.widget_visible(current) and current is not self.fx_rack:
            self.tabs.setCurrentWidget(fallback)
        elif self.tabs.pane_of(current) is self.editor and current is not self.steps_view:
            # The Editor follows the selection: a percussion track's patterns, an instrument's notes.
            page = {"instrument": self.note_editor, "percussion": self.beatbox}.get(kind)
            if page is not None and current is not page:
                self.editor.show_page(page)

    def _reveal_tab(self, widget) -> None:
        self._expand_bottom()
        if self.tabs.pane_of(widget) is None:
            index = self.tabs.indexOf(widget)
            if index >= 0:
                self.tabs.setTabVisible(index, True)
        self.tabs.setCurrentWidget(widget)

    # -- the bottom zone: fold away (Esc), bring back, Editor <-> Mixer (Tab) -------------------
    def _collapse_bottom(self) -> None:
        """Esc in the bottom section (or its chevron): fold it down to the divider bar and give Arrange
        the room. The bar stays, with the Editor / Mixer switch on it."""
        if self._bottom_collapsed:
            return
        if self.splitter.sizes()[-1] >= self.BOTTOM_FOLD_AT:
            self._bottom_sizes = self.splitter.sizes()
        self._bottom_collapsed = True
        total = sum(self._bottom_sizes)
        if total > 0:
            self._placing_split = True
            self.splitter.setSizes([total, 0])
            self._placing_split = False
        self._sync_divider()
        self.arrangement.setFocus()

    def _expand_bottom(self) -> None:
        if not self._bottom_collapsed:
            return
        self._bottom_collapsed = False
        sizes = self._bottom_sizes
        total = sum(self.splitter.sizes())
        if not (sizes and len(sizes) == 2 and sizes[1] >= self.BOTTOM_FOLD_AT):
            sizes = [total - total * 2 // 5, total * 2 // 5]       # never remembered: two fifths
        self._placing_split = True
        self.splitter.setSizes(sizes)
        self._placing_split = False
        self._sync_divider()

    def _toggle_mixer(self) -> None:
        """Tab: the bottom section between the Editor and the Mixer."""
        self._expand_bottom()
        if self._mixer_showing():
            self.tabs.setCurrentWidget(self.editor.focus or self.note_editor)
        else:
            self.tabs.setCurrentWidget(self.mixer)

    def _show_clip_drawer(self, open_: bool) -> None:
        """A clip's settings: the Pitch editor on it, with its Tools drawer open."""
        if open_ and self.inspector_dock.isHidden():
            self.inspector_dock.show()

    def _track_selected(self, track_id: str) -> None:
        self.studio.select_track(track_id)              # the MIDI keyboard follows it
        self._apply_tab_visibility(track_id)
        self.note_editor.show_track(track_id)
        self._pitch_follow_track(track_id)
        # The device chain under the Editor is the selected track's.
        if track_id and (self.fx_rack.target_kind, self.fx_rack.target_id) != ("track", track_id):
            self.fx_rack.set_target("track", track_id)

    def _pitch_clip_for(self, track_id: str) -> str:
        """The clip the Pitch editor shows for a track: the selected clip if it is on that track,
        else the one under the playhead, else its first; "" when the track has no audio. Pitch only
        ever shows the selected track's own singing -- it used to keep the last clip opened (or load
        the selected clip of another track), so a track with no recording showed someone else's."""
        project = self.studio.project
        if not track_id:
            return ""
        chosen = project.clip_by_id(self.arrangement.selected_clip_id() or "")
        if chosen is not None and chosen.track_id == track_id:
            return chosen.id
        clips = sorted((c for c in project.clips if c.track_id == track_id),
                       key=lambda c: c.start_beat)
        if not clips:
            return ""
        try:
            beat = float(self.studio.playback.position)
        except Exception:  # noqa: BLE001
            beat = 0.0
        for clip in clips:
            if clip.start_beat <= beat < project.clip_end_beat(clip):
                return clip.id
        return clips[0].id

    def _pitch_follow_track(self, track_id: str) -> None:
        """Keep the Pitch editor on the selected track (see _pitch_clip_for)."""
        editor = self.pitch_editor
        loaded = self.studio.project.clip_by_id(editor.clip_id) if editor.clip_id else None
        if loaded is not None and loaded.track_id == track_id:
            return
        clip_id = self._pitch_clip_for(track_id)
        if clip_id and not editor.isVisible():
            # Not on screen: only let go of the other track's take; opening the tab loads this
            # one (_tab_changed), so clicking through tracks does not analyse every take.
            if loaded is not None:
                editor.load("")
            return
        if clip_id:
            editor.load(clip_id)
            return
        track = self.studio.project.track_by_id(track_id) if track_id else None
        editor.load("", empty_text=(
            f"“{track.name}” has no recording yet. Record a take on it (press R) or drag a "
            f"recording onto it, and its pitch shows here." if track is not None else ""))

    def _clip_selected(self, clip_id: str) -> None:
        self.inspector.set_clip(clip_id)
        # On demand: double-click a clip, right-click > Clip settings..., or View > Clip panel. It used
        # to slide in on every selection -- picking a take opened 25 sliders of Retune speed and
        # Formant shift beside a beginner's song. Once open it follows the selection.
        if not (clip_id and self.studio.project.clip_by_id(clip_id) is not None):
            self._show_clip_drawer(False)
        clip = self.studio.project.clip_by_id(clip_id)
        if clip is not None:
            self.arrangement.lanes.selected_clip = clip_id
            self.arrangement.lanes.update()
            track = self.studio.project.track_by_id(clip.track_id)
            editing = self.tabs.pane_of(self.tabs.currentWidget()) is self.editor
            if editing and getattr(track, "kind", "voice") == "voice" and self.tabs.currentWidget() \
                    is not self.fx_rack:
                self.editor.show_page(self.pitch_editor)
            if self.tabs.currentWidget() is self.pitch_editor:
                self.pitch_editor.load(clip_id)

    def _open_pitch_editor(self, clip_id: str) -> None:
        if not clip_id:
            return
        self._reveal_tab(self.pitch_editor)
        self.pitch_editor.load(clip_id)

    def _show_notes(self) -> None:
        track_id = self.arrangement.selected_track_id()
        if track_id:
            self.note_editor.show_track(track_id)
        self.tabs.setCurrentWidget(self.note_editor)
        # Opening a track's notes shows all of them, even when that part was already loaded.
        self.note_editor.request_fit()

    # ------------------------------------------------------------------
    # Parts and sections
    # ------------------------------------------------------------------
    def _add_instrument_part(self) -> None:
        """A track that plays notes through the built-in synth or a VST3 instrument."""
        from .instrument_picker import InstrumentPicker

        picker = InstrumentPicker(self.studio, None, self)
        if picker.exec() and picker.track_id:
            self._refresh_all()
            self.arrangement.reveal_track(picker.track_id)
            track = self.studio.project.track_by_id(picker.track_id)
            self._show_notes()
            self.statusBar().showMessage(
                f"{track.name if track else 'Instrument'} added. Click in the Notes grid to write notes.", 8000)

    def import_audio_files(self, paths=None, track_id: str = "", beat: float | None = None) -> list[str]:
        """WAVs onto a track (dropped on a lane, or Tracks > Import audio files...)."""
        from .audio_import import import_audio_files

        return import_audio_files(self, paths, track_id, beat)

    def _add_part(self) -> None:
        """Add a track: first, what kind -- vocal, instrument or beat."""
        from .add_track import AddTrackDialog

        dialog = AddTrackDialog(self)
        if not dialog.exec():
            return
        if dialog.kind == "instrument":
            self._add_instrument_part()
            return
        if dialog.kind == "beat":
            track = self.studio.add_beat_track("Vocal percussion")
            self._refresh_all()
            self.arrangement.reveal_track(track.id)
            self._open_beatbox("")
            self.statusBar().showMessage("Vocal percussion track added: beatbox into it (●), or make a "
                                         "pattern in Beat Box or Steps and click its lane.", 9000)
            return
        # No second box asking for a name: the track gets the suggested one and its name opens for
        # typing in place, so Enter (or a click elsewhere) keeps it and typing renames it.
        track = self.studio.add_track(f"Vocal {len(self.studio.project.tracks) + 1}")
        self._refresh_all()
        self.arrangement.reveal_track(track.id)
        self._show_notes()
        header = self.arrangement.headers.headers.get(track.id)
        if header is not None:
            from PySide6.QtCore import QTimer

            QTimer.singleShot(0, header.begin_rename)
        self.statusBar().showMessage(f"{track.name} added: type a name, or press ● to record.", 9000)

    def _duplicate_part(self) -> None:
        track_id = self.arrangement.selected_track_id()
        if track_id and self.studio.duplicate_track(track_id):
            self._refresh_all()

    def _move_part(self, delta: int) -> None:
        track_id = self.arrangement.selected_track_id()
        if track_id and self.studio.move_track(track_id, delta):
            self.arrangement._select_track(track_id)

    def _toggle_takes(self) -> None:
        track = self.studio.project.track_by_id(self.arrangement.selected_track_id())
        if track is not None:
            self.studio.set_show_takes(track.id, not track.show_takes)

    def _song_start(self) -> None:
        if SongStartDialog(self.studio, self).exec():
            self._refresh_all()

    def _song_settings(self) -> None:
        dialog = SongSettingsDialog(self.studio, self)
        if dialog.exec():
            self._refresh_all()

    def _after_clip_edit(self) -> None:
        """Clips were moved, cut, comped or deleted: bring every view along."""
        self._refresh_light()
        self.inspector.set_clip(self.inspector.clip_id)
        editor = self.pitch_editor
        # Drop deleted clips from the selection first, or the editor would be
        # handed the very clip that just went.
        self.arrangement.lanes.selected_ids()
        if editor.clip_id and self.studio.project.clip_by_id(editor.clip_id) is None:
            editor.load(self.arrangement.selected_clip_id())
        elif editor.clip_id and self.tabs.currentWidget() is editor:
            editor.load(editor.clip_id)

    def _delete_part(self) -> None:
        track_id = self.arrangement.selected_track_id()
        header = self.arrangement.headers.headers.get(track_id)
        if header is not None:
            header._delete()
            self._refresh_all()

    def _show_notes_for(self, track_id: str) -> None:
        self.arrangement._select_track(track_id)
        self._show_notes()

    def _add_section(self) -> None:
        current = self.transport.selected_section_id()
        section = self.studio.add_section(current or None)
        self._refresh_all()
        if section is not None:
            self._section_selected(section.id)
        else:
            self.statusBar().showMessage("Can't add a section: the chosen one is too short to share.", 6000)

    def _split_section(self) -> None:
        section = self.current_section
        if section is None:
            return
        if self.studio.split_section(section.id, self.studio.position_beat):
            self._refresh_all()
        else:
            why = getattr(self.studio, "last_split_problem", "") or "there is no room for a cut there"
            self.statusBar().showMessage(f"Can't split: {why}.", 6000)

    def _merge_section(self) -> None:
        section = self.current_section
        if section is not None and self.studio.merge_section(section.id):
            self._refresh_all()

    def _rename_section(self) -> None:
        section = self.current_section
        if section is None:
            return
        from PySide6.QtWidgets import QInputDialog

        name, ok = QInputDialog.getText(
            self, "Rename section", "Name:", text=section.name
        )
        if ok and self.studio.rename_section(section.id, name):
            self._refresh_all()
            self._section_selected(section.id)

    def _delete_section(self) -> None:
        section = self.current_section
        if section is None:
            return
        answer = QMessageBox.question(
            self, "Delete section",
            f"Delete '{section.name}'? Its span is given to the section beside it.",
        )
        if answer == QMessageBox.StandardButton.Yes and self.studio.delete_section(section.id):
            self._refresh_all()

    def _show_fx(self, kind: str, target_id: str) -> None:
        self._fx_chosen = True             # a mixer FX button picked this target: opening the tab keeps it
        self.fx_rack.set_target(kind, target_id)
        self.tabs.setCurrentWidget(self.fx_rack)

    _fx_chosen = False
    assistant_dock = None

    def _tab_changed(self, _index: int) -> None:
        """The tab you open shows what you selected. Pitch and Effects used to load only if they were
        already open when you clicked: click the lead's clip, open Pitch, and it said "Select a clip"; open
        Effects and you were still on the master bus while thinking you were EQing the lead."""
        current = self.tabs.currentWidget()
        if current is self.pitch_editor:
            track_id = self.arrangement.selected_track_id()
            if track_id:
                clip_id = self._pitch_clip_for(track_id)
                if clip_id and clip_id != self.pitch_editor.clip_id:
                    self.pitch_editor.load(clip_id)
                elif not clip_id:
                    self._pitch_follow_track(track_id)
            else:
                clip_id = self.arrangement.selected_clip_id()
                if clip_id and clip_id != self.pitch_editor.clip_id:
                    self.pitch_editor.load(clip_id)
        elif current is self.fx_rack or self.tabs.pane_of(current) is self.editor:
            # The chain under the Editor is the selected track's, from the first time it shows.
            track_id = self.arrangement.selected_track_id()
            if not self._fx_chosen and track_id and (self.fx_rack.target_kind, self.fx_rack.target_id) !=                     ("track", track_id):
                self.fx_rack.set_target("track", track_id)
        self._fx_chosen = False
        self._bottom_mode_changed()
        self._sync_divider()

    #: Each half of the bottom section keeps its own height: the Mixer needs its strips and the effects
    #: chain under them, the Editor less. bottom height by mode, once known.
    _mode_heights: dict = {}
    _bottom_mode = "editor"
    #: The most of the window the Mixer takes by itself when it first opens.
    MIXER_MAX_SHARE = 0.7

    def _bottom_mode_changed(self) -> None:
        mode = "mixer" if self._mixer_showing() else "editor"
        before = self._bottom_mode
        if mode == before:
            return
        self._bottom_mode = mode
        if self._bottom_collapsed or not self.splitter.isVisible():
            return
        sizes = self.splitter.sizes()
        total = sum(sizes)
        if total <= 0 or len(sizes) != 2:
            return
        heights = self._mode_heights = dict(self._mode_heights)
        heights[before] = sizes[1]
        want = heights.get(mode)
        if want is None:
            if mode == "mixer":
                strips = self.mixer.sizeHint().height()
                want = strips
                if not self.mixer_pane.chain.isHidden():
                    want += self.mixer_pane.chain_height() + self.mixer_pane.split.handleWidth()
                want = min(want, int(total * self.MIXER_MAX_SHARE))
            else:
                want = sizes[1]
            want = max(want, sizes[1])
        want = max(80, min(want, total - 120))
        if want == sizes[1]:
            return
        self._placing_split = True
        self.splitter.setSizes([total - want, want])
        self._placing_split = False
        if mode == "mixer" and not self.mixer_pane.chain.isHidden():
            split = self.mixer_pane.split
            inner = sum(split.sizes()) or split.height()
            # The strips whole first (their faders are the point), the chain the rest -- never under the
            # least that shows its devices whole.
            strips = self.mixer.sizeHint().height()
            chain = max(self.mixer_pane.chain_floor(), min(self.mixer_pane.chain_height(), inner - strips))
            QTimer.singleShot(0, lambda: split.setSizes([max(0, sum(split.sizes()) - chain), chain]))

    def _workflow_cell(self, section_id: str, track_id: str) -> None:
        # Rehearse a part in a section: get ready to sing it. Armed, looping,
        # playhead at the start -- Space rehearses, R records.
        if self.studio.rehearse(section_id, track_id):
            self.transport.refresh()
            self.arrangement.refresh()
            track = self.studio.project.track_by_id(track_id)
            section = self.studio.project.section_by_id(section_id)
            if track is not None and section is not None:
                self.statusBar().showMessage(
                    f"Rehearsing {track.name} in {section.name} — Space to play, "
                    f"R to record", 6000,
                )
        self._section_selected(section_id)
        self.arrangement._select_track(track_id)
        section = self.studio.project.section_by_id(section_id)
        if section is not None:
            self.studio.seek_beat(section.start_beat)
            self.arrangement.scroll_to_beat(section.start_beat)
        clip = next(
            (c for c in self.studio.project.clips
             if c.track_id == track_id and c.section_id == section_id and not c.mute),
            None,
        )
        if clip is not None:
            self._clip_selected(clip.id)

    def _step(self, delta: int) -> None:
        sections = self.studio.project.ordered_sections()
        if not sections:
            return
        current = self.transport.selected_section_id()
        index = next((i for i, s in enumerate(sections) if s.id == current), 0)
        section = sections[max(0, min(len(sections) - 1, index + delta))]
        self._section_selected(section.id)
        self.studio.seek_beat(section.start_beat)
        self.arrangement.scroll_to_beat(section.start_beat)

    def _zoom_section(self) -> None:
        section = self.current_section
        if section is not None:
            self.arrangement.zoom_to_fit(section.start_beat, section.end_beat)

    # ------------------------------------------------------------------
    # Transport
    # ------------------------------------------------------------------
    def _toggle_play(self, from_beat: float | None = None) -> None:
        """Play obeys the Song / Loop switch, as FL Studio's does -- from the playhead in
        both (Loop starts at the loop's start only when the playhead is outside it). A
        pattern open in the Notes tab plays itself; a dialog's sound plays itself."""
        playback = self.studio.playback
        if playback.playing:
            playback.stop()
            return
        if self.tabs.currentWidget() is self.note_editor and self.note_editor.canvas.pattern is not None:
            self.note_editor.play_pattern()
            return
        if self.tabs.currentWidget() is self.beatbox and self.beatbox.current_pattern_id():
            self.beatbox.play_pattern()
            return
        if self.tabs.currentWidget() is self.steps_view and self.steps_view.current_rack_id():
            self.steps_view.toggle_play()
            return
        if not getattr(self.studio.audio, "ready", False):
            # Play used to do nothing at all with no output open: no sound, no playhead, no word.
            self._say_no_audio()
            return
        section = self.current_section
        if (self.studio.project.settings.play_mode == "loop" and section is not None
                and playback.loop_range is None):
            engine = self.studio.engine
            engine.set_loop(self.studio.beat_to_frame(section.start_beat),
                            self.studio.beat_to_frame(section.end_beat), True)
        playback.play(from_beat)

    def _say_no_audio(self) -> None:
        """Play or Record with no sound device open: say so, and point at Set up audio."""
        self.statusBar().showMessage(
            "No sound yet: Acapella Studio has no headphones or speakers to play to. Click Set up audio "
            "(bottom right) to choose them.", 8000)
        badge = getattr(self, "setup_audio_badge", None)
        if badge is not None and badge.isVisible():
            from PySide6.QtCore import QTimer

            badge.setStyleSheet(f"QPushButton{{border:2px solid {theme.WARM};}}")
            QTimer.singleShot(2500, lambda: badge.setStyleSheet(""))

    def _play_from_mouse(self) -> None:
        """Shift+Space: play from the spot under the mouse (the timeline, the notes)."""
        from PySide6.QtGui import QCursor

        beat = None
        for canvas, to_beat in ((self.arrangement.lanes, self.arrangement.lanes.beat_at),
                                (self.arrangement.ruler, self.arrangement.ruler.beat_at),
                                (self.note_editor.canvas, self.note_editor.canvas.beat_at)):
            if canvas.isVisible():
                local = canvas.mapFromGlobal(QCursor.pos())
                if canvas.rect().contains(local):
                    beat = to_beat(local.x())
                    if canvas is self.note_editor.canvas and canvas.pattern is not None:
                        self.note_editor.play_pattern(beat)
                        return
                    break
        if beat is None:
            self.statusBar().showMessage("Point at the timeline or the notes, then Shift+Space", 4000)
            return
        self.studio.playback.stop()
        self.studio.playback.play(beat)

    def _loop_selection(self) -> None:
        """Ctrl+Shift+L: loop what is selected -- a stretch dragged out, notes in the Notes tab, clips on
        the timeline, else the current section. Loop mode then repeats exactly that."""
        if self.arrangement.time_range is not None:
            self._loop_range()
            return
        span = None
        editor = self.note_editor
        if self.tabs.currentWidget() is editor and editor.canvas.selected and editor.canvas.part is not None:
            chosen = [n for n in editor.canvas.part.notes if n.id in editor.canvas.selected]
            if chosen and editor.canvas.pattern is None:
                span = (min(n.start_beat for n in chosen), max(n.end_beat for n in chosen))
        if span is None:
            ids = self.arrangement.lanes.selected_ids() if hasattr(self.arrangement.lanes, "selected_ids") else []
            clips = [c for c in self.studio.project.clips if c.id in set(ids)]
            if clips:
                span = (min(c.start_beat for c in clips),
                        max(self.studio.project.clip_end_beat(c) for c in clips))
        if span is None and self.current_section is not None:
            span = (self.current_section.start_beat, self.current_section.end_beat)
        if span is None:
            self.statusBar().showMessage("Select notes, clips or a section to loop", 4000)
            return
        tm = self.studio.project.score.tempo_map
        bar = tm.beats_per_bar(0)
        a, b = span
        a = int(a // bar) * bar                         # whole bars, as a loop should be
        b = max(a + bar, -(-b // bar) * bar)
        self.studio.playback.loop(a, b)
        self.transport._sync_mode() if hasattr(self.transport, "_sync_mode") else None
        self.statusBar().showMessage(
            f"Looping bars {tm.beat_to_bar(a)[0] + 1}-{tm.beat_to_bar(b)[0]}: Space plays it", 5000)

    def _seek_from_editor(self, beat: float) -> None:
        """A seek or scrub from the Pitch tab moves the timeline with it."""
        self.studio.seek_beat(beat)
        self.arrangement.set_playhead(beat, follow=True)

    def _set_bar_origin_here(self) -> None:
        """Song > Bar 1 starts at the playhead (Ctrl+Shift+1): a bar line where the playhead is.

        Nothing is ever before bar 1, so the bar lines stay and the song moves to meet them. The old
        message said the opposite ("the bar lines moved, the music did not") while every clip visibly
        slid right; and the playhead, read off the audio clock (23.99998...), put every note a hair off
        the grid."""
        studio = self.studio
        beat = round(studio.position_beat * 960) / 960
        if not studio.set_bar_origin(beat):
            self.statusBar().showMessage("The playhead is already on a bar line: nothing to move.", 5000)
            return
        shift = float(getattr(studio, "last_song_shift", 0.0) or 0.0)
        here = max(0.0, beat + shift)
        studio.seek_beat(here)                       # the playhead stays on the moment it was on
        bar = studio.project.score.tempo_map.beat_to_bar(here)[0] + 1
        moved = (f" The song moved {abs(shift):g} beat{'s' if abs(shift) != 1 else ''} "
                 f"{'later' if shift > 0 else 'earlier'} to line up with the bars." if abs(shift) > 1e-6 else "")
        self.statusBar().showMessage(f"A bar now starts at the playhead (bar {bar}).{moved} Ctrl+Z undoes it.",
                                     8000)

    def _stop(self) -> None:
        studio = self.studio
        was_recording = studio.recording
        was_running = studio.engine.state is not TransportState.STOPPED
        studio.stop()
        if was_recording:
            return              # stays where you stopped; Stop again goes back to the take
        back = studio.record_return_beat
        if back is not None and not was_running:
            studio.record_return_beat = None
            studio.seek_beat(back)
            return
        section = self.current_section
        studio.seek_beat(section.start_beat if section else 0.0)

    def _play_section(self) -> None:
        section = self.current_section
        if section is not None:
            self._play_section_id(section.id)

    def _play_section_id(self, section_id: str) -> None:
        section = self.studio.project.section_by_id(section_id)
        if section is None:
            return
        self._section_selected(section_id)
        self.studio.play_section(
            section, self.studio.project.settings.play_mode == "loop"
        )

    # -- keeping a take ------------------------------------------------------
    def _prompt_keep_take(self) -> str:
        """Ask what to do with the take just recorded: keep, discard or again."""
        from PySide6.QtWidgets import QCheckBox

        info = self.studio.last_take or {}
        takes = [self.studio.project.take_by_id(t) for t in info.get("take_ids", [])]
        names = ", ".join(
            f"{self.studio.project.track_by_id(t.track_id).name} {t.name}"
            for t in takes if t is not None and self.studio.project.track_by_id(t.track_id)
        )
        box = QMessageBox(self)
        box.setWindowTitle("Keep this take?")
        box.setText(f"Keep {names or 'this take'}?")
        box.setInformativeText(
            "The playhead is back at the start of the section. Discarded audio is "
            "moved to the project's audio/discarded folder, not deleted."
        )
        keep = box.addButton("Keep", QMessageBox.ButtonRole.AcceptRole)
        again = box.addButton("Discard and go again", QMessageBox.ButtonRole.ActionRole)
        discard = box.addButton("Discard", QMessageBox.ButtonRole.DestructiveRole)
        keep.setToolTip("Keep it as the take that plays in this section (Enter)")
        again.setToolTip("Throw it away and start recording the same section again")
        discard.setToolTip("Throw it away and put back whatever was there before")
        box.setDefaultButton(keep)
        never = QCheckBox("Don't ask again (always keep)")
        never.setToolTip("Turn this question back on in Audio settings")
        box.setCheckBox(never)
        box.exec()
        if never.isChecked():
            self.studio.prefs.ask_keep_take = False
            self.studio.prefs.save()
        clicked = box.clickedButton()
        if clicked is discard:
            return "discard"
        if clicked is again:
            return "again"
        return "keep"

    #: Replaced in tests, which cannot click a message box.
    take_prompt = None
    _asking_take = False

    def _ask_keep_take(self) -> None:
        info = self.studio.last_take
        if info is None or not self.studio.prefs.ask_keep_take or self._asking_take:
            return
        if self.take_prompt is None:
            # Not a question any more: the take is kept, and a notice offers
            # Discard / Go again for a few seconds (Ctrl+Backspace after that).
            self._show_take_toast(info)
            return
        prompt = self.take_prompt
        # Asked once per take: a second queued ask for the same take (or one
        # arriving while the box is open) must not ask again.
        self._asking_take = True
        try:
            choice = prompt()
        finally:
            self._asking_take = False
        if choice == "keep":
            if self.studio.last_take is info:
                self.studio.last_take = None
            self.statusBar().showMessage("Take kept", 2500)
            return
        self._discard_take(info, again=choice == "again")

    def _show_take_toast(self, info: dict) -> None:
        from .take_toast import TakeToast

        toast = getattr(self, "take_toast", None)
        if toast is None:
            toast = self.take_toast = TakeToast(self.centralWidget() or self)
            toast.keepRequested.connect(self._keep_toast_take)
            toast.discardRequested.connect(lambda: self._discard_take(self._toast_info))
            toast.againRequested.connect(lambda: self._discard_take(self._toast_info, again=True))
            toast.settingsRequested.connect(self._audio_settings)
        self._toast_info = info
        project = self.studio.project
        names = []
        passes: dict[str, int] = {}
        for take_id in info.get("take_ids", []):
            take = project.take_by_id(take_id)
            track = project.track_by_id(take.track_id) if take is not None else None
            if track is None:
                continue
            if getattr(take, "folder", ""):
                # A loop take: "Alto Take 2: 3 passes", not every pass by name.
                key = f"{track.name} {take.name.split(' (pass')[0]}"
                if key not in passes:
                    names.append(key)
                passes[key] = passes.get(key, 0) + 1
            else:
                names.append(f"{track.name} {take.name}")
        names = [f"{n}: {passes[n]} passes" if passes.get(n, 0) > 1 else n for n in names]
        toast.show_take(f"{', '.join(names) or 'Take'} kept", silent=self._takes_silent(info))

    def _keep_toast_take(self) -> None:
        """Keep on the take card: the take already is kept; just say so and close the card."""
        info = getattr(self, "_toast_info", None)
        if info is not None and self.studio.last_take is info:
            self.studio.last_take = None
        self.statusBar().showMessage("Take kept", 2500)

    #: A take whose loudest moment is below this was not sung into a working mic. Singing, even
    #: quietly, peaks far above it; a muted or unplugged input measured -64 to -75 dBFS here.
    SILENT_TAKE_DB = -50.0

    def _takes_silent(self, info: dict) -> bool:
        """Whether every take just recorded is near-silence (sung takes only, not MIDI)."""
        import numpy as np
        import soundfile as sf

        peaks = []
        for take_id in info.get("take_ids", []):
            try:
                audio, _rate = sf.read(str(self.studio.session.take_path(take_id)), dtype="float32")
            except Exception:  # noqa: BLE001 - no file (a MIDI take), unreadable: say nothing
                continue
            if audio.size:
                peaks.append(float(np.max(np.abs(audio))))
        if not peaks:
            return False
        return bool(20 * np.log10(max(max(peaks), 1e-9)) < self.SILENT_TAKE_DB)

    def _discard_take(self, info: dict | None = None, again: bool = False) -> None:
        """Discard the last take (Ctrl+Backspace, or the notice); ``again`` records
        the same spot once more."""
        info = info or self.studio.last_take
        if info is None or self.studio.recording:
            return
        toast = getattr(self, "take_toast", None)
        if toast is not None:
            toast.hide()
        if self.studio.discard_last_take():
            self.statusBar().showMessage("Take discarded", 2500)
        else:
            self.statusBar().showMessage("Nothing to discard: the last take was already kept or changed", 3500)
            return
        if again:
            try:
                section = self.studio.project.section_by_id(info.get("section_id", ""))
                # A loop take that punched goes again with the same punch range.
                punch = tuple(info["punch"]) if info.get("punch") else None
                if info.get("loop") and info.get("loop_range"):
                    self.studio.start_recording(loop=True, loop_range=tuple(info["loop_range"]), punch=punch)
                elif info.get("loop"):
                    self.studio.start_recording(section or self.current_section, loop=True, punch=punch)
                elif info.get("punch"):
                    # The same punch range again: it stopped at punch-out, and so does this.
                    self.studio.start_recording(punch=tuple(info["punch"]))
                else:
                    self.studio.start_recording(at_beat=float(info.get("start_beat", 0.0)))
            except EngineError as exc:
                QMessageBox.warning(self, "Cannot record", str(exc))

    # -- editing commands -------------------------------------------------------------
    def _selected_clip_ids(self) -> list[str]:
        lanes = self.arrangement.lanes
        return list(lanes.selected_ids()) if hasattr(lanes, "selected_ids") else []

    def _quantize_clips(self) -> None:
        from PySide6.QtWidgets import QInputDialog

        ids = self._selected_clip_ids()
        track_id = "" if ids else self.arrangement.selected_track_id()
        if not ids and not track_id:
            self.statusBar().showMessage("Select clips or a track to quantize", 3000)
            return
        strength, ok = QInputDialog.getInt(
            self, "Quantize", "Strength (0 = as sung, 100 = exactly on the notes):", 70, 0, 100, 5)
        if ok:
            n = self.studio.quantize_clips(ids or None, track_id=track_id, strength=strength / 100.0)
            self.statusBar().showMessage(f"Quantized {n} clip(s) at {strength}%", 3000)

    def _reverse_clips(self) -> None:
        ids = self._selected_clip_ids()
        n = self.studio.reverse_clips(ids)
        if n:
            text = f"Reversed {n} clip{'s' if n != 1 else ''}"
        elif not ids:
            text = "Select clips to reverse"
        elif self.studio.session.folder is None:
            text = "Save the song first: reversing writes a new audio file into its folder"
        else:
            text = "Those clips could not be reversed"
        self.statusBar().showMessage(text, 4000)

    def _toggle_freeze(self) -> None:
        track = self.studio.project.track_by_id(self.arrangement.selected_track_id())
        if track is None:
            self.statusBar().showMessage("Select the track to freeze first", 4000)
            return
        if track.frozen_file:
            self.studio.unfreeze_track(track.id)
            self.statusBar().showMessage(f"{track.name} unfrozen: its effects play live again", 4000)
        elif self.studio.session.folder is None:
            self.statusBar().showMessage("Save the song first: freezing writes an audio file into its folder", 5000)
            return
        else:
            self.statusBar().showMessage(f"Freezing {track.name}...")
            if self.studio.freeze_track(track.id):
                self.statusBar().showMessage(f"{track.name} frozen: its effects are off until you unfreeze it",
                                             5000)
            else:                 # "Freezing..." stayed up for good when there was nothing to freeze
                self.statusBar().showMessage(f"{track.name} makes no sound yet, so there is nothing to freeze",
                                             5000)
        self._refresh_all()

    def _bounce_track(self) -> None:
        track_id = self.arrangement.selected_track_id()
        if not track_id:
            self.statusBar().showMessage("Select the track to bounce first", 4000)
        elif self.studio.session.folder is None:
            self.statusBar().showMessage("Save the song first: bouncing writes an audio file into its folder", 5000)
        elif self.studio.bounce_to_track(track_id) is not None:
            self._refresh_all()
        else:
            self.statusBar().showMessage("That track makes no sound yet, so there is nothing to bounce", 5000)

    def _show_groups(self) -> None:
        from .groups import GroupsDialog

        GroupsDialog(self.studio, self).exec()
        self._refresh_all()

    # -- Practice ------------------------------------------------------------------
    def _practice_layer(self):
        layer = getattr(self, "practice_layer", None)
        if layer is None:
            from .practice_view import PracticeOverlay

            layer = self.practice_layer = PracticeOverlay(self, self.studio)
        return layer

    def _toggle_practice(self) -> None:
        """The Practice button / Alt+P: Practice on (and a first pass plays), or off."""
        if self.studio.practice_mode:
            self._exit_practice()
            return
        if self.studio.recording:
            return
        track = self.studio.practice_track()
        if track is not None and self.arrangement.selected_track_id() != track.id:
            self.arrangement._select_track(track.id)      # the editor shows the notes to sing
        # Practice is drawn over the notes being sung: the Notes editor on this track's part -- or the Pitch
        # editor, if that is open on one of its takes. Anywhere else (the Mixer, Pitch with nothing or
        # another track's take loaded) Practice ran with nothing on screen to say so.
        pitch_clip = self.studio.project.clip_by_id(getattr(self.pitch_editor, "clip_id", "") or "")
        on_pitch = (self.pitch_editor.isVisible() and pitch_clip is not None and track is not None
                    and pitch_clip.track_id == track.id)
        if not on_pitch:
            if track is not None:
                self.note_editor.show_track(track.id)
            if not self.note_editor.isVisible():
                self._reveal_tab(self.note_editor)
        try:
            loop = bool(self.transport.loop.isChecked())
            self.studio.start_practice(loop=loop)
        except EngineError as exc:
            self.transport.practice.setChecked(False)
            QMessageBox.warning(self, "Cannot practise", str(exc))
            return
        self._practice_layer().sync()
        self.transport.refresh()

    def _exit_practice(self) -> None:
        if not self.studio.practice_mode:
            return
        self.studio.exit_practice()
        self._practice_layer().sync()
        self.transport.refresh()

    def _range_chosen(self, start: float, end: float) -> None:
        """A stretch was dragged out on the ruler or the tracks. With Punch on it is what Punch records."""
        if getattr(self.studio.project.settings, "punch_enabled", False) and not self.studio.recording:
            self.studio.set_punch_range(start, end)
            self.arrangement.ruler.update()

    def _loop_range(self) -> None:
        span = self.arrangement.time_range
        if span is not None:
            self.studio.playback.loop(*span)
            self.transport.refresh()
            self.arrangement.set_time_range(None)            # the loop brace shows it from here on

    def _selection_span(self):
        """The stretch dragged out on the ruler, else the selected clips' span, else the loop range, else None."""
        if self.arrangement.time_range is not None:
            return self.arrangement.time_range
        ids = set(self.arrangement.lanes.selected_ids()) if hasattr(self.arrangement.lanes, "selected_ids") else set()
        clips = [c for c in self.studio.project.clips if c.id in ids]
        if clips:
            return (min(c.start_beat for c in clips), max(self.studio.project.clip_end_beat(c) for c in clips))
        return getattr(getattr(self.studio, "playback", None), "loop_range", None)

    def _set_punch(self, on) -> None:
        """Punch on/off (``None`` toggles). A stretch dragged out is what it records; otherwise the last
        range, or when new the selected clips, the loop or the section."""
        if on is None:
            on = not bool(getattr(self.studio.project.settings, "punch_enabled", False))
        if on and self.arrangement.time_range is not None:
            self.studio.set_punch_range(*self.arrangement.time_range)
        state = self.studio.set_punch_enabled(bool(on), default=self._selection_span())
        self.transport.refresh()
        self.arrangement.ruler.update()
        if state:
            a, b = self.studio.punch_range()
            tm = self.studio.project.score.tempo_map
            self.statusBar().showMessage(
                f"Punch on: Record will only keep {tm.format_position(a)} to {tm.format_position(b)}"
                " (the red range on the ruler)", 4000)
        else:
            self.statusBar().showMessage("Punch off: Record starts at the playhead", 3000)

    def _punch_record_selection(self) -> None:
        if self.studio.recording:
            return
        span = self._selection_span()
        if span is None and self.studio.punch_range() is None:
            self.statusBar().showMessage("Drag along the bar numbers to choose a part first, then Shift+R", 4000)
            return
        if not self._prepare_to_record():
            return
        if span is not None:
            self.studio.set_punch_range(*span)
        self.transport.refresh()
        self.arrangement.ruler.update()
        try:
            self.studio.start_recording(punch=self.studio.punch_range())
        except EngineError as exc:
            self._explain_cannot_record(exc)
            return
        self.arrangement.set_time_range(None)                # the red markers show it from here on

    def _reset_hints(self) -> None:
        self.hints.reset()
        self.statusBar().showMessage("Hints are back: each shows the next time you reach its feature.", 5000)

    def _show_glossary(self, text: str = "") -> None:
        """Help > Glossary: one window, kept, beside the song rather than in front of it."""
        from .glossary import GlossaryWindow

        if getattr(self, "glossary", None) is None:
            self.glossary = GlossaryWindow(self)
        self.glossary.open(text if isinstance(text, str) else "")

    def _steps_used(self) -> None:
        from . import hints

        hints.used("steps")
        track = self.studio.project.track_by_id(self.arrangement.selected_track_id() or "")
        if track is not None and getattr(getattr(track, "instrument", None), "kind", "") == "sampler":
            hints.used("sampler")

    def _toggle_record(self) -> None:
        engine = self.studio.engine
        if engine.state is TransportState.RECORDING or self.studio.recording:
            try:
                self.studio.finish_recording()
            except EngineError as exc:
                QMessageBox.warning(self, "Recording", str(exc))
            self._refresh_light()
            return
        if not self._prepare_to_record():
            self.transport.record.setChecked(False)
            return
        from . import hints

        hints.used("record")
        # Song mode: record from the playhead, after the count-in. Loop mode: the
        # section under the playhead repeats and every pass is a take, to comp.
        # Loop + Punch: the loop repeats and each pass keeps only the punch range.
        loop = bool(self.transport.loop.isChecked())
        here = self.studio.position_beat
        punch = self.studio.punch_range()
        try:
            if punch is not None and not loop:
                self.studio.start_recording(punch=punch)
            elif loop:
                rng = getattr(getattr(self.studio, "playback", None), "loop_range", None)
                if rng is not None:                          # the ruler's loop / a selection
                    self.studio.start_recording(loop=True, loop_range=rng, punch=punch)
                else:
                    section = self.studio.project.section_at(here) or self.current_section
                    if section is not None and section is not self.current_section:
                        self._section_selected(section.id)      # the box shows what loops
                    self.studio.start_recording(section, loop=True, punch=punch)
            else:
                self.studio.start_recording(at_beat=here)
        except EngineError as exc:
            self.transport.record.setChecked(False)
            self._explain_cannot_record(exc)
            return
        notice = getattr(self.studio, "record_notice", "")
        if notice:                                   # a punch range that does not fit the loop
            self.statusBar().showMessage(notice, 10000)

    def _record_command(self) -> None:
        """Transport > Record (R): as the ● button, and a take started this way says how to stop it --
        a key pressed without looking gives no other sign that the microphone is now recording."""
        was = bool(self.studio.recording)
        self._toggle_record()
        if was or not self.studio.recording:
            return
        key = self._record_action.shortcut().toString(QKeySequence.SequenceFormat.NativeText)
        text = f"Recording. Press {key} or Space to stop." if key else "Recording. Press Space to stop."
        notice = getattr(self.studio, "record_notice", "")
        # A punch range that does not fit the loop is said first, not overwritten.
        self.statusBar().showMessage(f"{notice} {text}" if notice else text, 10000 if notice else 8000)

    def _prepare_to_record(self) -> bool:
        """Clear what a first recording trips on before the engine refuses.

        A beginner adds one vocal track and presses Record. That used to stop at
        "arm at least one part before recording", then at "save the project once
        before recording" -- two dead ends in a row. Record now arms the track
        you obviously mean (the selected one, or the only one) and offers to
        save, then records. Only a real ambiguity is still asked about.
        """
        project = self.studio.project
        if not project.tracks:
            QMessageBox.information(self, "Add a track first",
                                    "Add a vocal track, then press Record.\n\n"
                                    "Use + Add track at the top of the track list.")
            return False
        if not self.studio.armed_tracks():
            target = project.track_by_id(self.arrangement.selected_track_id())
            if target is None and len(project.tracks) == 1:
                target = project.tracks[0]
            if target is None:
                QMessageBox.information(self, "Which track?",
                                        "Press ● on the track you want to record on.")
                return False
            # Save first (a new song), then arm: Cancel on the save question used to leave the track
            # armed and the status bar saying "Recording on Vocal 1" with nothing recording.
            if self.studio.session.folder is None and not self._save_first(
                    "Your takes are kept in the song's folder."):
                return False
            self.studio.session.begin("arm")
            target.armed = True
            self.studio.session.commit("arm")
            self.arrangement.refresh()
            self.statusBar().showMessage(f"Recording on {target.name}", 4000)
        if self.studio.session.folder is None and not self._save_first(
                "Your takes are kept in the song's folder."):
            return False
        return True

    def _explain_cannot_record(self, exc: Exception) -> None:
        """Say why Record refused, in plain words, with the fix where there is one."""
        text = str(exc)
        if "audio is not running" in text:
            answer = QMessageBox.warning(
                self, "No microphone",
                "Acapella Studio can't hear a microphone yet.\n\n"
                "Open Audio settings to pick your microphone or audio interface?",
                QMessageBox.StandardButton.Open | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Open,
            )
            if answer == QMessageBox.StandardButton.Open:
                self._audio_settings()
            return
        QMessageBox.warning(self, "Cannot record", text[:1].upper() + text[1:])

    # ------------------------------------------------------------------
    # Beat Box
    # ------------------------------------------------------------------
    def _brush_chosen(self, pattern_id: str) -> None:
        self.arrangement.lanes.brush_pattern = pattern_id or ""
        if pattern_id:
            self.arrangement.pattern_bar.select(pattern_id)

    def _open_pattern(self, pattern_id: str) -> None:
        """A melodic pattern opens in the piano roll; a drum pattern in the Beat Box."""
        pattern = self.studio.project.pattern_by_id(pattern_id) if pattern_id else None
        if pattern is not None and getattr(pattern, "kind", "drums") in ("notes", "kit"):
            self._reveal_tab(self.note_editor)
            self.note_editor.refresh()
            self.note_editor.show_pattern(pattern_id)
            return
        self._open_beatbox(pattern_id)

    def _step_pattern_dropped(self, rack_id: str, beat: float) -> None:
        """A step pattern let go on the arrangement: one clip per track it plays, there."""
        self.steps_view.set_rack(rack_id)
        self.steps_view.place(beat)

    def _step_pattern_placed(self, clip_ids: list) -> None:
        """Show the new blocks and say where they went: scrolled into view, the first track
        selected, and "Added to Vocal percussion at bar 1" in the status bar."""
        self.arrangement.refresh()
        clips = [c for c in self.studio.project.pattern_clips if c.id in set(clip_ids)]
        if not clips:
            return
        self.arrangement.scroll_to_beat(min(c.start_beat for c in clips))
        self.arrangement.lanes.selected_patterns = {c.id for c in clips}
        self.arrangement.reveal_track(clips[0].track_id)
        self.statusBar().showMessage(f"Added to {self.steps_view.last_place}. Ctrl+Z takes it back.", 8000)

    def _open_steps(self) -> None:
        """View > Step sequencer (F6): the Steps page, with a pattern to paint in."""
        self._reveal_tab(self.steps_view)
        self.tabs.setCurrentWidget(self.steps_view)
        if not self.studio.project.racks:
            self.steps_view.new_pattern()
        self.steps_view.grid.setFocus()

    def _open_beatbox(self, pattern_id: str) -> None:
        self._reveal_tab(self.beatbox)
        # Refresh first: a pattern made a moment ago is not in the picker until
        # the queued refresh runs, and selecting it would silently do nothing.
        self.beatbox.refresh()
        if pattern_id:
            self.beatbox.set_pattern(pattern_id)

    def _record_beatbox(self, track_id: str) -> None:
        """Arm only the beat track and roll, counted in, on the selected section.

        Only that track: anything else left armed would record your beatboxing
        as a take of its own on a singing part.
        """
        project = self.studio.project
        self.studio.session.begin("arm")
        for track in project.tracks:
            track.armed = track.id == track_id
        self.studio.session.commit("arm")
        self.arrangement.refresh()
        self._toggle_record()

    def _dub_sound(self, pattern_id: str, lane: str) -> None:
        """Record one drum sound on its own. It stops by itself."""
        try:
            self.studio.start_sound_dub(pattern_id, lane)
        except EngineError as exc:
            QMessageBox.warning(self, "Cannot record", str(exc))
            return
        pattern = self.studio.project.pattern_by_id(pattern_id)
        name = pattern.lane_name(lane) if pattern is not None else lane
        self.statusBar().showMessage(
            f"Make your {name.lower()} sound now…",
            int(self.studio.DUB_SECONDS * 1000) + 500,
        )

    def _toggle_loop(self) -> None:
        mode = self.studio.project.settings.play_mode
        self.studio.set_play_mode("song" if mode == "loop" else "loop")
        self.transport.refresh()

    def _toggle_click(self) -> None:
        self.transport.click.toggle()

    # ------------------------------------------------------------------
    # Tuning
    # ------------------------------------------------------------------
    def _tune_section(self) -> None:
        section = self.current_section
        if section is not None:
            self._tune_section_id(section.id)

    def _tune_section_id(self, section_id: str) -> None:
        section = self.studio.project.section_by_id(section_id)
        if section is None:
            return
        touched = self.studio.auto_tune_section(section)
        if touched:
            self.statusBar().showMessage(
                f"Tuned {touched} clip{'s' if touched != 1 else ''} in {section.name}", 5000)
        else:
            self.statusBar().showMessage(
                f"Nothing to tune: no recordings in {section.name} yet", 5000)
        self._after_tuning()

    def _tune_song(self) -> None:
        # One command, one Ctrl+Z, and each clip counted once however many sections it spans.
        total = self.studio.auto_tune_song()
        if total:
            self.statusBar().showMessage(
                f"Tuned {total} clip{'s' if total != 1 else ''} across the song", 5000)
        else:
            self.statusBar().showMessage("Nothing to tune: the song has no recordings yet", 5000)
        self._after_tuning()

    def _after_tuning(self) -> None:
        """Tuning changed clips' correction: the Pitch editor's Auto-tune switch and its curve, and
        the Clip panel, show it (they kept showing correction off until the clip was opened again)."""
        self._refresh_light()
        self.inspector.set_clip(self.inspector.clip_id)
        if self.pitch_editor.clip_id:
            self.pitch_editor.load(self.pitch_editor.clip_id)

    # ------------------------------------------------------------------
    # Project
    # ------------------------------------------------------------------
    #: Whether the answer to the last unsaved-changes question was "save".
    #: closeEvent needs it, because shutting the audio down can change the
    #: project again after that question has been answered.
    _wants_save = True
    #: The recovery notice already shown for this session, if any.
    _recovery_shown = ""

    def _confirm_discard(self) -> bool:
        """True when it is all right to lose what is on screen."""
        self._wants_save = True
        if not self.studio.session.dirty:
            return True
        answer = QMessageBox.question(
            self, "Unsaved changes", "Save the current song first?",
            QMessageBox.StandardButton.Save
            | QMessageBox.StandardButton.Discard
            | QMessageBox.StandardButton.Cancel,
        )
        if answer == QMessageBox.StandardButton.Cancel:
            return False
        if answer == QMessageBox.StandardButton.Save:
            return self._save_project()
        self._wants_save = False
        return True

    def _new_project(self) -> None:
        if self._confirm_discard():
            self.studio.new_project()
            if not getattr(self.studio.prefs, "start_card", True):
                self._empty_song(quiet=True)        # "don't show at startup": straight to an empty song

    def _start_card_chosen(self, kind: str) -> None:
        """A button on the "Start your song" card."""
        if kind.startswith("open:"):
            if self._confirm_discard():
                try:
                    self.studio.open_project(kind[5:])
                except Exception as exc:  # noqa: BLE001
                    _failed(self, "Could not open the song",
                            "Acapella Studio could not open that song.", exc,
                            "Check that the folder is an Acapella Studio song (it holds a file called song.acap) "
                        "and that you can read it. The song you had open is still open.")
            return
        {"open": self._open_project, "sheet": lambda: self._song_from_sheet(),
         "recording": lambda: self._import_recording(), "midi": lambda: self._import_midi(),
         "demo": lambda: self.open_demo_song(), "library": lambda: self._open_from_library()}[kind]()

    def _empty_song(self, quiet: bool = False) -> None:
        """Start from scratch: one empty singing track, selected, ready to record. The card's ✕, Esc and
        "Empty song"; also a new song when the card is switched off. ``quiet``: a fresh song stays
        unchanged (no "save changes?" for a song nobody touched)."""
        if self.studio.project.tracks:
            return
        was_dirty = self.studio.session.dirty
        track = self.studio.add_track("Vocal 1")
        if quiet and not was_dirty:
            self.studio.session.mark_clean()
        self._refresh_all()
        self.arrangement._select_track(track.id)
        self.arrangement.reveal_track(track.id)
        self.statusBar().showMessage("An empty song with one singing track. Press ● to record, or add more "
                                     "tracks (Tracks > Add a track).", 8000)

    def _detect_sections(self) -> None:
        if self.studio.project.sections:
            answer = QMessageBox.question(
                self, "Detect sections",
                "Replace this song's sections with ones found in the music (Intro, Verse, Chorus, "
                "Bridge...)? Recordings stay where they are. Undo puts the old sections back.")
            if answer != QMessageBox.StandardButton.Yes:
                return
        found = self.studio.detect_sections()
        if found:
            self.statusBar().showMessage(
                "Sections: " + ", ".join(s.name for s in found[:8]) + ("..." if len(found) > 8 else ""), 6000)
        else:
            self.statusBar().showMessage("No sections could be found: the song has no notes yet.", 4000)

    def _new_from_template(self) -> None:
        from PySide6.QtWidgets import QInputDialog

        from ..core import templates

        if not self._confirm_discard():
            return
        choices = templates.names(self.studio.prefs)
        name, ok = QInputDialog.getItem(
            self, "New song from a template",
            "Start with these parts, buses and effects:\n"
            + "\n".join(f"  {n}: {d}" for n, (_f, d) in templates.BUILTIN.items()),
            choices, 0, False)
        if ok and name:
            try:
                self.studio.new_from_template(name)
            except Exception as exc:  # noqa: BLE001
                _failed(self, "Could not use the template",
                        "Acapella Studio could not start a song from that template.", exc,
                        "Pick another template, or start with File > New song.")

    def _save_as_template(self) -> None:
        from PySide6.QtWidgets import QInputDialog

        name, ok = QInputDialog.getText(
            self, "Save as template",
            "Keep this song's parts, buses, sends and effects (not its recordings or "
            "notes) as a template called:", text=self.studio.project.name)
        if not ok or not name.strip():
            return
        try:
            path = self.studio.save_as_template(name.strip())
        except Exception as exc:  # noqa: BLE001
            _failed(self, "Could not save the template",
                    "The template was not saved.", exc,
                    "Try a different name, without characters such as / : * ? in it.")
            return
        self.statusBar().showMessage(f"Template saved: {path.name}", 4000)

    _tour = None
    #: The lesson running now (ui/lessons.py Coach), or None.
    _coach = None

    def show_lessons(self) -> None:
        """Help > Learn Acapella Studio (F1): the Learn page of the left sidebar, the list of hands-on lessons."""
        self.left_panel.open("learn")

    def start_lesson(self, key: str):
        """Start one hands-on lesson (ui/lessons.py) on this window."""
        from . import lessons

        self.left_panel.open("learn")
        return lessons.start(self, key)

    def show_tour(self) -> None:
        """Help > Tutorial: ten coach marks on the real window (ui/tour.py)."""
        from .tour import Tour

        if self._tour is not None:
            return
        self._tour = Tour(self)

    #: The demo song being made in the background on first launch: (thread, state) or None.
    _demo_build = None

    def _prepare_demo_in_background(self) -> None:
        """Make the demo song quietly the first time Acapella Studio runs, so "Try the demo song" opens at once.

        Building it (writing, arranging and singing five voices) takes about half a minute; it used to
        happen behind a modal progress window the first time the button was pressed. A small chip in
        the status bar shows it is on its way. Not in tests: they make their own when they need one.
        """
        import os
        import threading

        from .. import demo_song

        if self._demo_build is not None or os.environ.get("PYTEST_CURRENT_TEST") \
                or os.environ.get("ACAPELLA_NO_AUDIO"):
            return
        try:
            if demo_song.is_current(demo_song.pristine_path()):
                return
        except Exception:  # noqa: BLE001 - no settings folder: the button builds it as before
            return
        state: dict = {"fraction": 0.0, "text": "Getting the demo song ready", "error": None}

        def work() -> None:
            try:
                demo_song.ensure_demo(lambda f, t: state.update(fraction=float(f), text=str(t)))
            except Exception as exc:  # noqa: BLE001 - the button tries again and reports it
                state["error"] = exc

        thread = threading.Thread(target=work, daemon=True, name="demo-song-prepare")
        self._demo_build = (thread, state)
        chip = self._demo_chip = QLabel("")
        chip.setProperty("role", "badge")
        chip.setToolTip("Acapella Studio is making its demo song (Harmony Road) so it opens at once. "
                        "Keep working: this happens in the background.")
        self.statusBar().addPermanentWidget(chip)
        timer = self._demo_timer = QTimer(self)
        timer.setInterval(400)

        def tick() -> None:
            if thread.is_alive():
                chip.setText(f"Preparing the demo song\u2026 {int(100 * state['fraction'])}%")
                return
            timer.stop()
            chip.hide()
            self.statusBar().removeWidget(chip)

        timer.timeout.connect(tick)
        thread.start()
        timer.start()
        tick()

    def open_demo_song(self) -> bool:
        """File > Open demo song: your copy of Harmony Road (acapella/demo_song.py). The demo is made the
        first time (about half a minute, with a progress window); after that the same copy is reopened,
        with whatever was changed and saved in it."""
        import threading

        from PySide6.QtWidgets import QApplication, QProgressDialog

        from .. import demo_song

        if not self._confirm_discard():
            return False
        state: dict = {"fraction": 0.0, "text": "Getting the demo song ready", "path": None, "error": None}

        early = self._demo_build

        def work() -> None:
            try:
                if early is not None and early[0].is_alive():
                    # Being made in the background already: follow that build, don't start a second.
                    while early[0].is_alive():
                        state.update(fraction=early[1]["fraction"], text=early[1]["text"])
                        early[0].join(0.05)
                state["path"] = demo_song.working_copy(
                    lambda f, t: state.update(fraction=float(f), text=str(t)))
            except Exception as exc:  # noqa: BLE001 - reported below
                state["error"] = exc

        worker = threading.Thread(target=work, daemon=True, name="demo-song")
        worker.start()
        worker.join(0.3)
        if worker.is_alive():                        # the first time: it is being made
            dialog = QProgressDialog("Making the demo song...", "", 0, 100, self)
            dialog.setWindowTitle("Demo song")
            dialog.setCancelButton(None)
            dialog.setMinimumDuration(0)
            dialog.setWindowModality(Qt.WindowModality.WindowModal)
            dialog.setToolTip("Acapella Studio writes, arranges and sings the demo song the first time it is opened")
            dialog.show()
            while worker.is_alive():
                dialog.setValue(int(100 * state["fraction"]))
                dialog.setLabelText(state["text"] + "...")
                QApplication.processEvents()
                worker.join(0.05)
            dialog.close()
        if state["error"] is not None or state["path"] is None:
            _failed(self, "Could not open the demo song",
                    "Acapella Studio could not make its copy of the demo song.",
                    state["error"] or RuntimeError(""),
                    "Close anything else that has the demo song's folder open, then try again.")
            return False
        try:
            self.studio.open_project(state["path"])
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Could not open the demo song", str(exc))
            return False
        self.statusBar().showMessage("Opened the demo song: a fresh copy, change it freely", 5000)
        return True

    def _setup_audio_wizard(self) -> None:
        from .audio_setup import AudioSetupWizard

        AudioSetupWizard(self.studio, self).exec()

    #: The bottom zone's share of the height until the user drags it.
    BOTTOM_SHARE = 0.35
    _split_restored = False
    _split_applied = False

    #: The arrangement never gets less than this share by default, however few the tracks.
    ARRANGEMENT_MIN_SHARE = 0.35

    def _arrangement_content_height(self) -> int:
        """How tall the arrangement needs to be to show every lane: its fixed parts (ruler, patterns bar)
        plus the lanes, plus a little air."""
        view = self.arrangement
        fixed = view.height() - view.scroll.viewport().height()
        return fixed + view.lanes.minimumHeight() + 24

    def _apply_default_split(self) -> None:
        """Until the user drags it (or a saved layout is restored): the arrangement only as tall as its
        lanes -- never under ARRANGEMENT_MIN_SHARE, never over two thirds -- and the rest to the editor.
        Where the bottom zone is too short for the editor and its effects chain together, the chain starts
        folded (its Effects button opens it)."""
        if self._split_restored or self._split_user or self._bottom_collapsed:
            return
        total = sum(self.splitter.sizes())
        if total <= 0:
            return
        first = not self._split_applied
        self._split_applied = True
        top = int(total * (1 - self.BOTTOM_SHARE))
        top = min(top, self._arrangement_content_height())
        top = max(top, int(total * self.ARRANGEMENT_MIN_SHARE))
        bottom = total - top
        if first and bottom < 480:
            # The velocity lane the velocity lane: at 1600x900 it took a third of the piano roll's height before
            # a single note was written. Its chevron (or the Velocity button) opens it.
            fold = getattr(getattr(self.note_editor, "lanes", None), "fold", None)
            if fold is not None:
                fold.setChecked(False)

        def place() -> None:          # after a folded chain has left the minimum
            if self._split_user or self._bottom_collapsed:
                return
            want = max(bottom, self.tabs.minimumSizeHint().height())
            self._placing_split = True
            self.splitter.setSizes([total - want, want])
            self._placing_split = False

        QTimer.singleShot(0, place)

    _split_user = False
    _placing_split = False

    #: Dragged shorter than this, the Editor / Mixer folds down to its bar (drag or click to bring it back).
    BOTTOM_FOLD_AT = 90

    def _split_dragged(self, *_args) -> None:
        """The user moved the divider: their size from now on (and saved with the window's layout)."""
        if not self._placing_split:
            self._split_user = True

    def _divider_released(self) -> None:
        """Let go of the divider: dragged down to a sliver, the Editor / Mixer folds to its bar; dragged up
        out of the folded bar, it is open at the height it was dragged to."""
        sizes = self.splitter.sizes()
        if len(sizes) != 2:
            return
        if sizes[1] < self.BOTTOM_FOLD_AT:
            self._bottom_collapsed = False             # fold from here, keeping the last good height
            self._collapse_bottom()
        elif self._bottom_collapsed:
            self._bottom_collapsed = False
            self._sync_divider()

    def changeEvent(self, event) -> None:  # noqa: N802 - Qt naming
        super().changeEvent(event)
        from PySide6.QtCore import QEvent as _QEvent

        if event.type() == _QEvent.Type.ActivationChange and self.isActiveWindow():
            # Plug-in windows stay above this one (asynchronously: see Studio.raise_plugin_windows).
            self.studio.raise_plugin_windows()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        QTimer.singleShot(0, self._apply_default_split)
        try:                                      # plug-in windows stay above this one
            self.studio.plugin_window_owner = int(self.winId())
        except Exception:  # noqa: BLE001
            pass
        # Plug-in windows open without blocking the window (see Studio.open_plugin).
        self.studio.async_plugin_windows = True

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._tour is not None:
            self._tour.setGeometry(self.rect())

    def _report_bug(self) -> None:
        """Help > Report a bug."""
        from . import diagnostics_ui

        diagnostics_ui.report_bug(self)

    def show_ai_setup(self) -> None:
        """AI > Set up AI features...: download and configure the AI engine (ui/ai_setup_ui.py)."""
        from . import ai_setup_ui

        if getattr(self, "_ai_setup_dialog", None) is not None:
            self._ai_setup_dialog.close()
        self._ai_setup_dialog = ai_setup_ui.show(self)

    def _check_for_updates(self) -> None:
        """Help > Check for updates...: ask GitHub now, and say so even when there is nothing new."""
        from . import updates_ui

        checker = getattr(self, "update_checker", None) or updates_ui.UpdateChecker(self)
        self.update_checker = checker
        checker.check(manual=True)

    def _toggle_update_check(self, on: bool = True) -> None:
        from . import updates_ui

        updates_ui.toggle_auto(self, on)

    def _show_whats_new(self) -> None:
        """Help > What's new: this version's changes, from CHANGELOG.md."""
        from . import updates_ui

        self._whats_new = updates_ui.show_whats_new(self)

    def _show_about(self) -> None:
        """Help > About Acapella Studio: version, licence (GPL v3) and credits."""
        from .about import show_about

        self._about = show_about(self)

    def _open_logs_folder(self) -> None:
        """Help > Open logs folder."""
        from . import diagnostics_ui

        diagnostics_ui.open_logs_folder()

    def start_recovery(self) -> None:
        """Mark this run, and offer back what a run that crashed had open."""
        from ..core import recovery

        try:
            left = recovery.leftovers()
            guard = recovery.Guard()
            guard.start()
        except OSError:
            return
        self.studio.recovery = guard
        guard.note(self.studio.project, self.studio.session.folder)
        if left:
            QTimer.singleShot(300, lambda: self._offer_recovery(left))

    def _offer_recovery(self, left) -> None:
        from ..core import recovery

        newest, older = left[0], left[1:]
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("Acapella Studio did not close properly")
        box.setText("Acapella Studio closed unexpectedly last time. Reopen what you were working on?")
        detail = newest.describe()
        if newest.snapshot is not None:
            detail += ".\nIt was never saved; Acapella Studio kept a copy of it, so reopen it and save it."
        else:
            detail += ".\nAutosave kept it up to date to within a few seconds."
        box.setInformativeText(detail)
        reopen = box.addButton("Reopen", QMessageBox.ButtonRole.AcceptRole)
        reopen.setToolTip("Open the song as it was when Acapella Studio last saved a copy of it")
        later = box.addButton("Not now", QMessageBox.ButtonRole.RejectRole)
        delete = None
        if newest.snapshot is not None:
            later.setToolTip("Leave it for now; Acapella Studio keeps the copy and asks again next time")
            delete = box.addButton("Delete the copy", QMessageBox.ButtonRole.DestructiveRole)
            delete.setToolTip("Throw the unsaved song away for good. This cannot be undone")
        else:
            later.setToolTip("Carry on without it. The song is safe in its folder: use File > Open")
        self._recovery_box = box
        box.exec()
        clicked = box.clickedButton()
        if clicked is reopen:
            try:
                self.studio.recover(newest)
            except Exception as exc:  # noqa: BLE001
                # The copy stays where it is, so the next launch can try again.
                QMessageBox.critical(
                    self, "Could not reopen the song",
                    "Acapella Studio could not reopen that song, so its saved copy has been "
                    f"left in place.\n\n{_reason(exc)}\n\nAcapella Studio will offer it again "
                    "next time it starts.")
                return
        elif newest.snapshot is None or (delete is not None and clicked is delete):
            recovery.discard(newest)
        # "Not now", Esc and the close box all keep an unsaved song's only copy.
        # Older leftovers are offered one launch at a time; only those with
        # nothing to lose (the song is saved in its own folder) are cleared.
        for other in older:
            if other.snapshot is None:
                recovery.discard(other)

    def _open_project(self) -> None:
        if not self._confirm_discard():
            return
        # A song is a folder, which a file picker does not make obvious: say so in
        # the title, and start where songs were last kept.
        recent = [r for r in getattr(self.studio.prefs, "recent_projects", []) or [] if r]
        start = str(Path(recent[0]).parent) if recent else str(songs_dir(create=True))
        folder = QFileDialog.getExistingDirectory(
            self, "Open a song: choose the song's folder (the one that holds song.acap)", start)
        if not folder:
            return
        try:
            self.studio.open_project(folder)
        except Exception as exc:  # noqa: BLE001
            _failed(self, "Could not open the song",
                    "Acapella Studio could not open that folder as a song.", exc,
                    "Check that the folder is an Acapella Studio song (it holds a file called song.acap) "
                    "and that you can read it. The song you had open is still open.")

    def _fill_recent_menu(self) -> None:
        """File > Open recent: the songs opened lately that are still there, newest first."""
        menu = self._recent_menu
        menu.clear()
        here = str(self.studio.session.folder or "")
        recents = [r for r in self.studio.prefs.existing_recent() if r != here][:RECENT_LIMIT]
        for path in recents:
            label = song_name_for(path).replace("&", "&&")
            action = menu.addAction(label, lambda p=path: self._start_card_chosen("open:" + p))
            action.setToolTip(path)
        if not recents:
            empty = menu.addAction("No other songs opened yet")
            empty.setToolTip("Songs you open or save are listed here, newest first")
            empty.setEnabled(False)

    def _save_project(self) -> bool:
        if self.studio.session.folder is None:
            return self._save_project_as()
        try:
            self.studio.save_project()
        except Exception as exc:  # noqa: BLE001 - any failure must be reported
            self._report_save_failure(exc)
            return False
        self.statusBar().showMessage("Saved", 2500)
        return True

    def _save_project_as(self) -> bool:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save song as", str(self._default_song_folder() / f"{self.studio.project.name}{PROJECT_SUFFIX}"),
            f"Acapella Studio song (*{PROJECT_SUFFIX})",
        )
        if not path:
            return False
        previous = self.studio.project.name
        # song_name_for strips the project suffix and nothing else: Path.stem
        # cut "Bach Cantata No. 4" down to "Bach Cantata No".
        self.studio.project.name = song_name_for(path)
        try:
            self.studio.save_project(path)
        except Exception as exc:  # noqa: BLE001
            self.studio.project.name = previous      # don't leave the rename behind
            self._report_save_failure(exc, path)
            return False
        self._refresh_all()
        return True

    @staticmethod
    def _default_song_folder() -> Path:
        """Documents/Acapella Studio/Songs: one folder for everything made in Acapella Studio, where people look for what
        they made -- not the root of Documents, and not the home folder, whose first screenful on
        Windows is .cache, .config and other dot-folders."""
        return songs_dir(create=True)

    def _report_save_failure(self, exc: Exception, path=None) -> None:
        """Say that a save failed, wherever it was asked from.

        Nothing caught these: on a drive that had been unplugged, Ctrl+S gave no
        error and no "Saved", so the user kept working believing the song was
        safe -- and from _confirm_discard the OSError escaped closeEvent through
        PySide's override boundary onto a stderr the shipped pythonw launcher
        does not have, leaving a window that refused to close and said nothing.
        """
        where = path or self.studio.session.folder
        QMessageBox.critical(
            self, "Could not save",
            f"The song was NOT saved.\n\n{exc}"
            + (f"\n\n{where}" if where else "")
            + "\n\nCheck the drive is connected and that you can write to that "
              "folder, then try again \u2014 or use File > Save as... to put the "
              "song somewhere else.",
        )

    def _import_midi(self, path: str = "", title: str = "", new_song: str = "") -> bool:
        """Import a MIDI score into the open song, or -- with ``new_song`` -- into a new
        song of that name. The new song is only made once the import screen is accepted:
        made first, cancelling the screen left the user in an empty song with theirs gone."""
        if not path:
            path, _ = QFileDialog.getOpenFileName(
                self, "Import a MIDI score", "", "MIDI (*.mid *.midi)"
            )
        if not path:
            return False
        try:
            dialog = MidiImportDialog(path, self, title=title)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(
                self, "Could not read that MIDI file",
                f"Acapella Studio could not read {Path(path).name}.\n\n{_reason(exc)}\n\n"
                "Check that it is a standard MIDI file (.mid), or export it again "
                "from the program that made it.")
            return False
        if dialog.exec() != dialog.DialogCode.Accepted:
            return False
        if new_song:
            self.studio.new_project(new_song)
        untitled = (self.studio.project.name or "Untitled Song") == "Untitled Song"
        self.studio.import_midi(
            path, dialog.selected_plans(),
            apply_presets=dialog.apply_presets(),
            make_sections=dialog.make_sections(),
            drums_to_beatbox=dialog.drums_to_beatbox(),
        )
        if untitled and title:
            # An untitled song took the file's name, and sheet music always arrives as "parts.mid":
            # the piece's own name instead.
            self.studio.project.name = title
            self._update_title()
        self.arrangement.zoom_to_fit()
        return True

    def _harmonize_to_new_tracks(self, track_id: str, beat=None) -> None:
        """Right-click a sung clip or track > Harmonize -> new tracks...: the Co-writer beside the arrangement,
        on that part (and the section under the clip), Harmonize run, Accept set to put the chosen harmony
        on new vocal tracks. Harmonies are tracks of their own, not voices stacked inside one take."""
        project = self.studio.project
        if project.track_by_id(track_id) is None:
            return
        self.arrangement._select_track(track_id)
        if beat is not None:
            section = project.section_at(float(beat))
            if section is not None:
                self._section_selected(section.id)
        panel = self._arrange_cowriter("harmonize")
        if panel is not None and hasattr(panel, "set_destination"):
            panel.set_destination("new")

    def _cowriter_scope(self) -> str:
        """Opened from its icon: the scope it was left on (Selected notes the first time, if Notes is open)."""
        if self.cowriter_dock is not None:
            return getattr(self.cowriter_dock.widget(), "scope", "section")
        return "notes" if self.tabs.currentWidget() is self.note_editor else "section"

    def _cowriter(self, intent: str | None = None) -> None:
        """Song > Co-writer / Harmonize selection, the Notes tab's ✦ Co-writer: the one Co-writer, on the
        notes selected in the Notes tab."""
        self.tabs.setCurrentWidget(self.note_editor)
        self._arrange_cowriter(intent, scope="notes")

    def _arrange_melody(self, clip_id: str = "") -> None:
        """Song > Arrange my melody... (or a take's right-click menu): see ui/arrange_wizard.py."""
        from .arrange_wizard import ArrangeWizard

        if self.studio.session.folder is None and not self._save_project_as():
            return
        if not clip_id:
            # From the Song menu: start on the take you have selected (or the selected track's
            # first take) rather than the first take in the song.
            from ..core import ai_voice as AV

            project = self.studio.project
            sung = {cid for _label, cid in AV.voice_takes(self.studio)}
            track_id = self.arrangement.selected_track_id()
            picks = [c for c in self.arrangement.lanes.selected_ids() if c in sung]
            picks += [c.id for c in project.clips if c.track_id == track_id and c.id in sung]
            clip_id = picks[0] if picks else ""
        wizard = ArrangeWizard(self.studio, self, clip_id=clip_id or "")
        wizard.exec()
        self._refresh_all()
        if wizard.placed:
            self.statusBar().showMessage(
                f"Arranged and sung: {', '.join(wizard.placed)}. Press Space to hear it.", 20000)

    def _train_ai_voice(self) -> None:
        from .voice_training import VoiceTrainingWizard

        VoiceTrainingWizard(self.studio, self).exec()

    def _make_ai_voice(self) -> None:
        from .ai_voice import MakeVoiceDialog

        MakeVoiceDialog(self.studio, self).exec()

    def _manage_ai_voices(self) -> None:
        from .voice_manager import ManageVoicesDialog

        ManageVoicesDialog(self.studio, self).exec()

    def _sing_ai_voice(self) -> None:
        """Hear the written parts sung in your own (AI) voice: each lands on its track as a take."""
        from .ai_voice import SingPartsDialog

        if self.studio.session.folder is None and not self._save_project_as():
            return
        dialog = SingPartsDialog(self.studio, self)
        if dialog.exec() == dialog.DialogCode.Accepted and dialog.placed:
            self._refresh_all()
            self.statusBar().showMessage(
                f"Sung in your voice: {', '.join(dialog.placed)}. Each is a take named \"AI voice\" on its "
                "track: solo a track to hear it.", 20000)

    def _import_sheet_music(self, score: str = "") -> None:
        """A PDF (read with optical music recognition) or MusicXML file -> MIDI -> the usual
        MIDI import screen, so the tracks can be checked and named before they come in."""
        from .sheet_import import SheetImportDialog

        dialog = SheetImportDialog(self, score=score)
        if dialog.exec() != dialog.DialogCode.Accepted or not dialog.midi_path:
            return
        if dialog.warnings:
            self.statusBar().showMessage(dialog.warnings, 20000)
        if self._import_midi(str(dialog.midi_path), Path(dialog.source).stem if dialog.source else ""):
            if dialog.bar_one_beat > 0:
                # A pickup: bar 1 starts after it, as on the page (MIDI cannot carry bar numbers)
                self.studio.set_bar_one(dialog.bar_one_beat)
            self._remember_score(dialog.source)

    def _open_from_library(self, title: str = "") -> bool:
        """File > Song library: pick a free piece and it becomes a new song through the ordinary import
        screen (one track per voice, words and repeats already in). ``title`` opens that piece directly
        (for tests and scripting)."""
        from ..core import library
        from .song_library import SongLibraryDialog

        if title:
            piece = next((p for p in library.load() if p.title == title), None)
            if piece is None:
                return False
        else:
            dialog = SongLibraryDialog(self)
            if dialog.exec() != dialog.DialogCode.Accepted or dialog.chosen is None:
                return False
            piece = dialog.chosen
        if not self._confirm_discard():
            return False
        if not self._import_midi(str(piece.midi_path), piece.title, new_song=piece.title):
            return False
        if piece.bar_one_beat > 0:
            self.studio.set_bar_one(piece.bar_one_beat)
        if piece.score_path is not None and piece.score_path.exists():
            self._remember_score(str(piece.score_path))
        self.studio.project.name = piece.title
        self._refresh_all()
        self.statusBar().showMessage(piece.credit(), 20000)
        return True

    def _song_from_sheet(self, score: str = "") -> bool:
        """Sheet music in, a sung song out: a new song, the score's parts on their tracks (checked on the
        MIDI import screen), saved under the score's name, then -- if there is an AI voice -- the tracks
        sung in it. Every step can be stopped; what is done so far stays."""
        from ..core import ai_voice as AV
        from .sheet_import import SheetImportDialog

        if not self._confirm_discard():
            return False
        dialog = SheetImportDialog(self, score=score)
        if dialog.exec() != dialog.DialogCode.Accepted or not dialog.midi_path:
            return False
        if not self._import_midi(str(dialog.midi_path), Path(dialog.source).stem if dialog.source else "",
                                 new_song="Untitled Song"):
            return False
        if dialog.bar_one_beat > 0:
            self.studio.set_bar_one(dialog.bar_one_beat)
        self._remember_score(dialog.source)
        self.studio.project.name = Path(dialog.source).stem if dialog.source else self.studio.project.name
        if dialog.warnings:
            self.statusBar().showMessage(dialog.warnings, 20000)
        if not self._save_project_as():
            return True
        if dialog.source.lower().endswith(".pdf") and getattr(self.studio.prefs, "claude_enabled", False)                 and self._ask_claude_check():
            self._claude_check(dialog.source)
        if AV.voice_problem() is None and self._ask_sing_now():
            self._sing_ai_voice()
        return True

    #: Replaced in tests, which cannot click a message box.
    def _ask_claude_check(self) -> bool:
        return QMessageBox.question(
            self, "Check with Claude?",
            "Have Claude read the sheet music and check every track as it was read? It lists anything that "
            "differs and you choose what to correct (a few minutes for a long score).") ==             QMessageBox.StandardButton.Yes

    #: Replaced in tests, which cannot click a message box.
    def _ask_sing_now(self) -> bool:
        from ..core import ai_voice as AV

        voices = AV.list_voices()
        text = ("The tracks are in. Sing them in your AI voice now?" if voices else
                "The tracks are in. Make your AI voice now (10-20 seconds of you singing) and hear "
                "them sung in it?")
        return QMessageBox.question(self, "Sing the tracks?", text) == QMessageBox.StandardButton.Yes

    def _import_recording(self, audio: str = "") -> None:
        """A recording in, a new song out: one track per singer (see core/from_recording.py)."""
        from .recording_import import RecordingImportDialog

        if not self._confirm_discard():
            return
        dialog = RecordingImportDialog(self.studio, self, audio=audio)
        if dialog.exec() != dialog.DialogCode.Accepted:
            return
        self._refresh_all()
        self.arrangement.zoom_to_fit()
        self.statusBar().showMessage(f"Imported: {dialog.summary}", 15000)

    def _export(self) -> None:
        if self.studio.session.folder is None and not self._save_first(
                "Export saves the song first, then makes the audio file."):
            return
        ExportDialog(self.studio, self).exec()

    def _save_first(self, why: str) -> bool:
        """Ask before a Save As box appears out of nowhere (Record, Export), and say why."""
        answer = QMessageBox.question(
            self, "Save your song first", "Save the song first?\n\n" + why,
            QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Save,
        )
        return answer == QMessageBox.StandardButton.Save and self._save_project_as()

    def _midi_settings(self) -> None:
        from .midi_panel import MidiDialog

        MidiDialog(self.studio, self).exec()
        self.arrangement.refresh()

    def _audio_settings(self) -> None:
        AudioSettingsDialog(self.studio, self).exec()

    def _force_render(self) -> None:
        self.studio.renderer.invalidate()
        self.studio.request_render("full re-render")

    def _undo(self) -> None:
        if self.studio.recording:
            self.statusBar().showMessage("Stop recording before undoing", 3000)
            return
        self._settle_pending_edits()
        self.studio.undo()                  # emits "project", which refreshes everything

    def _redo(self) -> None:
        if self.studio.recording:
            self.statusBar().showMessage("Stop recording before redoing", 3000)
            return
        self._settle_pending_edits()
        self.studio.redo()

    def _settle_pending_edits(self) -> None:
        """A Pitch note slider commits 350 ms after the hand stops. Ctrl+Z inside that wait undid the
        step *before* it and then threw the slider move away: two things gone, neither the one meant.
        Commit it first, so Ctrl+Z takes back the move just made."""
        flush = getattr(self.pitch_editor, "_flush_sliders", None)
        if flush is not None:
            flush()

    # ------------------------------------------------------------------
    #: Replaced in tests, which cannot click a message box. Returns "keep",
    #: "discard" or "cancel".
    close_take_prompt = None

    def _prompt_open_take(self) -> str:
        box = QMessageBox(self)
        box.setWindowTitle("Still recording")
        box.setText("A take is still being recorded.")
        box.setInformativeText(
            "Finish the take and keep it, or throw it away? Closing without "
            "finishing it would lose the recording."
        )
        keep = box.addButton("Finish the take", QMessageBox.ButtonRole.AcceptRole)
        keep.setToolTip("Stop recording, keep the take, then close")
        drop = box.addButton("Discard the take", QMessageBox.ButtonRole.DestructiveRole)
        drop.setToolTip(
            "Throw the take away. Its audio is moved to the project's "
            "audio/discarded folder, not deleted"
        )
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(keep)
        box.exec()
        clicked = box.clickedButton()
        if clicked is drop:
            return "discard"
        if clicked is keep:
            return "keep"
        return "cancel"

    def _settle_open_take(self) -> bool:
        """Finish or throw away a take that is still running. False cancels.

        Asked before anything else on the way out, because the take has to be
        in the project before the save decides what to write.
        """
        if not self.studio.recording:
            return True
        choice = (self.close_take_prompt or self._prompt_open_take)()
        if choice == "cancel":
            return False
        try:
            self.studio.finish_recording()
        except EngineError as exc:
            QMessageBox.warning(self, "Recording", str(exc))
        if choice == "discard":
            self.studio.discard_last_take()
        else:
            # "Keep this take?" cannot be asked -- the app quits with this
            # window -- so the take is simply kept, and the queued ask dropped.
            self.studio.last_take = None
        return True

    def _save_after_shutdown(self) -> None:
        """Write anything closing the audio down produced.

        Belt and braces behind _settle_open_take: stop() is also what finishes a
        punch-out the 33 ms timer has not serviced yet, and whatever it changes
        lands after _confirm_discard has already decided. Skipped when the user
        answered Discard -- that answer still stands.
        """
        session = self.studio.session
        if not (self._wants_save and session.dirty and session.folder is not None):
            return
        try:
            self.studio.save_project()
        except Exception as exc:  # noqa: BLE001
            self._report_save_failure(exc)

    def _tab_toggles_mixer(self, focus) -> bool:
        """Tab means Editor <-> Mixer only in this window, outside text fields and dialogs, and not
        while the co-writer offers ghost notes (Tab accepts them there)."""
        if focus is None or not isinstance(focus, QWidget) or focus.window() is not self:
            return False
        if isinstance(focus, TYPING_WIDGETS):
            return False
        return not getattr(focus, "ghost", None)

    def eventFilter(self, watched, event):
        """Stand the transport's plain keys down while something is being typed.

        Play / pause, Stop, Record and the rest are ApplicationShortcuts, so
        Return in the count-in box stopped the transport instead of committing
        the number and a space typed nothing. Accepting the ShortcutOverride is
        Qt's own way for the focus widget to claim a key; doing it here fixes
        every text field at once instead of one widget at a time.
        """
        if (event.type() == QEvent.Type.KeyPress and event.key() == Qt.Key.Key_Tab
                and not event.modifiers() and watched is QApplication.focusWidget()
                and self._tab_toggles_mixer(watched)):
            self._toggle_mixer()
            return True
        if (event.type() == QEvent.Type.ShortcutOverride
                and not (event.modifiers() & COMMAND_MODIFIERS)
                and (isinstance(QApplication.focusWidget(), TYPING_WIDGETS)
                     or isinstance(watched, TYPING_WIDGETS))):
            event.accept()
            return True
        return super().eventFilter(watched, event)

    def closeEvent(self, event) -> None:
        # The take first, before anything can decide what to save. shutdown()
        # -> stop() -> finish_recording() writes the take and its clip into the
        # project *after* the save has happened and after the autosave timer has
        # been stopped, so closing the window during a take lost the recording
        # outright: the WAV was left in audio/ with nothing in song.acap
        # pointing at it, and reopening the project showed 0 takes.
        if not self._settle_open_take():
            event.ignore()
            return
        if not self._confirm_discard():
            event.ignore()
            return
        self._timer.stop()
        try:
            self._save_layout()
        except Exception:  # noqa: BLE001 - never stop a close over the layout
            pass
        if self.assistant_dock is not None:
            self.assistant_dock.widget().shutdown()
        self.studio.shutdown()
        self._save_after_shutdown()
        if self.studio.recovery is not None:
            self.studio.recovery.stop()           # a clean exit: nothing to offer next time
        application = QApplication.instance()
        if application is not None:
            application.removeEventFilter(self)
        super().closeEvent(event)
