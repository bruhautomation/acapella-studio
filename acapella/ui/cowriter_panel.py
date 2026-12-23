"""The co-writer, docked beside the piano roll (Notes tab): ideas as ghost notes you hear before you keep.

How it works -- like a producer sitting next to you:

1. **Point at the bars**: select some notes (or leave the playhead in a section). The panel says what it is
   working on ("Lead · bars 3–4").
2. **Pick what you want**: one click on Harmonize, Continue, Variation, Answer, Reharmonize, Bassline, Rhythm,
   Fill / pickup or Ending. Words in the box steer it ("darker", "more like barbershop", "fewer notes").
3. **Three ideas** arrive as cards A / B / C, each with a one-line label. The chosen one shows as see-through
   ghost notes in the roll (new parts in their own labelled colours); the arrow keys or a click move between
   them. Nothing in the song changes yet.
4. **Hear it**: ▶ on a card (or Space) plays the idea with the rest of the song -- or alone (Solo) -- looping
   the bars if you like. It starts at once: the audio is ready before you press Play.
5. **Say where it goes**: the line above Accept says exactly what will happen ("→ new track 'Alto'",
   "→ replaces bars 5–8 on Lead", "→ merges into Bass"); the menu beside it changes that.
6. **Accept** writes it in one undo step; **Reject** clears the ghosts; **More like this** asks for three more
   in the same vein.

The notes are written by the theory engine (acapella/compose/coassist.py); Claude only ever directs, when the
box holds words the code does not understand and you ask it to.
"""
from __future__ import annotations

import threading
import time

from PySide6.QtCore import QObject, QSize, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ..compose import coassist as CA
from . import theme

try:
    from .icons import icon as _icon
except Exception:  # noqa: BLE001
    _icon = None

#: Ghost lanes' colours (a new part each), drawn see-through in the roll.
LANE_COLOURS = ("#f5b84a", "#5fb3f0", "#c58af0", "#7fd17a", "#f07a7a")
HOVER_MS = 220


class _Relay(QObject):
    directed = Signal(int, object, str)          # serial, suggestion or None, error
    project = Signal()                           # another song was opened (or the old one undone away)


class _Card(QFrame):
    """One suggestion: its letter, its label, and a play button."""
    clicked = Signal(int)
    play = Signal(int)
    hovered = Signal(int, bool)

    def __init__(self, index: int, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.index = index
        self.setProperty("role", "card")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        row = QHBoxLayout(self)
        row.setContentsMargins(8, 6, 6, 6)
        self.letter = QLabel("ABCDEF"[index])
        self.letter.setProperty("role", "badge")
        self.letter.setFixedSize(26, 26)
        self.letter.setAlignment(Qt.AlignmentFlag.AlignCenter)
        row.addWidget(self.letter)
        col = QVBoxLayout()
        col.setSpacing(0)
        self.title = QLabel("")
        self.title.setProperty("role", "title")
        self.detail = QLabel("")
        self.detail.setProperty("role", "caption")
        col.addWidget(self.title)
        col.addWidget(self.detail)
        row.addLayout(col, 1)
        self.play_button = QPushButton()
        self.play_button.setAccessibleName(f"Play idea {self.letter.text()}")
        self.play_button.setToolTip(f"Hear idea {self.letter.text()} in the song (Space)")
        if _icon is not None:
            self.play_button.setIcon(_icon("play", theme.TEXT))
        else:
            self.play_button.setText("▶")
        self.play_button.setMinimumWidth(30)            # its own padding decides, never clipped
        self.play_button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.play_button.clicked.connect(lambda: self.play.emit(self.index))
        row.addWidget(self.play_button)

    def show_suggestion(self, s: CA.Suggestion | None, selected: bool) -> None:
        self.setVisible(s is not None)
        if s is None:
            return
        self.title.setText(s.label)
        m = s.metrics
        if s.drums:
            detail = f"{m.get('hits', 0)} hits"
        else:
            # Plain words on the card; the theory numbers are in its tooltip.
            voices = len(s.lanes)
            notes = sum(len(lane.notes) for lane in s.lanes)
            detail = (f"{voices} voices · {notes} notes" if voices > 1 else f"{notes} notes")
        self.detail.setText(detail)
        stats = ""
        if "chord_tone_share" in m:
            stats = (f"\n\nChord tones {m['chord_tone_share']:.0%}, parallel fifths/octaves "
                     f"{m['parallels_per_bar']} per bar.")
        elif "step_share" in m:
            stats = f"\n\n{m['step_share']:.0%} of the moves are by step."
        self.setToolTip(s.why + stats)
        self.setProperty("selected", selected)
        self.setStyleSheet(f"QFrame[role='card'] {{ border: 2px solid {theme.c(theme.PLAYHEAD).name()}; }}"
                           if selected else "")

    def mousePressEvent(self, event) -> None:  # noqa: N802
        self.clicked.emit(self.index)
        super().mousePressEvent(event)

    def enterEvent(self, event) -> None:  # noqa: N802
        self.hovered.emit(self.index, True)
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self.hovered.emit(self.index, False)
        super().leaveEvent(event)


class CowriterPanel(QFrame):
    def __init__(self, studio, editor, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.studio, self.editor = studio, editor
        self.setProperty("role", "panel")
        # As wide as its own controls need (chips, cards, the Accept row) at this display's scale --
        # never a fixed width, which clipped its buttons at 150% -- and never narrower than a card.
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.request: CA.Request | None = None
        self.suggestions: list[CA.Suggestion] = []
        self.chosen = 0
        self.intent = "harmonize"
        self._hover: int | None = None
        self._audio_cache: dict[tuple, object] = {}
        self._audio_of = None                  # the state of the song those were made from
        self._serial = 0
        self._cancel: threading.Event | None = None
        self.last_preview_ms: float | None = None
        self._relay = _Relay()
        self._relay.directed.connect(self._directed)
        # Ideas belong to the song they were made for: once another project object is loaded (a song
        # opened, or an undo that swapped it), they are dropped. "project" is also emitted for
        # ordinary edits, so it is the identity that decides.
        self._made_for = None
        self._relay.project.connect(self._project_changed)
        relay = self._relay

        def forward(event, *_a):
            if event == "project":
                try:
                    relay.project.emit()
                except RuntimeError:                 # the panel is gone
                    pass
        studio.subscribe(forward)
        self.destroyed.connect(lambda *_a, s=studio, f=forward: s.unsubscribe(f))

        # The body scrolls and Accept / Reject stay pinned underneath. Laid out
        # in one column, three idea cards made the panel ~600 px tall: at
        # 1600x900 that pushed Accept -- and the window's status bar -- off the
        # bottom of the screen, so an idea could be heard but never kept.
        from PySide6.QtWidgets import QScrollArea

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea, QScrollArea > QWidget > QWidget { background: transparent; }")
        body = QWidget()
        scroll.setWidget(body)
        outer.addWidget(scroll, 1)
        self.body_scroll = scroll
        self._body = body
        root = QVBoxLayout(body)
        root.setContentsMargins(10, 10, 10, 6)
        root.setSpacing(8)
        title = QLabel("Co-writer")
        title.setProperty("role", "panel-title")
        from .ai_notes import InfoBadge

        head = QHBoxLayout()
        head.setContentsMargins(0, 0, 0, 0)
        head.addWidget(title)
        head.addStretch(1)
        head.addWidget(InfoBadge("cowriter", self, "ⓘ"))
        root.addLayout(head)
        # What the ideas are for: the selected notes of one track, or a whole section across every track.
        self.scope_row = QWidget()
        scope = QHBoxLayout(self.scope_row)
        scope.setContentsMargins(0, 0, 0, 0)
        scope.setSpacing(4)
        self.scope_buttons: dict[str, QPushButton] = {}
        for key, name, tip in (
                ("notes", "Selected notes", "Ideas for the notes selected in the Notes tab (one track). With "
                                            "none selected: that track's section at the playhead."),
                ("section", "Whole section", "Ideas for the selected section (or the loop), written across "
                                             "your tracks and drawn in the song.")):
            b = QPushButton(name)
            b.setCheckable(True)
            b.setProperty("role", "chip")
            b.setToolTip(tip)
            b.clicked.connect(lambda _c=False, k=key: self.set_scope(k))
            scope.addWidget(b, 1)
            self.scope_buttons[key] = b
        root.addWidget(self.scope_row)
        self.scope_row.setVisible(hasattr(editor, "set_scope") and getattr(editor, "notes", None) is not None)
        self.where = QLabel("")
        self.where.setProperty("role", "dim")
        self.where.setWordWrap(True)
        self.where.setToolTip("What the ideas are for: the selected notes, or the section at the playhead.")
        root.addWidget(self.where)

        grid = QGridLayout()
        grid.setSpacing(4)
        self.chips: dict[str, QPushButton] = {}
        for k, (key, name, tip) in enumerate(CA.INTENTS):
            chip = QPushButton(name)
            chip.setCheckable(True)
            chip.setToolTip(tip)
            chip.setProperty("role", "chip")
            chip.setMinimumHeight(28)
            chip.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
            chip.clicked.connect(lambda _c=False, key=key: self.run(key))
            grid.addWidget(chip, k // 3, k % 3)
            self.chips[key] = chip
        root.addLayout(grid)

        words = QHBoxLayout()
        self.text = QLineEdit()
        self.text.setPlaceholderText("darker, barbershop, fewer notes… then Enter")
        self.text.setToolTip("Steer the ideas in words: a style (barbershop, jazz, hymn…), darker / brighter, "
                             "higher / lower, fewer notes / busier. Press Enter to try again with them. Words it "
                             "does not know: for Harmonize and New chords, an Ask Claude button appears so Claude "
                             "can direct the engine (uses your Claude plan).")
        self.text.returnPressed.connect(lambda: self.run(self.intent))
        words.addWidget(self.text, 1)
        self.ask_button = QPushButton("Ask Claude")
        self.ask_button.setProperty("role", "ghost")
        self.ask_button.setToolTip("Words the co-writer did not understand: Claude directs (style, energy, chords) "
                                   "and the engine still writes the notes. Uses your Claude plan.")
        self.ask_button.setVisible(False)
        self.ask_button.clicked.connect(self._ask_claude)
        words.addWidget(self.ask_button)
        root.addLayout(words)

        self.status = QLabel("Select notes, then pick an idea.")
        self.status.setProperty("role", "dim")
        self.status.setWordWrap(True)
        root.addWidget(self.status)

        self.cards: list[_Card] = []
        for i in range(3):
            card = _Card(i, self)
            card.clicked.connect(self.choose)
            card.play.connect(self._play_card)
            card.hovered.connect(self._hovered)
            card.setVisible(False)
            root.addWidget(card)
            self.cards.append(card)

        listen = QHBoxLayout()
        self.play_button = QPushButton("Play")
        self.play_button.setToolTip("Hear the chosen idea with the rest of the song (Space). Again to stop.")
        if _icon is not None:
            self.play_button.setIcon(_icon("play", theme.TEXT))
        self.play_button.clicked.connect(self.toggle_play)
        self.solo = QPushButton("Solo")
        self.solo.setCheckable(True)
        self.solo.setToolTip("Hear the idea on its own, without the song. Off (the usual): every part "
                             "plays together, the new idea with everything already there")
        self.solo.toggled.connect(lambda _on: self._replay())
        self.loop = QPushButton("Loop")
        self.loop.setCheckable(True)
        self.loop.setChecked(True)
        self.loop.setToolTip("Repeat the bars while you listen")
        self.loop.toggled.connect(lambda _on: self._replay())
        for w in (self.play_button, self.solo, self.loop):
            listen.addWidget(w)
        root.addLayout(listen)

        self.destination_text = QLabel("")
        self.destination_text.setWordWrap(True)
        self.destination_text.setToolTip("Exactly where Accept puts the chosen idea. Change it in the menu.")
        root.addWidget(self.destination_text)
        dest_row = QHBoxLayout()
        lab = QLabel("Goes to")
        lab.setProperty("role", "dim")
        dest_row.addWidget(lab)
        self.destination = QComboBox()
        self.destination.setToolTip("New track: a new part for it. Replace selection: it takes the place of the "
                                    "notes in these bars. Merge: added to the part, replacing only the notes "
                                    "it overlaps.")
        self.destination.currentIndexChanged.connect(self._destination_changed)
        dest_row.addWidget(self.destination, 1)
        root.addLayout(dest_row)

        actions = QHBoxLayout()
        self.accept_button = QPushButton("Accept")
        self.accept_button.setProperty("role", "primary")
        self.accept_button.setToolTip("Write the chosen idea where it says above (Return). Edit > Undo takes it back.")
        self.accept_button.clicked.connect(self.accept)
        self.reject_button = QPushButton("Reject")
        self.reject_button.setToolTip("Clear the ideas; nothing in the song changes (Esc)")
        self.reject_button.clicked.connect(self._rejected)
        self.more_button = QPushButton("More like this")
        self.more_button.setToolTip("Three more ideas in the same vein as the chosen one")
        self.more_button.clicked.connect(self.more_like_this)
        for w in (self.accept_button, self.reject_button, self.more_button):
            actions.addWidget(w)
        root.addStretch(1)
        foot = QWidget()
        foot.setLayout(actions)
        actions.setContentsMargins(10, 6, 10, 10)
        outer.addWidget(foot)
        self._hover_timer = QTimer(self)
        self._hover_timer.setSingleShot(True)
        self._hover_timer.timeout.connect(self._hover_now)
        for key, b in self.scope_buttons.items():
            b.setChecked(key == self.scope)
        self._update()

    #: The narrowest a card reads at 100 %, in font heights (about 300 px at 100 %).
    MIN_EMS = 19

    def minimumSizeHint(self):  # noqa: N802 - Qt naming
        hint = super().minimumSizeHint()
        floor = self.MIN_EMS * self.fontMetrics().height()
        return QSize(max(hint.width(), floor), hint.height())

    def sizeHint(self):  # noqa: N802 - Qt naming
        hint = super().sizeHint()
        return QSize(max(hint.width(), self.minimumSizeHint().width()), hint.height())

    # ------------------------------------------------------------------ what we work on
    @property
    def scope(self) -> str:
        return getattr(self.editor, "scope", "notes")

    def set_scope(self, scope: str) -> None:
        """Selected notes or Whole section. Ideas for the other scope are dropped (nothing was written)."""
        if hasattr(self.editor, "set_scope"):
            if scope != self.scope:
                self.discard()
                self.editor.set_scope(scope)
        for key, b in self.scope_buttons.items():
            b.setChecked(key == self.scope)
        self._show_where()

    def part_changed(self) -> None:
        """Another track opened in the Notes tab: ideas for the old one's notes no longer apply."""
        if self.scope == "notes":
            self.discard()
        self._show_where()

    @property
    def part_id(self) -> str:
        part = getattr(self.editor.canvas, "part", None)
        return part.id if part is not None else ""

    def _selected_ids(self) -> set[str]:
        return set(getattr(self.editor.canvas, "selected", set()) or ())

    def refresh(self) -> None:
        self._show_where()

    def _show_where(self) -> None:
        part = getattr(self.editor.canvas, "part", None)
        if part is None:
            self.where.setText(getattr(self.editor, "empty_hint", "Open a track with notes."))
            return
        tm = self.studio.project.score.tempo_map
        sel = [n for n in part.notes if n.id in self._selected_ids()]
        track = self.studio.track_for_part(part.id)
        name = track.name if track else part.name
        if sel:
            a = min(n.start_beat for n in sel)
            b = max(n.end_beat for n in sel)
            span = getattr(self.editor, "span_text", None)
            self.where.setText(span() if span else
                               f"{name} · {CA._bar_span(self.studio.project, a, b)} ({len(sel)} notes)")
        else:
            beat = float(self.studio.position_beat)
            sec = self.studio.project.section_at(beat) if hasattr(self.studio.project, "section_at") else None
            self.where.setText(f"{name} · {sec.name if sec else 'the 4 bars from bar ' + str(tm.beat_to_bar(beat)[0] + 1)}")

    # ------------------------------------------------------------------ asking
    def _drop_claude(self) -> None:
        """A Claude reply still on its way no longer belongs to what is shown: stop it, and make sure
        it is ignored if it lands anyway."""
        self._serial += 1
        if self._cancel is not None:
            self._cancel.set()
            self._cancel = None
        self.ask_button.setEnabled(True)

    def _project_changed(self) -> None:
        if self._made_for is not None and self.studio.project is not self._made_for:
            self.discard()

    def run(self, intent: str, quiet: bool = False, request: CA.Request | None = None) -> bool:
        """Three ideas for ``intent`` on the selection (or the section at the playhead). True if any came."""
        self._drop_claude()
        self.intent = intent
        for key, chip in self.chips.items():
            chip.setChecked(key == intent)
        self._stop_preview()
        if not self.part_id:
            self._say(getattr(self.editor, "empty_hint", "Open a track with notes first."), warn=True)
            return False
        try:
            req = request or CA.request_for(self.studio.project, self.part_id, intent, self._selected_ids(),
                                            float(self.studio.position_beat), self.text.text())
            t0 = time.perf_counter()
            found = CA.suggest(self.studio.project, req)
            ms = (time.perf_counter() - t0) * 1000
        except CA.CoassistError as exc:
            self._say(str(exc), warn=True)
            self.suggestions = []
            self._update()
            return False
        self.request, self.suggestions, self.chosen = req, found, 0
        self._made_for = self.studio.project
        self._audio_cache.clear()
        wish = CA.read_text(req.text)
        heard = ("; ".join(wish.understood) + ". ") if wish.understood else ""
        self.ask_button.setVisible(bool(wish.unknown) and intent in ("harmonize", "reharmonize"))
        if wish.unknown:
            heard = f"Didn't catch “{wish.unknown}”. "
        if not found:
            self._say(heard + "No ideas fit these bars: select a few more notes.", warn=True)
        else:
            note = getattr(self.editor, "ideas_note", None)
            tail = note(found[0], self.destination_key()) if note else "← → to compare, Space to hear."
            self._say(f"{heard}{len(found)} ideas in {ms:.0f} ms. {tail}")
        self._fill_destinations()
        self._update()
        self._prepare_audio()
        self.setFocus()
        if found:
            # The ideas are what you came for: bring the cards into view, not the buttons above them.
            from PySide6.QtCore import QTimer

            last = self.cards[min(len(found), len(self.cards)) - 1]
            QTimer.singleShot(0, lambda: self.body_scroll.ensureWidgetVisible(last, 0, 8))
        return bool(found)

    def more_like_this(self) -> bool:
        s = self.current()
        if s is None or self.request is None:
            return False
        return self.run(self.intent, request=CA.more_like(self.studio.project, self.request, s))

    def _ask_claude(self) -> None:
        if self.request is None:
            return
        self._serial += 1
        serial, req = self._serial, self.request
        self._cancel = cancel = threading.Event()
        self.ask_button.setEnabled(False)
        self._say("Asking Claude to direct…")

        def work():
            try:
                s = CA.directed(self.studio.project, req, self.studio.prefs, cancel=cancel)
                self._relay.directed.emit(serial, s, "")
            except Exception as exc:  # noqa: BLE001
                self._relay.directed.emit(serial, None, str(exc))
        threading.Thread(target=work, daemon=True).start()

    def _directed(self, serial: int, s, error: str) -> None:
        if serial != self._serial:
            return                    # a late reply to ideas since replaced, kept or rejected
        self.ask_button.setEnabled(True)
        self._cancel = None
        if s is None:
            self._say(error or "Claude did not answer.", warn=True)
            return
        self.suggestions = [s] + self.suggestions[:2]
        self.chosen = 0
        self._audio_cache.clear()
        self._say("Claude directed idea A; the engine wrote it.")
        self._fill_destinations()
        self._update()
        self._prepare_audio()

    # ------------------------------------------------------------------ choosing
    def current(self) -> CA.Suggestion | None:
        return self.suggestions[self.chosen] if 0 <= self.chosen < len(self.suggestions) else None

    def choose(self, index: int) -> None:
        if not 0 <= index < len(self.suggestions):
            return
        playing = self._preview_playing()
        self.chosen = index
        self._fill_destinations()
        self._update()
        if playing:
            self.play()

    def step(self, delta: int) -> None:
        if self.suggestions:
            self.choose((self.chosen + delta) % len(self.suggestions))

    def _hovered(self, index: int, inside: bool) -> None:
        self._hover = index if inside else None
        if inside:
            self._hover_timer.start(HOVER_MS)
        else:
            self._hover_timer.stop()
            self._show_ghost(self.current())
            if self._preview_playing():
                self.play()

    def _hover_now(self) -> None:
        if self._hover is None or not 0 <= self._hover < len(self.suggestions):
            return
        s = self.suggestions[self._hover]
        self._show_ghost(s)
        self.play(s)

    # ------------------------------------------------------------------ ghosts
    def _show_ghost(self, s: CA.Suggestion | None) -> None:
        canvas = self.editor.canvas
        if hasattr(canvas, "set_ghost_lanes"):
            # Docked beside the arrangement: each lane's ghost goes on the track it would land on.
            canvas.set_ghost_lanes(s, LANE_COLOURS)
            return
        if s is None:
            canvas.set_ghost([])
            return
        ghosts = []
        own = self.studio.track_for_part(self.part_id)
        for k, lane in enumerate(s.lanes):
            label = lane.name if not (own and lane.target_track_id == own.id) else ""
            colour = LANE_COLOURS[k % len(LANE_COLOURS)] if label else ""
            ghosts += [(a, b, p, v, label, colour) for a, b, p, v, _syl in lane.notes]
        canvas.set_ghost(ghosts)

    # ------------------------------------------------------------------ hearing
    def _key_for(self, s: CA.Suggestion) -> tuple:
        return (id(s), self.solo.isChecked(), self.destination_key())

    def _audio_for(self, s: CA.Suggestion):
        key = self._key_for(s)
        # The song may have been edited or a part muted since: Play would sound the old mix.
        now = getattr(self.studio, "_render_generation", 0)
        if now != self._audio_of:
            self._audio_cache.clear()
            self._audio_of = now
        if key not in self._audio_cache:
            studio = self.studio
            sr = int(getattr(studio.renderer, "sample_rate", 44100) or 44100)
            tm = studio.project.score.tempo_map
            song = None if self.solo.isChecked() else self._song_audio(s, sr)
            self._audio_cache[key] = (CA.preview_audio(s, tm, sr, s.start, s.end, song_mix=song,
                                                       song_start_frame=0, solo=self.solo.isChecked()), sr)
        return self._audio_cache[key]

    def _song_audio(self, s: CA.Suggestion, sr: int):
        """Everything else in the song for the idea's bars, mono: what is recorded plus every written
        part, so Play hears all the parts together and not only the new ones.

        The recordings come from the Python engine's rendered mix, or (the real-time engine keeps no
        mix here) a render from the engine. Written parts with nothing recorded over them are added
        through the guide synth -- the server's render leaves the guide out, so before this a song of
        written parts previewed as the new idea alone."""
        import numpy as np

        studio = self.studio
        project = studio.project
        tm = project.score.tempo_map
        t0 = tm.beat_to_time(s.start)
        frame = int(round(t0 * sr))
        length = max(1, int((tm.beat_to_time(s.end) - t0) * sr))
        replacing = {lane.target_track_id for lane in s.lanes if lane.target_track_id} \
            if self.destination_key() == "replace" else set()
        cache_key = ("song", s.start, s.end, tuple(sorted(replacing)))
        if cache_key in self._audio_cache:
            return self._audio_cache[cache_key]

        engine = studio.engine
        out = np.zeros(length, dtype=np.float32)
        have_mix = False
        guide_in_mix = False
        raw = None if getattr(engine, "realtime", False) else getattr(engine, "_mix", None)
        if raw is not None and len(raw) > 1:
            piece = np.asarray(raw[frame:frame + length], dtype=np.float32)
            if piece.ndim == 2:
                piece = piece.mean(axis=1)
            out[:len(piece)] += piece
            have_mix = True
            guide_in_mix = bool(getattr(project.settings, "guide_tones_enabled", False))
        elif hasattr(engine, "render_frames"):
            try:
                piece = np.asarray(engine.render_frames(frame, length, sr), dtype=np.float32)
                if piece.ndim == 2:
                    piece = piece.mean(axis=1)
                out[:len(piece)] += piece[:length]
                have_mix = True
            except Exception:  # noqa: BLE001 - no engine render: the written parts still play
                have_mix = False

        renderer = studio.renderer
        written = np.zeros(length, dtype=np.float32)
        try:
            from ..dsp.analysis import midi_to_hz
            from ..dsp.render import Renderer as _R

            for track in project.tracks:
                if track.id in replacing or not project.audible(track):
                    continue
                part = project.part_for_track(track)
                if part is None or not part.notes:
                    continue
                if guide_in_mix and getattr(track, "guide_enabled", False):
                    continue                                   # the mix already sounds this part
                spans = renderer.recorded_spans(track.id) if have_mix else []
                for note in part.notes:
                    if note.end_beat <= s.start or note.start_beat >= s.end:
                        continue
                    if spans and _R._mostly_covered(note.start_beat, note.end_beat, spans):
                        continue                               # the recording is in the mix
                    i = int((tm.beat_to_time(max(note.start_beat, s.start)) - t0) * sr)
                    j = min(length, int((tm.beat_to_time(min(note.end_beat, s.end)) - t0) * sr))
                    if j - i >= 8:
                        written[i:j] += _R._guide_note(float(midi_to_hz(int(note.pitch))), j - i, sr, 0, j - i)
        except Exception:  # noqa: BLE001 - preview is best effort
            pass
        peak = float(np.max(np.abs(written))) if written.size else 0.0
        if peak > 0:
            out += written * (0.45 / peak)
        song = out if (have_mix or peak > 0) else None
        self._audio_cache[cache_key] = song
        return song

    def _prepare_audio(self) -> None:
        """Build every card's audio now, so Play starts at once."""
        for s in self.suggestions:
            try:
                self._audio_for(s)
            except Exception:  # noqa: BLE001 - preview is best effort
                pass

    def _preview_playing(self) -> bool:
        pb = self.studio.playback
        return pb.source is not None and pb.source.meta.get("cowriter") and pb.source.playing

    def play(self, s: CA.Suggestion | None = None) -> float:
        """Play an idea (default: the chosen one) in the song. Returns the ms from the call to sound."""
        s = s or self.current()
        if s is None:
            return 0.0
        t0 = time.perf_counter()
        audio, sr = self._audio_for(s)
        pb = self.studio.playback
        pb.load_source(f"Co-writer: {s.label}", audio, sr, loop=self.loop.isChecked(), cowriter=True)
        pb.play_source(0.0)
        self.last_preview_ms = (time.perf_counter() - t0) * 1000
        self.play_button.setText("Stop")
        return self.last_preview_ms

    def _play_card(self, index: int) -> None:
        if index == self.chosen and self._preview_playing():
            self._stop_preview()
            return
        self.choose(index)
        self.play()

    def toggle_play(self) -> None:
        if self._preview_playing():
            self._stop_preview()
        else:
            self.play()

    def _replay(self) -> None:
        if self._preview_playing():
            self.play()

    def _stop_preview(self) -> None:
        pb = self.studio.playback
        if pb.source is not None and pb.source.meta.get("cowriter"):
            pb.unload_source()
        self.play_button.setText("Play")

    # ------------------------------------------------------------------ where it goes
    def _fill_destinations(self) -> None:
        s = self.current()
        self.destination.blockSignals(True)
        self.destination.clear()
        if s is not None:
            for key, name in CA.destinations(s):
                self.destination.addItem(name, key)
            keys = [self.destination.itemData(i) for i in range(self.destination.count())]
            want = CA.default_destination(s, self.studio.project)
            self.destination.setCurrentIndex(keys.index(want) if want in keys else 0)
        self.destination.blockSignals(False)
        self._show_destination()

    def destination_key(self) -> str:
        return self.destination.currentData() or "new"

    def set_destination(self, key: str) -> None:
        keys = [self.destination.itemData(i) for i in range(self.destination.count())]
        if key in keys:
            self.destination.setCurrentIndex(keys.index(key))

    def _destination_changed(self, _i: int) -> None:
        self._show_destination()
        self._replay()                               # Replace drops the old part from what Play hears
        if hasattr(self.editor.canvas, "set_ghost_lanes"):
            self._show_ghost(self.current())         # the arrangement draws ideas where they will go

    def _show_destination(self) -> None:
        s = self.current()
        self.destination_text.setText(CA.describe_destination(self.studio.project, s, self.destination_key())
                                      if s else "")

    # ------------------------------------------------------------------ keeping
    def accept(self) -> list[str]:
        s = self.current()
        if s is None:
            return []
        self._stop_preview()
        from . import hints

        hints.used("cowriter")
        self._drop_claude()
        where = self.destination_text.text()
        made = CA.apply(self.studio, s, self.destination_key())
        self.suggestions, self.request = [], None
        self.editor.canvas.set_ghost([])
        if hasattr(self.editor, "refresh"):
            self.editor.refresh()
        if hasattr(self.editor, "changed"):
            self.editor.changed.emit()
        self._say(f"Done {where.replace('→ ', '→ ')}. Edit > Undo takes it back.")
        self._update()
        return made

    def accept_ghost(self) -> bool:
        """Tab in the roll: keep what the ghost notes show."""
        return bool(self.accept()) if self.current() is not None else False

    def _rejected(self) -> None:
        from . import hints

        hints.used("cowriter")                         # a choice made: the hint has done its job
        self.discard()

    def discard(self) -> None:
        self._drop_claude()
        self._made_for = None
        self._stop_preview()
        had = bool(self.suggestions)
        self.suggestions, self.request = [], None
        self.editor.canvas.set_ghost([])
        if had:
            self._say("Pick an idea button to get three new ideas.")   # not the old "3 ideas… Accept adds…"
        self._update()

    # ------------------------------------------------------------------ the editor's hooks
    def content_width(self) -> int:
        """The width its rows need whole (the drawer opens at least this wide): the scroll area hides
        its horizontal bar, so a narrower drawer clipped the left of every line."""
        return self._body.minimumSizeHint().width() + self.body_scroll.verticalScrollBar().sizeHint().width() + 4

    def selection_changed(self) -> None:
        self._show_where()

    def notes_edited(self) -> None:
        """The notes were edited under the ideas: they were written for the notes as they were, so say so
        (Accept still writes the idea as shown)."""
        if self.suggestions and self.scope == "notes":
            self._say("The notes changed since these ideas: click the idea again for ones that fit, "
                      "or Accept to keep this one as it is.", warn=True)
        self._show_where()

    # ------------------------------------------------------------------ keys
    def keyPressEvent(self, event) -> None:  # noqa: N802
        key = event.key()
        if key in (Qt.Key.Key_Right, Qt.Key.Key_Down):
            self.step(1)
        elif key in (Qt.Key.Key_Left, Qt.Key.Key_Up):
            self.step(-1)
        elif key == Qt.Key.Key_Space:
            self.toggle_play()
        elif key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.accept()
        elif key == Qt.Key.Key_Escape:
            self.discard()
        else:
            super().keyPressEvent(event)
            return
        event.accept()

    # ------------------------------------------------------------------ show
    def _say(self, text: str, warn: bool = False) -> None:
        self.status.setText(text)
        self.status.setProperty("role", "warn" if warn else "dim")
        self.status.style().polish(self.status)

    def _update(self) -> None:
        for i, card in enumerate(self.cards):
            card.show_suggestion(self.suggestions[i] if i < len(self.suggestions) else None, i == self.chosen)
        have = self.current() is not None
        for w in (self.accept_button, self.reject_button, self.more_button, self.play_button, self.destination,
                  self.solo, self.loop):
            w.setEnabled(have)
        self._show_ghost(self.current())
        self._show_destination()
        self._show_where()
