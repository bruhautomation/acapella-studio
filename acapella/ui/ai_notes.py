"""Honest notes on the tools that guess: how each one works and what to expect from it.

Every AI or "listening" feature (reading notes from singing, separating singers, singing in a cloned
voice, turning beatboxing into drums, the co-writer, Claude) can get things wrong. Each of their windows
and panels carries a small "How this works" badge: hover it for the short version, click it for the
whole note. The menu entries that open them say "Experimental" in their tooltips (``MENU_SUFFIX``).

The text is for a singer, not a programmer: what happens, what it is good at, where it slips, and what
to do about it. Keep it true to the code: when a tool changes, change its note.
"""
from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QLabel, QMessageBox, QWidget


@dataclass(frozen=True)
class Note:
    title: str
    how: str        # how it works, in two or three sentences
    expect: str     # what to expect: where it slips
    tips: str = ""  # what helps

    def html(self) -> str:
        parts = [f"<b>{self.title}</b>", f"<p><b>How it works.</b> {self.how}</p>",
                 f"<p><b>What to expect.</b> {self.expect}</p>"]
        if self.tips:
            parts.append(f"<p><b>What helps.</b> {self.tips}</p>")
        parts.append("<p><i>Nothing it does is permanent: every result is one undo step (Ctrl+Z).</i></p>")
        return "".join(parts)


NOTES: dict[str, Note] = {
    "cowriter": Note(
        "Co-writer (experimental)",
        "Acapella Studio's own music-theory engine writes the ideas on this computer: it knows chords, "
        "voice leading, singable ranges and a dozen a cappella styles, makes many candidates and shows "
        "the three it rates best. It needs no internet. <b>Ask Claude</b>, where offered, only tells the "
        "engine what you meant; the engine still writes the notes.",
        "The ideas are suggestions, not answers. Some will sound plain or a little odd, especially on "
        "unusual melodies, very fast passages or songs that change key. It does not hear your recording, "
        "only the written notes, so wrong notes in the melody lead to wrong harmony.",
        "Fix the melody's notes first. Use More like this, a style word (\"barbershop\", \"darker\") or "
        "another section to get different ideas, and edit what you keep by hand."),
    "arrange": Note(
        "Arrange my melody (experimental)",
        "First your singing is turned into notes: a take already in the song uses the Pitch editor's own "
        "notes; a file or \"Sing it now\" goes through the AI engine's pitch tracker, which follows your "
        "voice 100 times a second and decides where each note starts. Then the theory engine writes the "
        "other parts around those notes, and the AI voice can sing them.",
        "Reading notes from singing is the step most likely to slip: a scoop, a slide or vibrato can add "
        "or drop a note, two syllables on the same pitch can merge, and a guessed tempo or meter can be "
        "off. Expect to fix a few notes on the Notes page. The parts are a starting point in the style, "
        "not a finished arrangement.",
        "Sing clearly, one note at a time, in a quiet room, ideally to the click. Check the notes and "
        "the meter before you go on: everything after is built on them."),
    "recording": Note(
        "Import from a recording (experimental)",
        "An AI model pulls the singers of a mixed a cappella recording apart (lead, soprano, alto, tenor, "
        "bass, vocal percussion), then each one's pitch is followed and written down as notes. It all "
        "runs on this computer, about a minute for every four minutes of music.",
        "Treat the result as a rough first draft. On real quartets the notes are right about half the "
        "time a singer is singing: the bass is the most reliable, inner voices (alto, tenor) the least, "
        "and voices that cross or sing the same note can swap. Effects, instruments and crowd noise make "
        "it worse.",
        "Clean studio recordings with few voices work best. Each part keeps the real singer's audio "
        "beside its notes, so a wrong note stands out: fix it in the Notes tab."),
    "sheet": Note(
        "Import sheet music",
        "A PDF exported from notation software (MuseScore, LilyPond, Sibelius...) still holds every "
        "symbol and word as data, so it is read exactly, in seconds. MusicXML converts exactly. A scan "
        "or photo has to be read as a picture (optical music recognition), which is guesswork.",
        "Exported PDFs and MusicXML: expect the notes and words as printed (Sibelius, Finale, Dorico and "
        "publisher PDFs have not all been tested, so check the first bars). Scans and photos: expect "
        "wrong and missing notes, rhythms and words, more so on a poor scan or handwriting.",
        "Use MusicXML or the original PDF when you can. The import screen shows the parts before they "
        "come in."),
    "ai_voice": Note(
        "AI voices (experimental)",
        "A singing model on your graphics card sings each part's written notes and words in a voice it "
        "copies from a short clip of you (or one trained from about 8 minutes of guided singing). It "
        "only knows the notes and words: it does not hear how you sing the part.",
        "Good enough to hear and learn a part, not a finished recording. Expect a slightly robotic tone, "
        "blurred or wrong consonants, the odd click or glitch, and less likeness to you on very high or "
        "low notes. A voice copied from a short clip is a rough likeness. Best is about three times "
        "slower than Draft and usually cleaner.",
        "Use a clear, dry 10 to 20 second clip of your normal voice, keep parts inside the voice's range "
        "(the Octave column helps), and sing the part yourself over the AI take when you are ready."),
    "train_voice": Note(
        "Train an AI voice (experimental)",
        "You sing a guided session across your range, then the AI engine trains a model of your voice on "
        "your graphics card. The trained voice then sings any part's notes and words.",
        "Training takes 10 minutes to an hour and keeps the graphics card busy. The result is closer to you than a "
        "voice copied from a short clip, but it is still a model: expect some artefacts, and notes far "
        "outside what you sang in the session sound least like you.",
        "Sing in a quiet room with your usual microphone, steadily and in tune, using your normal voice."),
    "beatbox": Note(
        "Beatbox to drums (experimental)",
        "Acapella Studio listens for each hit in your beatbox take, groups hits that sound alike into "
        "sounds (kick, snare, hat...), names each group by how it sounds, and writes the pattern on the "
        "step grid with each hit's timing, loudness and any hummed pitch.",
        "The names are guesses from brightness and punch, so a snare can be called a kick. Two similar "
        "sounds can be merged into one, quiet ghost notes can be missed, and a take that drifts in tempo "
        "can be read as swing. Hits it is unsure about are drawn dashed with a \"?\".",
        "Beatbox close to the microphone, in time with the click, with clearly different sounds. Rename "
        "or swap a sound in the Beat Box tab, and paint or erase hits by hand."),
    "drum_cowriter": Note(
        "Drum co-writer (experimental)",
        "A rule-based groove writer, not a recording: it varies the pattern you have (busier, sparser, "
        "fills, transitions) using what it knows about the style's grooves.",
        "Ideas to start from. Some will be too busy or too plain for the song; fills are generic.",
        "Keep what works and edit hits by hand on the step grid."),
    "claude": Note(
        "Claude, your producer (experimental)",
        "Claude is a large language model from Anthropic, reached over the internet with your Claude "
        "subscription or an API key. It reads the song's tracks, settings and notes and acts through the "
        "app's own commands; it does not listen to your audio.",
        "It can misunderstand what you meant, do more or less than you asked, or be confidently wrong "
        "about music. It is slower than doing a small change yourself, and a busy service can time out. "
        "What you type and the song's details are sent to Anthropic.",
        "Ask for one clear change at a time and check the result. Every change it makes is in Undo "
        "history."),
}

#: Added to the tooltip of a menu command that opens one of these tools.
MENU_SUFFIX = " (Experimental: results can be wrong; the window explains what to expect)"


def note(key: str) -> Note:
    return NOTES[key]


def tooltip(key: str) -> str:
    return note(key).html()


class InfoBadge(QLabel):
    """A small "ⓘ How this works" label: hover for the note, click for it in a window."""

    def __init__(self, key: str, parent: QWidget | None = None, text: str = "ⓘ How this works") -> None:
        super().__init__(text, parent)
        self.key = key
        self.setObjectName("aiInfoBadge")
        self.setToolTip(tooltip(key))
        self.setCursor(Qt.CursorShape.WhatsThisCursor)
        self.setStyleSheet("QLabel#aiInfoBadge { color: #8B9BFF; padding: 2px 6px; "
                           "border: 1px solid #3A4466; border-radius: 9px; }"
                           "QLabel#aiInfoBadge:hover { color: #C7CEFF; border-color: #8B9BFF; }")
        self.setAccessibleName(f"How this works: {note(key).title}")

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt name
        if event.button() == Qt.MouseButton.LeftButton:
            show(self.key, self.window())
        super().mousePressEvent(event)


def show(key: str, parent: QWidget | None = None) -> None:
    box = QMessageBox(parent)
    box.setWindowTitle("How this works")
    box.setTextFormat(Qt.TextFormat.RichText)
    box.setText(tooltip(key))
    box.setIcon(QMessageBox.Icon.Information)
    box.exec()


def badge_row(key: str, parent: QWidget | None = None) -> QHBoxLayout:
    """A layout row with the badge on the right, to put at the top of a window."""
    row = QHBoxLayout()
    row.setContentsMargins(0, 0, 0, 0)
    row.addStretch(1)
    row.addWidget(InfoBadge(key, parent))
    return row


def add_to_dialog(dialog: QWidget, key: str) -> InfoBadge | None:
    """Put the badge at the top right of a dialog whose layout is a box layout. Returns it, or None when
    the dialog has no such layout (the caller then places it itself)."""
    lay = dialog.layout()
    if lay is None or not hasattr(lay, "insertLayout"):
        return None
    row = badge_row(key, dialog)
    lay.insertLayout(0, row)
    return row.itemAt(1).widget()
