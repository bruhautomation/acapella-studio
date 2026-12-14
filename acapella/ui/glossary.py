"""Help > Glossary: the words Acapella Studio uses, each in a sentence or two, for a singer new to recording.

A plain window beside the song (not a dialog that blocks it), with a search box. The definitions
follow what Acapella Studio itself does with each word, so they match the buttons and tooltips.
"""
from __future__ import annotations

from html import escape

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QLineEdit, QTextBrowser, QVBoxLayout, QWidget

from . import theme

#: (word, what it means in Acapella Studio). Alphabetical, as a glossary reads.
TERMS: list[tuple[str, str]] = [
    ('Arm (record-arm)', 'Getting a track ready to record: the round ● button on its header turns red. '
                         'Record arms the selected track for you if nothing is armed.'),
    ('Automation', "Moves recorded or drawn over time: a track's volume, pan or a plug-in knob changing as "
                   'the song plays. Each track can show an automation lane under it.'),
    ('Bar', 'A group of beats (usually four) that the song is counted in. The numbers along the ruler are '
            'bars; the readout at the top shows bar.beat.'),
    ('Bounce', 'Render a track to a new audio track and mute the original (Tracks > Bounce this track in '
               'place), so you can keep editing the sound as a recording.'),
    ('BPM / tempo', 'Beats per minute: how fast the song goes. Set it in the SONG box at the top, or tap '
                    'it with Tap.'),
    ('Buffer size', 'How much sound the computer handles at once (set in Audio > Audio settings). Smaller '
                    'answers faster but can crackle; larger is safer but adds delay.'),
    ('Bus', 'A shared channel in the Mixer that several tracks can feed: for example one reverb that every '
            'voice is sent to, or an empty bus to group tracks through.'),
    ('Click / metronome', 'A tick on every beat while you play and record, to keep time. The Click button '
                          'on the transport turns it on or off.'),
    ('Clip', "One piece of sound on a track's row in the arrangement. Recording makes a clip; you can "
             'move, split, trim, fade and mute clips without touching the recording itself.'),
    ('Comp', 'Short for compiling: picking the best stretch of each take and joining them into one '
             "performance. Show a track's take lanes, then choose which take plays where."),
    ('Count-in', 'Bars of click (and a 3-2-1 countdown) that Record plays before the take starts, so you '
                 'come in on time. Untick Count-in to start right on the downbeat.'),
    ('dB (decibels)', 'How loud something is, on the faders and meters. 0 dB on a fader means unchanged; '
                      '-6 dB is clearly quieter, and -60 dB is near silence.'),
    ('Effect (FX)', 'Something that changes a sound: EQ, compression, reverb, echo and so on. In the '
                    "Mixer, click a strip's FX button, then Add effect."),
    ('Export', 'Mixing the whole song into one audio file (WAV, FLAC or MP3) to send or share: File > '
               'Export (Ctrl+E). It is the song exactly as you hear it.'),
    ('Fader', "The slider that sets a track's volume, in the Mixer and on each track header. Double-click "
              'it to go back to 0 dB (unchanged).'),
    ('Freeze', 'Render a track to audio and switch off its instrument and effects to save computer power. '
               'Freeze it again to make it live and editable.'),
    ('Guide notes', 'The written parts played as plain reference tones (the Guide button), so you can hear '
                    'your note while you sing.'),
    ('Key', 'Which notes the song uses, such as D major. Shown in the SONG box; Auto-tune uses it when a '
            'track has no written notes.'),
    ('Latency', 'The small delay between singing into the microphone and the computer having the sound. '
                'Acapella Studio shifts recordings back by this amount so they line up with the song.'),
    ('Loudness (LUFS)', 'How loud the song sounds overall, measured the way streaming services measure it. '
                        'LUFS is the unit; -14 is a common target.'),
    ('Master', 'The last strip in the Mixer: the whole song after every track and bus is added together. '
               'Its fader sets the overall level.'),
    ('MIDI', 'Notes as instructions (which pitch, when, how hard) rather than sound. Written parts, MIDI '
             'files and MIDI keyboards all use it; an instrument turns it into sound.'),
    ('Mixer', 'The tab with one strip per track: volume, pan, mute, solo, effects and sends, side by side.'),
    ('Monitor', 'Hearing your microphone through the app while you sing. It adds a little delay, so your '
                "interface's own headphone output is often better."),
    ('MPE', 'A kind of MIDI where each note has its own glide, slide and press, for expressive controllers '
            'and instruments that support it. Off means plain MIDI.'),
    ('Mute / Solo (M / S)', 'M silences a track; S plays only the soloed tracks, so you can hear one voice '
                            'alone. Neither changes the recording.'),
    ('Normalise', 'Turn a whole export up or down so it reaches a chosen loudness, rather than leaving it '
                  'at whatever level the mix happens to be.'),
    ('Overdub', 'A record mode: what you record goes onto a new track on top, and the original keeps '
                'playing. In a pattern, overdub keeps the notes already there and adds what you play.'),
    ('Pan', 'Where a voice sits between the left and right speakers. Spreading voices a little apart makes '
            'each one easier to hear.'),
    ('Pattern', 'A short block of notes or beats (made in the Beat Box, the step sequencer or the piano '
                'roll) that you can place on a track again and again.'),
    ('Playhead', 'The orange line across the tracks: where you are in the song. Play and Record start from '
                 'it; click the ruler to move it.'),
    ('Punch in', 'Recording only one stretch of a take, between the red markers on the ruler, to fix a '
                 'line without singing the whole section again.'),
    ('Quantize', 'Pulling the timing of notes or clips onto the written notes or an even beat grid. '
                 'Strength sets how far they are pulled.'),
    ('Reverb', 'An effect that adds the sound of a room or hall. A little makes voices blend; too much '
               'makes them sound far away.'),
    ('Sample rate', 'How many times a second the sound is measured (for example 48,000). Higher keeps more '
                    'detail but makes bigger files.'),
    ('Sampler', 'An instrument that plays recorded sounds from the keyboard. Send a clip to the sampler to '
                'chop it into pads or play it up and down the keys.'),
    ('Section', 'A named part of the song, such as Verse or Chorus, shown in the ruler and the Sections '
                'panel. You can play, loop, tune and record one section at a time.'),
    ('Send', 'How much of a track goes to a bus (such as a shared reverb), set in the Mixer. The track '
             'still plays as normal; the send adds a copy to the bus.'),
    ('Snap', 'The grid that notes and clips line up to as you draw and drag them. Choose Off to place them '
             'freely.'),
    ('Stems', 'Each track exported as its own audio file, all in one folder, for mixing somewhere else.'),
    ('Take', 'One recording pass. Every time you record you get a new take; earlier tries wait in the take '
             'lanes so you can compare them and comp the best parts.'),
    ('Track', 'One row in the arrangement: a voice to sing into, an instrument, or a beat. Each track has '
              'its own clips, notes, volume, pan and effects.'),
    ('Track group', 'Tracks joined so that one fader, mute and solo work on all of them (Tracks > Track '
                    'groups).'),
    ('Tune / pitch correction', 'Moving sung notes towards the right pitch, and their timing towards the '
                                'written notes. Tune a section or the song, or fix notes one by one in the '
                                'Pitch editor.'),
    ('Velocity', 'How hard a note starts, from 1 to 127; most instruments play a harder note louder. Edit '
                 'it in the lane under the piano roll.'),
    ('VST3 plug-in', 'An instrument or effect from another company that runs inside Acapella Studio. Installed VST3 '
                     'plug-ins appear beside the built-in ones.'),
    ('Waveform', 'The picture of a recording on its clip: tall where it is loud, flat where it is quiet.'),
]


class GlossaryWindow(QWidget):
    """The terms, filtered as you type. A separate window, so the song stays usable behind it."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("Glossary")
        self.resize(520, 600)
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(8)
        intro = QLabel("The words Acapella Studio uses, in plain English.")
        intro.setProperty("role", "dim")
        root.addWidget(intro)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Find a word...")
        self.search.setClearButtonEnabled(True)
        self.search.setToolTip("Type part of a word, or of its explanation, to narrow the list")
        self.search.textChanged.connect(self.show_matches)
        root.addWidget(self.search)
        self.view = QTextBrowser()
        self.view.setOpenLinks(False)
        self.view.setToolTip("What each word means in Acapella Studio")
        root.addWidget(self.view, 1)
        self.show_matches("")

    def matches(self, text: str) -> list[tuple[str, str]]:
        text = text.strip().lower()
        if not text:
            return list(TERMS)
        return [(w, d) for w, d in TERMS if text in w.lower() or text in d.lower()]

    def show_matches(self, text: str) -> None:
        found = self.matches(text)
        if not found:
            self.view.setHtml(f"<p style='color:{theme.TEXT_DIM}'>No word matches that. Try a shorter "
                              "search.</p>")
            return
        self.view.setHtml("".join(
            f"<p><b>{escape(word)}</b><br>{escape(meaning)}</p>" for word, meaning in found))

    def open(self, text: str = "") -> None:
        """Show (or bring forward) the window, optionally already searching for ``text``."""
        self.search.setText(text)
        self.show()
        self.raise_()
        self.activateWindow()
        self.search.setFocus()
