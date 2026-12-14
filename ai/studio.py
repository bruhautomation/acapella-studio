"""Acapella Studio Voice Lab - the browser companion to Acapella Studio (record your voice, hear every part sung in it).
Run:  .venv\\Scripts\\python studio.py   (or double-click 'Acapella Studio Voice Lab.bat')

  1. Song -> parts      a cappella recording -> one MIDI per singer (+ beatbox), lyrics, practice mixes
  2. My voice           record yourself (Blue Yeti, Focusrite, any mic) -> a voice profile
  3. Sing it            every part sung in your voice -> stems, full mix, minus-one practice mixes
"""
from __future__ import annotations

import sys
import tempfile
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core import paths  # noqa: E402  (must be first: offline mode + local models)

import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from core import project as P  # noqa: E402
from core import recorder as R  # noqa: E402
from core import voice as V  # noqa: E402

MAX_PARTS = 8
TAKE_NAME = "acapella_voice_lab_take.wav"


class Log:
    def __init__(self):
        self.lines: list[str] = []

    def __call__(self, msg: str = ""):
        print(msg, flush=True)
        self.lines.append(str(msg))

    def text(self):
        return "\n".join(self.lines[-200:])


def _err(e: Exception) -> str:
    traceback.print_exc()
    return f"**Something went wrong:** {e}"


# --------------------------------------------------------------------------- tab 1
def do_transcribe(audio, voices, no_bass, no_perc, quantize, get_lyrics, progress=gr.Progress()):
    log = Log()
    if not audio:
        return "Choose a song file first.", "", None, None, gr.Dropdown()
    try:
        progress(0.05, desc="Separating and transcribing (a few minutes for a full song)")
        name = P.transcribe_song(audio, int(voices or 0), no_bass, no_perc, int(quantize or 0), get_lyrics, log=log,
                                 progress=lambda f, m: progress(f, desc=m))
        d = P.pdir(name)
        import json

        s = json.loads((d / "summary.json").read_text())
        md = [f"### {name}", f"**{s['singers_detected']} parts found** · tempo ≈ {s['tempo_bpm']} BPM · "
              f"bass singer: {'yes' if s['has_bass_singer'] else 'no'} · beatbox: {'yes' if s['has_vocal_percussion'] else 'no'}", ""]
        for p in s["parts"]:
            rng = f" — {p['lowest']} to {p['highest']}" if "lowest" in p else ""
            md.append(f"- **{p['name']}**: {p['notes']} notes{rng}")
        files = sorted(str(f) for f in d.glob("*.mid")) + sorted(str(f) for f in d.glob("* - sheet music.*")) + \
            sorted(str(f) for f in (d / "parts").glob("*.mid")) + sorted(str(f) for f in (d / "practice").glob("*"))
        return "\n".join(md), log.text(), str(d / "piano roll.png"), files, \
            gr.Dropdown(choices=P.list_projects(), value=name), sheet_view(name)
    except Exception as e:
        return _err(e), log.text(), None, None, gr.Dropdown(), ""


def sheet_view(name) -> str:
    """Embed the printable sheet music page (served by Gradio from the projects folder)."""
    if not name:
        return ""
    f = P.pdir(name) / f"{name} - sheet music.html"
    if not f.exists():
        return ""
    from urllib.parse import quote

    url = "/gradio_api/file=" + quote(str(f).replace("\\", "/"))
    return (f'<p><a href="{url}" target="_blank">🎼 Open the sheet music in a new tab</a> (print it, or save it as a PDF '
            f'with Ctrl+P). <b>{name} - sheet music.musicxml</b> in the song folder opens in MuseScore.</p>'
            f'<iframe src="{url}" style="width:100%;height:720px;border:1px solid #8884;border-radius:8px"></iframe>')


# --------------------------------------------------------------------------- tab 2
def refresh_devices():
    try:
        devs = R.list_inputs()
    except Exception as e:
        return gr.Dropdown(choices=[], value=None, info=f"Couldn't list devices: {e}")
    choices = [(label, idx) for label, idx in devs]
    return gr.Dropdown(choices=choices, value=choices[0][1] if choices else None)


def do_record(device, seconds, channel, progress=gr.Progress()):
    if device is None:
        return None, "Pick a microphone first (click ⟳ if you just plugged it in)."
    try:
        progress(0, desc=f"Recording {int(seconds)} s — sing now!")
        y, sr, rep = R.record(device, float(seconds), channel)
        f = Path(tempfile.gettempdir()) / TAKE_NAME
        sf.write(f, y, sr)
        return str(f), _rep_md(rep)
    except Exception as e:
        return None, _err(e)


def _rep_md(rep: dict) -> str:
    s = f"Recorded from **{rep.get('device', 'file')}** at {rep.get('sample_rate')} Hz · using {rep['channel_used']} · " \
        f"peak {rep['peak']:.2f} · level {rep['level_db']} dB"
    if rep.get("warning"):
        s += f"\n\n⚠️ {rep['warning']}"
    else:
        s += "\n\n✅ Level looks good."
    return s


def check_take(path):
    if not path:
        return ""
    if Path(path).name == TAKE_NAME:  # our own Record button: its fuller report (device, channels) stays
        return gr.update()
    try:
        return _rep_md(R.check_file(path))
    except Exception as e:
        return _err(e)


def do_build_voice(take, name, lyrics_text, progress=gr.Progress()):
    log = Log()
    if not take:
        return "Record or upload a take first.", gr.Dropdown(), None
    try:
        progress(0.2, desc="Building your voice profile")
        info = V.build_voice(name or "My voice", take, lyrics_text or "", log=log)
        from core.lyrics import release_asr

        release_asr()
        md = (f"### Voice saved: {info['name']}\n{info['seconds']} s used · {info['notes']} notes · range {info['range']}\n\n"
              f"**Words heard:** {info['words_heard']}\n\n**Words on notes:** `{info['note_words']}`\n\n"
              "If the words are badly wrong, type what you sang in the lyrics box and build again.")
        return md, gr.Dropdown(choices=V.list_voices(), value=info["name"]), str(paths.VOICES / info["name"] / "prompt.wav")
    except Exception as e:
        return _err(e), gr.Dropdown(), None


# --------------------------------------------------------------------------- tab 3
def load_project(name):
    if not name:
        return [], ""
    rows = P.default_rows(name)
    words = P.load_words(name)
    preview = " ".join(w.text for w in words[:60]) + (" ..." if len(words) > 60 else "")
    return rows, (f"**Song lyrics found:** {preview}" if words else "No lyrics found — parts default to 'ooh'.")


def newest_project():
    ps = P.list_projects()
    if not ps:
        return None
    return max(ps, key=lambda n: (P.pdir(n) / "project.json").stat().st_mtime)


def part_names(name):
    return [r[1] for r in P.default_rows(name)] if name else []


def load_words_editor(name, part):
    if not name or not part:
        return "", ""
    text, saved = P.get_words_text(name, part)
    note = ("✏️ These are **your corrections** (Reset to go back to the song lyrics)." if saved else
            "These are the song lyrics as matched to this part's notes. Fix any word and press Save.")
    return text, note


def save_words(name, part, text):
    if not name or not part:
        return "Pick a song and a part first."
    P.save_words_text(name, part, text)
    return (f"✅ Saved the words for **{part}**. They'll be used when its Lyrics is `song lyrics`, and in the sheet "
            "music (press Update sheet music).")


def reset_words(name, part):
    if name and part:
        P.save_words_text(name, part, None)
    text, note = load_words_editor(name, part)
    return text, "↩️ Back to the song lyrics. " + note


def do_sheet(name, progress=gr.Progress()):
    if not name:
        return "Choose a song first.", "", None
    try:
        progress(0.3, desc="Engraving sheet music")
        r = P.make_sheet_music(name)
        return f"🎼 {r['pages']} page(s), with lyrics under the notes.", sheet_view(name), [r["musicxml"], r["html"]]
    except Exception as e:
        return _err(e), "", None


def do_import_midi(f):
    if not f:
        return gr.Dropdown()
    name = P.import_midi(f)
    return gr.Dropdown(choices=P.list_projects(), value=name)


def do_sing(name, voice, table, beatbox, quality, progress=gr.Progress()):
    log = Log()
    empty = [gr.Audio(visible=False)] * MAX_PARTS
    if not name or not voice:
        return ["Choose a song and a voice first.", "", None, None] + empty
    try:
        rows = table.values.tolist() if hasattr(table, "values") else list(table)
        rows = [[bool(r[0]), str(r[1]), str(r[2]), int(float(r[3] or 0)), str(r[4] or "")] for r in rows if len(r) >= 5]
        steps = {"Draft (fast)": 12, "Good": 24, "Best (slow)": 32}[quality]
        res = P.sing_project(name, voice, rows, {"Original beatbox": "original", "Synth drums": "synth",
                                                  "None": "none"}[beatbox], steps=steps, log=log, progress=progress)
        players = []
        for f in res["stems"][:MAX_PARTS]:
            players.append(gr.Audio(value=f, visible=True, label=Path(f).stem))
        players += [gr.Audio(visible=False)] * (MAX_PARTS - len(players))
        files = [res["mix"], *res["stems"], *res["minus_one"].values()]
        return [f"### Done\nEverything is in `{res['dir']}`", log.text(), res["mix"], files] + players
    except Exception as e:
        return [_err(e), log.text(), None, None] + empty


# --------------------------------------------------------------------------- UI
CSS = """
.gradio-container {max-width: 1150px !important}
#title h1 {margin-bottom: 0}
"""

with gr.Blocks(title="Acapella Studio Voice Lab") as app:
    gr.Markdown("# 🎤 Acapella Studio Voice Lab\nThe companion to Acapella Studio: record your voice, then hear every part of a song sung in it. "
                "To see, edit and practise the parts, use Acapella Studio: File > Import from a recording. "
                "Everything runs on this PC; nothing is uploaded.", elem_id="title")

    with gr.Tab("1 · Song → parts"):
        with gr.Row():
            with gr.Column(scale=1):
                song = gr.Audio(label="A cappella song (MP3, WAV, M4A, FLAC)", type="filepath", sources=["upload"])
                with gr.Accordion("Options", open=False, visible=False):  # the singer-separation engine decides these
                    voices = gr.Number(label="Harmony voices (0 = detect automatically)", value=0, precision=0)
                    no_bass = gr.Checkbox(label="No dedicated bass singer")
                    no_perc = gr.Checkbox(label="No beatbox / vocal percussion")
                    quantize = gr.Dropdown(label="Snap notes to grid", choices=[("Off (exact timing)", 0), ("8th notes", 8),
                                           ("16th notes", 16)], value=0)
                    get_lyrics = gr.Checkbox(label="Transcribe lyrics", value=True)
                go1 = gr.Button("Find the parts", variant="primary")
            with gr.Column(scale=2):
                summary = gr.Markdown()
                roll = gr.Image(label="Piano roll", type="filepath")
                files1 = gr.File(label="MIDI files, sheet music and practice mixes", file_count="multiple")
                log1 = gr.Textbox(label="Log", lines=8, max_lines=12)
        sheet1 = gr.HTML()

    with gr.Tab("2 · My voice"):
        gr.Markdown("Sing 10–20 seconds of any song you know well: clear words, your natural voice, no music playing. "
                    "Quiet room, about a hand's width from the mic. **Blue Yeti:** cardioid pattern, front of the mic "
                    "(the side with the logo). **Focusrite:** mic in input 1, 48V on for a condenser, gain so the ring "
                    "stays green and only flashes amber on the loudest notes.")
        with gr.Row():
            with gr.Column():
                gr.Markdown("#### Record here")
                with gr.Row():
                    device = gr.Dropdown(label="Microphone", choices=[], scale=5)
                    refresh = gr.Button("⟳", scale=0, min_width=50)
                channel = gr.Radio(["Auto", "Input 1", "Input 2"], value="Auto", label="Input (Focusrite)",
                                   info="Auto keeps the input that has your voice")
                seconds = gr.Slider(6, 30, value=15, step=1, label="Seconds")
                rec = gr.Button("● Record", variant="stop")
                gr.Markdown("#### …or record in the browser / upload a file")
                take = gr.Audio(label="Your take", type="filepath", sources=["microphone", "upload"])
                level = gr.Markdown()
            with gr.Column():
                vname = gr.Textbox(label="Voice name", value="My voice")
                vlyrics = gr.Textbox(label="What you sang (optional, makes it more accurate)", lines=3,
                                     placeholder="Leave empty and it will listen for the words")
                build = gr.Button("Save my voice", variant="primary")
                vinfo = gr.Markdown()
                vprompt = gr.Audio(label="The clip the singer will imitate", type="filepath", interactive=False)

    with gr.Tab("3 · Sing it in my voice"):
        with gr.Row():
            proj = gr.Dropdown(label="Song", choices=P.list_projects(), scale=3)
            refresh_p = gr.Button("⟳", scale=0, min_width=50)
            vsel = gr.Dropdown(label="Voice", choices=V.list_voices(), value=(V.list_voices() or [None])[0], scale=2)
            midi_in = gr.File(label="…or import a MIDI file", file_types=[".mid", ".midi"], scale=2)
        lyr = gr.Markdown()
        table = gr.Dataframe(headers=["Sing", "Part", "Lyrics", "Octave", "Custom lyrics"],
                             datatype=["bool", "str", "str", "number", "str"], interactive=True,
                             label="Parts — Lyrics: song lyrics · ooh · ah · oh · mm · doo · dum · la · custom.  "
                                   "Octave: -1 / 0 / +1 to move a part into your range (0 keeps the real harmony).")
        with gr.Accordion("✏️ Fix the words for a part", open=False):
            gr.Markdown("One line per phrase; the `[m:ss]` tag shows where it starts. Change misheard words, or replace "
                        "a line with `ooh`. Keep the same number of words in a line and each word lands exactly where the "
                        "old one was; otherwise that line's words are spread over its notes.")
            with gr.Row():
                wpart = gr.Dropdown(label="Part", choices=[], scale=3)
                wsave = gr.Button("Save words", variant="primary", scale=1)
                wreset = gr.Button("Reset to song lyrics", scale=1)
            wnote = gr.Markdown()
            wtext = gr.Textbox(label="Words", lines=14, max_lines=30)
        with gr.Accordion("🎼 Sheet music", open=False):
            with gr.Row():
                gosheet = gr.Button("Update sheet music", scale=1)
                sheet_msg = gr.Markdown()
            sheet_files = gr.File(label="Sheet music files", file_count="multiple")
            sheet3 = gr.HTML()
        with gr.Row():
            beatbox = gr.Radio(["Original beatbox", "Synth drums", "None"], value="Original beatbox", label="Beatbox")
            quality = gr.Radio(["Draft (fast)", "Good", "Best (slow)"], value="Good", label="Quality")
        go3 = gr.Button("Sing every part in my voice", variant="primary")
        status3 = gr.Markdown()
        mix = gr.Audio(label="Full mix", type="filepath", interactive=False)
        players = [gr.Audio(visible=False, interactive=False) for _ in range(MAX_PARTS)]
        files3 = gr.File(label="Stems, mix and minus-one practice mixes", file_count="multiple")
        log3 = gr.Textbox(label="Log", lines=6, max_lines=10)

    go1.click(do_transcribe, [song, voices, no_bass, no_perc, quantize, get_lyrics],
              [summary, log1, roll, files1, proj, sheet1])
    refresh.click(refresh_devices, None, device)
    app.load(refresh_devices, None, device)
    rec.click(do_record, [device, seconds, channel], [take, level])
    take.change(check_take, take, level)
    build.click(do_build_voice, [take, vname, vlyrics], [vinfo, vsel, vprompt])
    def refresh_all(current):
        projects = P.list_projects()
        if current not in projects:
            current = newest_project()
        voices_ = V.list_voices()
        rows, msg = load_project(current)
        return gr.Dropdown(choices=projects, value=current), gr.Dropdown(choices=voices_, value=(voices_ or [None])[0]), rows, msg

    def on_project(name):
        rows, msg = load_project(name)
        parts = part_names(name)
        first = parts[0] if parts else None
        text, note = load_words_editor(name, first)
        return rows, msg, gr.Dropdown(choices=parts, value=first), text, note, sheet_view(name)

    proj_outs = [table, lyr, wpart, wtext, wnote, sheet3]
    refresh_p.click(refresh_all, proj, [proj, vsel, table, lyr]).then(on_project, proj, proj_outs)
    app.load(refresh_all, proj, [proj, vsel, table, lyr]).then(on_project, proj, proj_outs)
    proj.change(on_project, proj, proj_outs)
    proj.select(on_project, proj, proj_outs)
    wpart.change(load_words_editor, [proj, wpart], [wtext, wnote])
    wsave.click(save_words, [proj, wpart, wtext], wnote)
    wreset.click(reset_words, [proj, wpart], [wtext, wnote])
    gosheet.click(do_sheet, proj, [sheet_msg, sheet3, sheet_files])
    midi_in.upload(do_import_midi, midi_in, proj)
    go3.click(do_sing, [proj, vsel, table, beatbox, quality], [status3, log3, mix, files3] + players)

if __name__ == "__main__":
    app.queue(default_concurrency_limit=1).launch(server_name="127.0.0.1", inbrowser="--no-browser" not in sys.argv,
                                                   css=CSS, show_error=True, allowed_paths=[str(paths.PROJECTS)])
