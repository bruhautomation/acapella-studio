"""Projects: a song folder under projects/<name>/ holding its parts, lyrics and generated vocals."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pretty_midi
import soundfile as sf

from core import paths
from core.transcribe import Note, safe, write_audio

MIX_SR = 44100
LYRIC_MODES = ["song lyrics", "ooh", "ah", "oh", "mm", "doo", "dum", "la", "custom"]


def list_projects() -> list[str]:
    return sorted(p.name for p in paths.PROJECTS.iterdir() if (p / "project.json").exists())


def pdir(name: str) -> Path:
    return paths.PROJECTS / name


def _all_parts_mid(d: Path) -> Path | None:
    hits = sorted(d.glob("* - all parts.mid"))
    return hits[0] if hits else None


# --------------------------------------------------------------------------- 1. song -> parts
def transcribe_song(audio_path: str, voices: int = 0, no_bass=False, no_perc=False, quantize=0,
                    get_lyrics=True, log=print, progress=None) -> str:
    say = progress or (lambda f, m: None)
    from core import transcribe as T
    from core.singer import unload_singer

    unload_singer()  # 8 GB cards can't hold the singer + Demucs + Whisper at once
    src = Path(audio_path)
    name = safe(src.stem)[:60] or "song"
    d = pdir(name)
    d.mkdir(parents=True, exist_ok=True)
    local = d / (name + src.suffix.lower())
    if src.resolve() != local.resolve():
        shutil.copy(src, local)
    # The singer-separation engine (core/ensemble.py): one part per singer. The old options
    # (voice count, bass, beatbox, grid) are decided by the engine itself now.
    import pretty_midi

    from core import ensemble

    ensemble.set_progress_hook(lambda f, m: say(0.02 + 0.78 * f, "Parts written" if m == "Done" else m))
    try:
        r = ensemble.run(str(local), d, log=log)
    finally:
        ensemble.set_progress_hook(None)
    shutil.copy(d / "parts.mid", d / f"{name} - all parts.mid")
    pm = pretty_midi.PrettyMIDI(str(d / "parts.mid"))
    parts = [(i.name, [Note(n.start, n.end, n.pitch, n.velocity / 127) for n in i.notes], i.is_drum)
             for i in pm.instruments]
    (d / "parts").mkdir(exist_ok=True)
    for nm, notes, drum in parts:
        T.write_midi(d / "parts" / f"{safe(nm)}.mid", [(nm, notes, drum)], r["tempo_bpm"])
    T.plot_roll(d / "piano roll.png", parts, name)
    sung = [p for p in r["parts"] if not p.get("drum")]
    summary = {"file": local.name, "duration_s": r["duration_s"], "tempo_bpm": r["tempo_bpm"], "key": r.get("key"),
               "singers_detected": len(r["parts"]), "has_bass_singer": any(p["name"] == "Bass" for p in sung),
               "has_vocal_percussion": any(p.get("drum") for p in r["parts"]), "parts": r["parts"]}
    (d / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    words = []
    if get_lyrics:
        log("Transcribing lyrics (Whisper)")
        say(0.82, "Listening for the lyrics (Whisper)")
        from core import lyrics as L
        from core.transcribe import load_audio

        y = load_audio(str(d / "stems" / "Original.wav")).mean(0)
        # the engine delayed the MIDI to put beats on the grid; the words move with it
        off = r.get("audio_offset_s", 0.0)
        words = [dict(w.__dict__, start=w.start + off, end=w.end + off) for w in L.transcribe_words(y, T.SR)]
        L.release_asr()
        log(f"      {len(words)} words: " + " ".join(w['text'] for w in words[:40]) + (" ..." if len(words) > 40 else ""))
    (d / "lyrics.json").write_text(json.dumps(words, indent=1), encoding="utf-8")
    (d / "project.json").write_text(json.dumps({"name": name, "source": src.name}, indent=1), encoding="utf-8")
    try:
        log("Writing sheet music")
        say(0.94, "Writing the sheet music")
        r = make_sheet_music(name)
        log(f"      {r['pages']} page(s): {Path(r['html']).name}")
    except Exception as e:  # sheet music is a bonus; never fail the transcription over it
        log(f"      (sheet music skipped: {e})")
    return name


def import_midi(midi_path: str) -> str:
    """Start a project from any multi-track MIDI (e.g. one you edited in MuseScore)."""
    src = Path(midi_path)
    name = safe(src.stem)[:60] or "midi"
    d = pdir(name)
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy(src, d / f"{name} - all parts.mid")
    if not (d / "lyrics.json").exists():
        (d / "lyrics.json").write_text("[]", encoding="utf-8")
    (d / "project.json").write_text(json.dumps({"name": name, "source": src.name}, indent=1), encoding="utf-8")
    return name


def load_parts(name: str) -> list[tuple[str, list[Note], bool]]:
    f = _all_parts_mid(pdir(name))
    if not f:
        return []
    pm = pretty_midi.PrettyMIDI(str(f))
    parts = []
    for k, inst in enumerate(pm.instruments):
        notes = sorted((Note(n.start, n.end, n.pitch, n.velocity / 127) for n in inst.notes), key=lambda n: n.start)
        if not notes:
            continue
        if not inst.is_drum:  # force monophonic: a later onset cuts the previous note
            mono = []
            for n in notes:
                if mono and n.start < mono[-1].end:
                    if n.start - mono[-1].start < 0.05:
                        if n.pitch > mono[-1].pitch:
                            mono[-1] = n
                        continue
                    mono[-1].end = n.start
                mono.append(n)
            notes = mono
        parts.append((inst.name or f"Part {k + 1}", notes, inst.is_drum))
    return parts


def load_words(name: str):
    from core.lyrics import Word

    f = pdir(name) / "lyrics.json"
    return [Word(**w) for w in json.loads(f.read_text(encoding="utf-8"))] if f.exists() else []


def _words_file(name: str, part: str) -> Path:
    return pdir(name) / "words" / f"{safe(part)}.txt"


def part_labels(name: str, part: str, notes, words=None):
    """Word on every note of a part: your corrections if you saved any, else the song lyrics matched by timing."""
    from core import lyrics as L

    words = load_words(name) if words is None else words
    auto = L.label_from_song(notes, words, fallback="Ooh") if words else L.label_vocable(notes, "ooh")
    f = _words_file(name, part)
    if f.exists():
        return L.label_edited(notes, auto, f.read_text(encoding="utf-8"))
    return auto


def get_words_text(name: str, part: str) -> tuple[str, bool]:
    """(text for the words editor, whether it holds your saved corrections)."""
    from core import lyrics as L

    f = _words_file(name, part)
    notes = dict((nm, ns) for nm, ns, drum in load_parts(name) if not drum).get(part)
    if notes is None:
        return "", False
    if f.exists():
        return f.read_text(encoding="utf-8"), True
    return L.words_editor_text(notes, part_labels(name, part, notes)), False


def save_words_text(name: str, part: str, text: str | None) -> None:
    f = _words_file(name, part)
    if text is None:
        f.unlink(missing_ok=True)
        return
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(text, encoding="utf-8")


def make_sheet_music(name: str) -> dict:
    """MusicXML + printable page for every sung part, with lyrics (your corrections included)."""
    from core import sheet

    d = pdir(name)
    parts = [(nm, notes, part_labels(name, nm, notes)) for nm, notes, drum in load_parts(name) if not drum]
    if not parts:
        raise ValueError("This song has no parts yet.")
    bpm = 100.0
    s = d / "summary.json"
    if s.exists():
        bpm = float(json.loads(s.read_text()).get("tempo_bpm") or 100)
    else:
        f = _all_parts_mid(d)
        if f:
            t = pretty_midi.PrettyMIDI(str(f)).get_tempo_changes()[1]
            bpm = float(t[0]) if len(t) else 100.0
    return sheet.write(d, name, parts, bpm)


def default_rows(name: str) -> list[list]:
    has_lyrics = bool(load_words(name))
    rows = []
    for nm, notes, drum in load_parts(name):
        if drum:
            continue
        rows.append([True, nm, "song lyrics" if has_lyrics else "ooh", 0, ""])
    return rows


# --------------------------------------------------------------------------- 3. sing + mix
def sing_project(name: str, voice: str, rows: list[list], beatbox: str = "original", steps: int = 32,
                 log=print, progress=None) -> dict:
    from core import lyrics as L
    from core.singer import get_singer
    from core.transcribe import synth

    d = pdir(name)
    parts = {nm: (notes, drum) for nm, notes, drum in load_parts(name)}
    words = load_words(name)
    out = d / "sung" / safe(voice)
    out.mkdir(parents=True, exist_ok=True)
    total = max((n.end for notes, _ in parts.values() for n in notes), default=0) + 1.0
    singer = get_singer()

    todo = [r for r in rows if r[0] and r[1] in parts and not parts[r[1]][1]]
    if not todo:
        raise ValueError("No parts selected to sing.")
    stems: list[tuple[str, np.ndarray]] = []
    for k, (_, nm, mode, octave, custom) in enumerate(todo):
        notes = parts[nm][0]
        shift = int(octave or 0) * 12
        notes = [Note(n.start, n.end, n.pitch + shift, n.amp) for n in notes]
        mode = (mode or "ooh").strip().lower()
        if mode == "song lyrics":
            labels = part_labels(name, nm, notes, words)
        elif mode == "custom":
            labels = L.label_custom(notes, custom or "")
        else:
            labels = L.label_vocable(notes, mode)
        segs = L.build_segments(notes, labels)
        log(f"Singing {nm} ({len(notes)} notes, {len(segs)} phrases, lyrics: {mode})")

        def prog(f, k=k):
            if progress:
                progress((k + f) / len(todo), desc=f"Singing {nm}")

        y = singer.sing(voice, segs, total, steps=steps, progress=prog)
        import librosa

        from core import dsp

        y = librosa.resample(y, orig_sr=24000, target_sr=MIX_SR)
        y = dsp.limit(_norm(y, -19 if "bass" in nm.lower() else -20), MIX_SR)
        sf.write(out / f"{safe(nm)}.wav", y, MIX_SR, subtype="PCM_24")
        if singer.retries_used:
            log(f"      re-sang {singer.retries_used} phrase(s) that came out with a click")
        stems.append((nm, y))

    # beatbox
    perc = next(((nm, notes) for nm, (notes, drum) in parts.items() if drum), None)
    L_total = max(len(y) for _, y in stems)
    perc_y = None
    if beatbox == "original" and perc:  # only when a beatboxer was actually detected
        # the separated beatboxer (older projects: Demucs' drums stem)
        f = next((d / "stems").glob("Vocal Percussion.*"), None) or next((d / "stems").glob("drums.*"), None)
        if f:
            import librosa

            perc_y, _ = librosa.load(str(f), sr=MIX_SR, mono=True)
            res = d / "result.json"  # the parts were delayed to sit on the beat grid; delay the audio to match
            off = json.loads(res.read_text()).get("audio_offset_s", 0.0) if res.exists() else 0.0
            perc_y = np.concatenate([np.zeros(int(off * MIX_SR), np.float32), perc_y])
    elif beatbox == "synth" and perc:
        perc_y = synth(perc[1], MIX_SR, L_total, drum=True)
    if perc_y is not None:
        from core import dsp

        perc_y = dsp.limit(_norm(perc_y, -22), MIX_SR)
        sf.write(out / "Vocal Percussion.wav", perc_y, MIX_SR, subtype="PCM_24")

    mix_files = mixdown(out, stems, perc_y)
    log(f"Done: {out}")
    return {"dir": str(out), "stems": [str(out / f"{safe(nm)}.wav") for nm, _ in stems], **mix_files}


def _norm(y, target_db=-20.0):
    r = np.sqrt(np.mean(y[np.abs(y) > 1e-4] ** 2)) if np.any(np.abs(y) > 1e-4) else 0
    return y * (10 ** (target_db / 20) / r) if r > 0 else y


def mixdown(out: Path, stems: list[tuple[str, np.ndarray]], perc_y: np.ndarray | None) -> dict:
    n = max([len(y) for _, y in stems] + ([len(perc_y)] if perc_y is not None else []))
    pans = []
    upper = [i for i, (nm, _) in enumerate(stems) if "bass" not in nm.lower()]
    for i, (nm, _) in enumerate(stems):
        if i not in upper:
            pans.append(0.0)
        else:
            k = upper.index(i)
            spread = np.linspace(-0.45, 0.45, len(upper)) if len(upper) > 1 else [0.0]
            pans.append(float(spread[k]))
    tracks = []
    for (nm, y), p in zip(stems, pans):
        y = np.pad(_norm(y, -19 if "bass" in nm.lower() else -20), (0, n - len(y)))
        tracks.append((nm, y, p))
    if perc_y is not None:
        tracks.append(("Vocal Percussion", np.pad(_norm(perc_y, -22), (0, n - len(perc_y))), 0.0))

    def render(exclude: str | None = None):
        from core import dsp

        lr = np.zeros((2, n), np.float32)
        for nm, y, p in tracks:
            if nm == exclude:
                continue
            lr[0] += y * np.cos((p + 1) * np.pi / 4)
            lr[1] += y * np.sin((p + 1) * np.pi / 4)
        # steady loudness (-17 dBFS RMS) and a limiter for the peaks, instead of scaling the whole song
        # down to fit its single loudest sample
        active = np.abs(lr).max(0) > 1e-4
        rms = np.sqrt(np.mean(lr[:, active] ** 2)) if active.any() else 0
        if rms > 0:
            lr *= 10 ** (-17 / 20) / rms
        return dsp.limit(lr, MIX_SR)

    res = {"mix": str(write_audio(out / "MIX - all parts", render(), MIX_SR)), "minus_one": {}}
    for nm, _, _ in tracks:
        if nm == "Vocal Percussion" or len(tracks) < 2:  # a minus-one of the only track would be silence
            continue
        res["minus_one"][nm] = str(write_audio(out / f"practice - {safe(nm)} - minus one", render(exclude=nm), MIX_SR))
    return res
