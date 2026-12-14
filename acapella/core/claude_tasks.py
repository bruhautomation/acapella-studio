"""Claude as a second pair of eyes and ears: one-shot jobs on the Claude connection the user set up.

* :func:`audit_transcription` -- Claude reads the sheet music itself (the PDF pages) and the parts as the app
  read them, bar by bar, and lists every difference: wrong pitch, rhythm, lyric, missing or extra notes.
  :func:`apply_fixes` makes the pitch and lyric corrections, as one undo step.
* :func:`lyric_phonemes` -- Claude reads each part's lyrics in context and gives the sounds of every sung
  syllable in the AI singer's own phoneme set (ARPAbet), so names, "Emmanuel", beatbox syllables ("d' ka")
  and words split over notes are sung as meant. Without Claude the singer still rebuilds each word from its
  syllables and looks it up whole (ai/core/lyrics.py); this is the step beyond the dictionary.

Both go through the same connection as the chat panel: the user's own Claude Code on their Pro / Max plan
(core/claude_code.py; Claude Code reads the PDF with its Read tool, nothing else enabled), or an Anthropic API
key (core/assistant.py; the PDF is sent as a document). Blocking: call from a worker thread.
"""
from __future__ import annotations

import base64
import json
import re
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Callable

from . import assistant as A
from .from_recording import AI_DIR

NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
PHONESET = AI_DIR / "vendor" / "soulxsinger" / "utils" / "phoneme" / "phone_set.json"


class ClaudeTaskError(RuntimeError):
    pass


# ============================================================================ asking
def ask(prompt: str, prefs, pdf: Path | None = None, cancel: threading.Event | None = None,
        timeout: float = 900.0, effort: str = "medium") -> str:
    """Claude's text answer to ``prompt``, with ``pdf`` (if given) for it to read."""
    if getattr(prefs, "claude_backend", "subscription") == "api":
        return _ask_api(prompt, prefs, pdf, effort)
    return _ask_claude_code(prompt, prefs, pdf, cancel, timeout, effort)


def _ask_api(prompt: str, prefs, pdf: Path | None, effort: str = "medium") -> str:
    import anthropic

    content: list = []
    if pdf is not None:
        content.append({"type": "document", "source": {"type": "base64", "media_type": "application/pdf",
                                                       "data": base64.standard_b64encode(pdf.read_bytes()).decode()}})
    content.append({"type": "text", "text": prompt})
    try:
        with A.make_client().beta.messages.stream(
            model=prefs.claude_model or A.MODEL, max_tokens=64000,
            messages=[{"role": "user", "content": content}],
            thinking={"type": "adaptive"}, output_config={"effort": effort},
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        ) as stream:
            message = stream.get_final_message()
    except anthropic.AuthenticationError as exc:
        raise ClaudeTaskError("The Anthropic API key was not accepted (AI > Claude settings).") from exc
    except anthropic.APIConnectionError as exc:
        raise ClaudeTaskError("Could not reach Anthropic: check the internet connection.") from exc
    except anthropic.APIStatusError as exc:
        raise ClaudeTaskError(f"The Claude API returned an error ({exc.status_code}).") from exc
    if message.stop_reason == "refusal":
        raise ClaudeTaskError("Claude declined this request.")
    return "".join(b.text for b in message.content if b.type == "text")


def _ask_claude_code(prompt: str, prefs, pdf: Path | None, cancel, timeout: float, effort: str = "medium") -> str:
    from . import claude_code as CC

    found = CC.find()
    if "problem" in found:
        raise ClaudeTaskError(found["problem"])
    work = Path(tempfile.mkdtemp(prefix="acapella-claude-"))
    try:
        # The message goes in as stream-json, so the PDF travels inside it as a document -- one turn. Having
        # Claude Code open the file with its Read tool instead took 22 turns and 3 minutes for one page, at
        # ~25x the usage. No tools at all: nothing to approve, nothing touched.
        args = ["-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
                "--permission-mode", "dontAsk", "--tools", "", "--effort", CC.CLI_EFFORTS.get(effort)]
        alias = CC.CLI_MODELS.get(prefs.claude_model or "", "")
        if alias:
            args += ["--model", alias]
        content: list = []
        if pdf is not None:
            content.append({"type": "document", "source": {
                "type": "base64", "media_type": "application/pdf",
                "data": base64.standard_b64encode(Path(pdf).read_bytes()).decode()}})
        content.append({"type": "text", "text": prompt})
        message = json.dumps({"type": "user", "message": {"role": "user", "content": content}}) + "\n"
        proc = subprocess.Popen(found["cmd"] + args, cwd=str(work), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
                                env=CC._clean_env(), creationflags=CC.NO_WINDOW)
        prompt = message
        if cancel is not None:
            def watch():
                while proc.poll() is None:
                    if cancel.wait(0.3):
                        proc.kill()
                        return
            threading.Thread(target=watch, daemon=True).start()
        try:
            out, err = proc.communicate(prompt, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            proc.kill()
            raise ClaudeTaskError("Claude did not finish in time.") from exc
        if cancel is not None and cancel.is_set():
            raise ClaudeTaskError("Stopped.")
        result = None
        for ln in out.splitlines():
            ln = ln.strip()
            if ln.startswith("{") and '"type":"result"' in ln.replace(" ", ""):
                try:
                    result = json.loads(ln)
                except ValueError:
                    continue
        if result is None:
            raise ClaudeTaskError("Claude Code gave no answer. " + ((err or "") + out).strip()[-300:])
        if result.get("is_error") or result.get("subtype") != "success":
            raise ClaudeTaskError(CC._friendly(str(result.get("result") or result.get("errors") or "failed")))
        return str(result.get("result", ""))
    finally:
        shutil.rmtree(work, ignore_errors=True)


# ============================================================================ asking, streamed
def ask_stream(prompt: str, prefs, on_text: Callable[[str], None] | None = None,
               on_status: Callable[[str], None] | None = None,
               cancel: threading.Event | None = None, timeout: float = 300.0,
               effort: str = "low", model: str = "") -> str:
    """As :func:`ask`, but hands over Claude's answer as it is written.

    ``on_text`` gets each new piece of the answer text; ``on_status`` gets
    "starting", "thinking" and "writing" as Claude moves between them, so a
    panel can show real progress instead of a frozen spinner. ``model`` picks
    a model for this one request ("" = the user's Claude settings). Blocking.
    """
    if getattr(prefs, "claude_backend", "subscription") == "api":
        return _stream_api(prompt, prefs, on_text, on_status, cancel, effort, model)
    return _stream_claude_code(prompt, prefs, on_text, on_status, cancel, timeout, effort, model)


def _stream_api(prompt, prefs, on_text, on_status, cancel, effort, model) -> str:
    import anthropic

    if on_status:
        on_status("starting")
    parts: list[str] = []
    try:
        with A.make_client().messages.stream(
            model=model or prefs.claude_model or A.MODEL, max_tokens=16000,
            messages=[{"role": "user", "content": prompt}],
            thinking={"type": "adaptive"}, output_config={"effort": effort},
        ) as stream:
            for event in stream:
                if cancel is not None and cancel.is_set():
                    raise ClaudeTaskError("Stopped.")
                if event.type == "content_block_start" and on_status:
                    kind = getattr(event.content_block, "type", "")
                    on_status("thinking" if kind == "thinking" else "writing")
                elif event.type == "content_block_delta" and getattr(event.delta, "type", "") == "text_delta":
                    parts.append(event.delta.text)
                    if on_text:
                        on_text(event.delta.text)
    except anthropic.AuthenticationError as exc:
        raise ClaudeTaskError("The Anthropic API key was not accepted (AI > Claude settings).") from exc
    except anthropic.RateLimitError as exc:
        raise ClaudeTaskError("Claude's usage limit was reached for now -- try again in a little while.") from exc
    except anthropic.APIConnectionError as exc:
        raise ClaudeTaskError("Could not reach Anthropic: check the internet connection.") from exc
    except anthropic.APIStatusError as exc:
        raise ClaudeTaskError(f"The Claude API returned an error ({exc.status_code}).") from exc
    return "".join(parts)


def _stream_claude_code(prompt, prefs, on_text, on_status, cancel, timeout, effort, model) -> str:
    from . import claude_code as CC

    found = CC.find()
    if "problem" in found:
        raise ClaudeTaskError(found["problem"])
    if on_status:
        on_status("starting")
    work = Path(tempfile.mkdtemp(prefix="acapella-claude-"))
    try:
        args = ["-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
                "--include-partial-messages", "--permission-mode", "dontAsk", "--tools", "",
                "--effort", CC.CLI_EFFORTS.get(effort, "low")]
        alias = CC.CLI_MODELS.get(model or prefs.claude_model or "", "")
        if alias:
            args += ["--model", alias]
        message = json.dumps({"type": "user", "message": {"role": "user", "content": [
            {"type": "text", "text": prompt}]}}) + "\n"
        proc = subprocess.Popen(found["cmd"] + args, cwd=str(work), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
                                env=CC._clean_env(), creationflags=CC.NO_WINDOW)
        proc.stdin.write(message)
        proc.stdin.close()
        deadline = threading.Timer(timeout, proc.kill)
        deadline.start()
        stop = threading.Event()
        if cancel is not None:
            def watch():
                while not stop.is_set() and proc.poll() is None:
                    if cancel.wait(0.2):
                        proc.kill()
                        return
            threading.Thread(target=watch, daemon=True).start()
        # stderr is read on its own thread: with --verbose it can fill the pipe,
        # and then the CLI blocks writing it while we block reading stdout.
        err_lines: list[str] = []
        drain = threading.Thread(target=lambda: err_lines.extend(proc.stderr), daemon=True)
        drain.start()
        result, parts, status = None, [], ""
        try:
            for line in proc.stdout:
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                kind = event.get("type")
                if kind == "stream_event":
                    inner = event.get("event") or {}
                    if inner.get("type") == "content_block_start":
                        block = (inner.get("content_block") or {}).get("type", "")
                        new = "thinking" if block == "thinking" else "writing"
                        if new != status and on_status:
                            status = new
                            on_status(new)
                    elif inner.get("type") == "content_block_delta":
                        delta = inner.get("delta") or {}
                        if delta.get("type") == "text_delta":
                            parts.append(delta.get("text", ""))
                            if on_text:
                                on_text(delta.get("text", ""))
                elif kind == "result":
                    result = event
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass                            # killed below; the answer, if any, is already read
        finally:
            stop.set()
            deadline.cancel()
            if proc.poll() is None:
                proc.kill()
        if cancel is not None and cancel.is_set():
            raise ClaudeTaskError("Stopped.")
        if result is None:
            drain.join(timeout=2)
            err = "".join(err_lines)
            raise ClaudeTaskError("Claude Code gave no answer. " + (err or "").strip()[-300:])
        if result.get("is_error") or result.get("subtype") != "success":
            raise ClaudeTaskError(CC._friendly(str(result.get("result") or result.get("errors") or "failed")))
        text = str(result.get("result", "")) or "".join(parts)
        if not parts and on_text and text:
            on_text(text)                       # a CLI that did not stream: all at once
        return text
    finally:
        shutil.rmtree(work, ignore_errors=True)


def parse_json(text: str):
    """The JSON object in Claude's answer (it may be wrapped in prose or a ```json fence)."""
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    raw = m.group(1) if m else text[text.find("{"): text.rfind("}") + 1]
    try:
        return json.loads(raw)
    except ValueError as exc:
        raise ClaudeTaskError("Claude's answer could not be read (no valid JSON in it).") from exc


# ============================================================================ the song as text
FLAT_NAMES = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
#: Keys written with flats (major root, then the relative-minor roots); everything else is spelled with sharps.
FLAT_MAJOR = {5, 10, 3, 8, 1, 6}           # F Bb Eb Ab Db Gb
FLAT_MINOR = {2, 7, 0, 5, 10, 3}           # D G C F Bb Eb minor


def note_name(m: int, flats: bool = False) -> str:
    return f"{(FLAT_NAMES if flats else NAMES)[m % 12]}{m // 12 - 1}"


def uses_flats(project) -> bool:
    """Spell notes as the key signature does: "Bb3", not "A#3", in B-flat (else every flat looked wrong)."""
    sc = project.score
    return (sc.key_root % 12) in (FLAT_MINOR if sc.key_mode == "minor" else FLAT_MAJOR)


def _dur(beats: float) -> str:
    names = {4.0: "whole", 3.0: "dotted half", 2.0: "half", 1.5: "dotted quarter", 1.0: "quarter",
             0.75: "dotted 8th", 0.5: "8th", 0.25: "16th", 1 / 3: "8th triplet", 2 / 3: "quarter triplet",
             1 / 6: "16th triplet", 0.125: "32nd"}
    for v, n in names.items():
        if abs(beats - v) < 0.02:
            return n
    return f"{beats:g} beats"


def song_as_text(project) -> str:
    """Every part, bar by bar: '<bar>.<beat> <pitch> <length> "<syllable>"', bars numbered as printed."""
    tm = project.score.tempo_map
    flats = uses_flats(project)
    lines = []
    for part in project.score.parts:
        if not part.notes:
            continue
        lines.append(f"## {part.name}")
        by_bar: dict[int, list[str]] = {}
        for n in sorted(part.notes, key=lambda n: (n.start_beat, n.pitch)):
            bar, off = tm.beat_to_bar(n.start_beat)
            lyric = f' "{n.lyric}"' if n.lyric else ""
            by_bar.setdefault(bar + 1, []).append(f"{off + 1:g} {note_name(n.pitch, flats)} {_dur(n.end_beat - n.start_beat)}{lyric}")
        for bar in sorted(by_bar):
            lines.append(f"bar {bar}: " + " | ".join(by_bar[bar]))
    return "\n".join(lines)


# ============================================================================ checking a transcription
AUDIT_PROMPT = """You are checking a transcription of an a cappella score for a singer who will learn and record \
from it. Read the attached sheet music carefully, every page and every part. Below is what the app read from it: \
for each part, every bar, each note as "<beat in the bar> <pitch> <length> \"<lyric syllable>\"". Beats count \
from 1 in each bar; bar numbers follow the printed ones (a pickup is bar 0). Pitches are concert pitch (a tenor \
part in the treble-8vb clef sounds an octave below the written notes); C4 is middle C.

Compare them note by note and list every difference you can see between the printed music and the transcription: \
wrong pitch (including a missed sharp or flat, or the key signature), wrong rhythm or length, a missing or extra \
note, a wrong, missing or misplaced lyric syllable. Only report what you can actually see on the page; do not \
"correct" things that agree with it. If the score repeats (repeat signs, endings), say whether the \
transcription plays the music in the order it is sung.

Answer with one JSON object and nothing else:
{"summary": "<one or two sentences for the singer>",
 "differences": [{"part": "<part name as in the transcription>", "bar": <int>, "beat": <number>,
   "kind": "pitch" | "rhythm" | "lyric" | "missing" | "extra" | "other",
   "found": "<what the transcription has>", "should_be": "<what the page shows>",
   "fix_pitch": "<the correct pitch like F#4, only for kind pitch>",
   "fix_lyric": "<the correct syllable, only for kind lyric>",
   "confidence": "high" | "medium" | "low"}]}

The transcription:
"""


VERIFY_PROMPT = """Look at the attached sheet music again. Someone checking a transcription of it made the claims below, each about one note (bar numbers as printed, beats counting from 1; pitches are concert pitch, so a tenor in the treble-8vb clef sounds an octave below the written notes; C4 is middle C). Many such claims turn out to be misreadings of the page. For each claim, look closely at exactly that part, bar and beat on the page and decide whether the page really shows what the claim says it "should_be". Be strict: confirm only what you can clearly see.

Answer with one JSON object and nothing else: {"checked": [{"n": <claim number>, "confirmed": true | false,
"reason": "<a few words>"}]}

The claims:
"""


def audit_transcription(project, pdf: Path, prefs, cancel: threading.Event | None = None,
                        verify: bool = True) -> dict:
    """Claude compares the page with the parts as read, then -- because a first look misreads notes on a
    staff often enough to matter -- checks each difference it reported again, on its own. Measured on a score
    whose right answer is known: the first look found a planted wrong lyric, missed a planted wrong pitch,
    and also reported two notes that were right. Each difference comes back with "verified": True / False."""
    answer = ask(AUDIT_PROMPT + song_as_text(project), prefs, pdf=pdf, cancel=cancel)
    data = parse_json(answer)
    diffs = [d for d in data.get("differences", []) if isinstance(d, dict)]
    # a "fix" to the note that is already there (Bb4 for A#4) is a spelling, not a difference
    kept = []
    for d in diffs:
        if d.get("kind") == "pitch":
            _part, note = locate(project, d)
            want = _pitch_of(str(d.get("fix_pitch") or ""))
            if note is not None and want is not None and want == note.pitch:
                continue
        kept.append(d)
    if verify and kept:
        claims = "\n".join(f"{i}. {d.get('part')} bar {d.get('bar')} beat {d.get('beat')}: transcription has "
                           f"{d.get('found')}; claim: page shows {d.get('should_be')}" for i, d in enumerate(kept))
        try:
            checked = parse_json(ask(VERIFY_PROMPT + claims, prefs, pdf=pdf, cancel=cancel)).get("checked", [])
            ok = {c.get("n"): bool(c.get("confirmed")) for c in checked if isinstance(c, dict)}
            why = {c.get("n"): str(c.get("reason", "")) for c in checked if isinstance(c, dict)}
            for i, d in enumerate(kept):
                d["verified"] = ok.get(i, False)
                d["verify_note"] = why.get(i, "")
        except ClaudeTaskError:
            for d in kept:
                d["verified"] = False
    data["differences"] = kept
    return data


def _pitch_of(name: str) -> int | None:
    m = re.fullmatch(r"\s*([A-Ga-g])([#b]?)(-?\d)\s*", name or "")
    if not m:
        return None
    base = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[m.group(1).upper()]
    return (int(m.group(3)) + 1) * 12 + base + {"#": 1, "b": -1, "": 0}[m.group(2)]


def locate(project, diff: dict):
    """(part, note) a difference points at: the note starting at that bar and beat, or (part, None)."""
    part = next((p for p in project.score.parts if p.name.lower() == str(diff.get("part", "")).lower()), None)
    if part is None:
        return None, None
    try:
        tm = project.score.tempo_map
        beat = tm.bar_to_beat(int(diff["bar"]) - 1) + float(diff.get("beat", 1)) - 1.0
    except (KeyError, TypeError, ValueError, AttributeError):
        return part, None
    near = [n for n in part.notes if abs(n.start_beat - beat) < 0.06]
    return part, (near[0] if near else None)


def fixable(project, diff: dict) -> bool:
    _part, note = locate(project, diff)
    if note is None:
        return False
    if diff.get("kind") == "pitch":
        return _pitch_of(diff.get("fix_pitch", "")) is not None
    return diff.get("kind") == "lyric" and bool(str(diff.get("fix_lyric", "")).strip())


def apply_fixes(studio, diffs: list[dict]) -> int:
    """Make the chosen pitch and lyric corrections; one undo step. Returns how many were made."""
    done = 0
    with studio.one_undo_step("Claude's corrections"):
        studio.session.begin("Claude's corrections")
        for d in diffs:
            part, note = locate(studio.project, d)
            if note is None:
                continue
            if d.get("kind") == "pitch":
                pitch = _pitch_of(d.get("fix_pitch", ""))
                if pitch is not None and pitch != note.pitch:
                    note.pitch = pitch
                    done += 1
            elif d.get("kind") == "lyric":
                text = str(d.get("fix_lyric", "")).strip()
                if text and text != note.lyric:
                    note.lyric = text
                    done += 1
        studio.session.commit("score")
    studio.emit("project")
    studio.request_render("claude fixes")
    return done


# ============================================================================ pronunciation
def phoneme_set() -> list[str]:
    try:
        return sorted(p[3:] for p in json.loads(PHONESET.read_text(encoding="utf-8")) if p.startswith("en_"))
    except (OSError, ValueError):
        return []


PHONEME_PROMPT = """An AI singer will sing these a cappella parts. Each part is listed as its notes in order, \
numbered, with the syllable sung on each (a trailing "-" means the word continues on the next syllable; \
"_" is a note that continues the previous syllable's vowel). Work out the words being sung, in context (a song \
lyric; some parts may sing vocables or beatbox sounds like "dn", "d' ka", "bom", "Hey!"), and give the sounds \
each numbered syllable must make, in ARPAbet with stress digits, using ONLY these phonemes:
{phones}

Split each word's sounds across its syllables the way a singer would (Mary = "M EH1" | "R IY0"; gentlemen = \
"JH EH1 N" | "T AH0 L" | "M IH0 N"). Every syllable needs exactly one vowel. For beatbox or vocal-percussion \
syllables give the closest sung sounds.

Answer with one JSON object and nothing else, giving only the numbers and their sounds -- do not write the \
words or the lyrics out:
{{"phonemes": {{"<note number>": "<e.g. M EH1>", ...}}}}

The part:
"""


def lyric_phonemes(parts: list[dict], prefs, cancel: threading.Event | None = None,
                   timeout: float = 300.0) -> dict[str, dict[int, str]]:
    """parts: [{"part_id", "name", "syllables": [str per note]}] -> {part id: {note index: "M EH1"}}.

    Keyed by part id, so two parts with the same name keep their own sounds; a part
    given without an id is keyed by its name, as before.

    One request per part, and the answer is only note numbers and sounds: asked to write each word back out
    as well, a whole song's answer is the song's lyrics, which an output filter can block (it did, after 12
    minutes, on a copyrighted song). A part Claude cannot do is simply left to the dictionary."""
    allowed = set(phoneme_set())
    out: dict[str, dict[int, str]] = {}
    if not allowed:
        # No phone set to check answers against (phone_set.json missing): every
        # answer would be thrown away, so do not send (and pay for) the requests.
        return out
    for p in parts:
        sylls = [(i, s) for i, s in enumerate(p["syllables"]) if s]
        if not sylls:
            continue
        if cancel is not None and cancel.is_set():
            raise ClaudeTaskError("Stopped.")
        body = f"## {p['name']}\n" + " ".join(f"{i}:{s}" for i, s in sylls)
        try:
            data = parse_json(ask(PHONEME_PROMPT.format(phones=" ".join(sorted(allowed))) + body, prefs,
                                  cancel=cancel, timeout=timeout))
        except ClaudeTaskError as exc:
            if str(exc) == "Stopped.":
                raise
            continue
        got = {}
        for key, value in (data.get("phonemes") or {}).items():
            ph = str(value).split()
            if ph and all(x in allowed for x in ph) and str(key).isdigit():
                got[int(key)] = " ".join(ph)
        out[p.get("part_id") or p["name"]] = got
    return out


ProgressFn = Callable[[float, str], None]
