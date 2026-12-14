"""Lyrics: Whisper word timestamps, and turning words + notes into SoulX-Singer note metadata."""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from core import paths

_ASR = None


@dataclass
class Word:
    start: float
    end: float
    text: str


def _asr():
    """faster-whisper (CTranslate2). Uses the CUDA/cuDNN DLLs that ship inside PyTorch, so no separate
    CUDA install is needed."""
    global _ASR
    if _ASR is None:
        import os

        import torch
        from faster_whisper import WhisperModel

        lib = os.path.join(os.path.dirname(torch.__file__), "lib")
        if hasattr(os, "add_dll_directory") and os.path.isdir(lib):
            os.add_dll_directory(lib)
            os.environ["PATH"] = lib + os.pathsep + os.environ.get("PATH", "")
        if torch.cuda.is_available():
            try:
                _ASR = WhisperModel(str(paths.WHISPER_DIR), device="cuda", compute_type="float16")
            except Exception:
                _ASR = None
        if _ASR is None:
            _ASR = WhisperModel(str(paths.WHISPER_DIR), device="cpu", compute_type="int8")
    return _ASR


def transcribe_words(y: np.ndarray, sr: int) -> list[Word]:
    """Word-level lyrics with timestamps (English)."""
    import librosa

    y16 = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=16000)
    y16 = 0.9 * y16 / (np.max(np.abs(y16)) + 1e-9)
    segments, _ = _asr().transcribe(y16, language="en", word_timestamps=True, vad_filter=False, beam_size=5,
                                    condition_on_previous_text=False, temperature=0.0)
    words = []
    for seg in segments:
        for w in seg.words or []:
            t = clean_word(w.word)
            if t:
                words.append(Word(float(w.start), float(max(w.end, w.start + 0.05)), t))
    return words


def release_asr():
    global _ASR
    _ASR = None
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:
        pass


def clean_word(w: str) -> str:
    w = w.strip().replace("’", "'")
    w = re.sub(r"[^A-Za-z']", "", w).strip("'")
    return w


# --------------------------------------------------------------------------- phonemes
_G2P = None
_PHONESET = None


def phonemes(word: str) -> str:
    """'pretty' -> 'en_P-R-IH1-T-IY0' (ARPAbet, as SoulX-Singer expects)."""
    global _G2P, _PHONESET
    if _G2P is None:
        import json

        from g2p_en import G2p

        _G2P = G2p()
        _PHONESET = set(json.loads(paths.SOULX_PHONESET.read_text(encoding="utf-8")))
    ph = [p for p in _G2P(word.lower()) if ("en_" + p) in _PHONESET]
    if not ph:
        ph = ["AH1"]
    return "en_" + "-".join(ph)


def syllables(word: str) -> int:
    return max(1, len(re.findall(r"[aeiouy]+", word.lower().rstrip("e"))) or 1)


# --------------------------------------------------------------------------- syllables -> words -> phonemes
# A score gives one syllable per note ("Ma", "ry"). Looked up one at a time they are mispronounced: "ry" is
# "rye", "tle" is "tell", and "gen" is in the dictionary as short for "general" (JH EH1 N ER0 AH0 L). So the
# word is rebuilt from its syllables, looked up whole ("gentlemen" JH EH1 N T AH0 L M IH0 N), and its
# phonemes are shared out over its notes, one vowel each: gen = JH EH1 N, tle = T AH0 L, men = M IH0 N.

#: Words that stand on their own: two of these in a row are two words ("a way", "for get"), not one.
COMMON = set("""a an the and or but if of to in on at by for with from as is are was were be been am i me my
mine we us our you your he him his she her it its they them their this that these those there here what
who how why when where so no not do did does all any some one two way day get go got come came see say
said let make made may can will shall would should could must just only now then than too very up down
out over under off away again o oh ah la mm ooh hey yeah love good light night time man men child""".split())

_VOWEL = re.compile(r"\d$")          # ARPAbet vowels carry a stress digit (EH1, IY0)


def _cmu():
    phonemes("a")                    # loads the G2P model
    return _G2P.cmu


def _lookup(word: str) -> list[str]:
    cmu = _cmu()
    w = word.lower()
    if w in cmu:
        return list(cmu[w][0])
    return [p for p in _G2P(w) if p.strip()]


def word_groups(syllables_raw: list[str]) -> list[list[int]]:
    """Indices of the notes that make up each word. A syllable written with a trailing hyphen ("Ma-")
    continues into the next one -- the MIDI / score convention. A part with no hyphens at all (an older
    import) is rebuilt from the dictionary: syllables join when together they spell a word ("ti"+"dings")
    and are not simply two everyday words in a row ("a way")."""
    idx = [i for i, s in enumerate(syllables_raw) if clean_word(s or "")]
    groups: list[list[int]] = []
    if any((syllables_raw[i] or "").rstrip().endswith("-") for i in idx):
        cur: list[int] = []
        for i in idx:
            cur.append(i)
            if not (syllables_raw[i] or "").rstrip().endswith("-"):
                groups.append(cur)
                cur = []
        if cur:
            groups.append(cur)
        return groups
    cmu = _cmu()
    k = 0
    while k < len(idx):
        best = 1
        for n in range(min(5, len(idx) - k), 1, -1):
            pieces = [clean_word(syllables_raw[i]).lower() for i in idx[k:k + n]]
            joined = "".join(pieces)
            if joined in cmu and not all(p in COMMON for p in pieces):
                best = n
                break
        groups.append(idx[k:k + best])
        k += best
    return groups


def split_word_phonemes(phones: list[str], parts: int) -> list[list[str]] | None:
    """A word's phonemes shared over ``parts`` syllables, one vowel each: a single consonant between two
    vowels starts the next syllable (ma-ry: M EH1 | R IY0), of two or more the last one does (gen-tle:
    JH EH1 N | T AH0 L). None when the vowels and the syllables don't pair up."""
    vowels = [i for i, p in enumerate(phones) if _VOWEL.search(p)]
    if parts == 1:
        return [phones]
    if len(vowels) < parts:
        return None
    if len(vowels) > parts:          # "ev-ery" sung as two: the extra vowels stay with the last syllable
        vowels = vowels[:parts]
    cuts = [0]
    for a, b in zip(vowels, vowels[1:]):
        between = b - a - 1
        cuts.append(b if between == 0 else b - 1)
    cuts.append(len(phones))
    return [phones[cuts[i]:cuts[i + 1]] for i in range(parts)]


def syllable_phonemes(syllables_raw: list[str]) -> list[str]:
    """One SoulX phoneme string ("en_M-EH1") per note, "" where a note has no syllable."""
    phonemes("a")
    out = [""] * len(syllables_raw)
    for group in word_groups(syllables_raw):
        pieces = [clean_word(syllables_raw[i]) for i in group]
        split = split_word_phonemes(_lookup("".join(pieces)), len(group)) if len(group) > 1 else None
        for k, i in enumerate(group):
            chunk = split[k] if split else _lookup(pieces[k])
            ph = [p for p in chunk if ("en_" + p) in _PHONESET]
            out[i] = "en_" + "-".join(ph or ["AH1"])
    return out


def valid_phonemes(text: str) -> str | None:
    """An explicit phoneme string (from the app or Claude) in SoulX form, or None if it holds anything the
    singer does not know. Accepts "M EH1", "M-EH1" or "en_M-EH1"."""
    phonemes("a")
    ph = [p for p in re.split(r"[\s\-]+", text.strip().removeprefix("en_")) if p]
    if not ph or any(("en_" + p) not in _PHONESET for p in ph):
        return None
    return "en_" + "-".join(ph)


# --------------------------------------------------------------------------- words -> notes
VOCABLES = {"ooh": "Ooh", "ah": "Ah", "oh": "Oh", "mm": "Mm", "doo": "Doo", "dum": "Dum", "la": "La"}


def label_from_song(notes, words: list[Word], fallback="Ooh") -> list[tuple[str, int]]:
    """Give each note a (word, note_type): 2 = new word, 3 = held/slurred continuation of the word.
    Words are matched to notes by time overlap with the song's lyrics."""
    out = []
    prev_idx = None
    for n in notes:
        best, best_ov = None, 0.0
        for i, w in enumerate(words):
            w_end = min(w.end, w.start + 1.2)  # Whisper sometimes stretches a word over a whole phrase
            ov = min(n.end, w_end + 0.05) - max(n.start, w.start - 0.05)
            if ov > best_ov:
                best, best_ov = i, ov
        if best is None:
            # nearest word within 0.35 s
            if words:
                d = [min(abs(n.start - w.end), abs(n.start - w.start)) for w in words]
                j = int(np.argmin(d))
                if d[j] < 0.35:
                    best = j
        if best is None:
            out.append((fallback, 2))
            prev_idx = None
        elif best == prev_idx:
            out.append((words[best].text, 3))
        else:
            out.append((words[best].text, 2))
            prev_idx = best
    return out


def label_aligned(notes, words: list[Word], fallback="Ah", skip_pen=0.6) -> list[tuple[str, int]]:
    """Monotonic alignment for a single singer singing every word in order (voice recordings):
    each note gets a word, words stay in order, a word can span several notes (slur)."""
    N, W = len(notes), len(words)
    if W == 0 or N == 0:
        return label_vocable(notes, fallback)

    def c(i, j):
        n, w = notes[i], words[j]
        mid = (n.start + n.end) / 2
        if w.start - 0.1 <= mid <= w.end + 0.1:
            return 0.0
        return min(abs(mid - w.start), abs(mid - w.end))

    INF = 1e18
    D = np.full((N, W), INF)
    B = np.zeros((N, W), dtype=int)
    D[0, 0] = c(0, 0)
    if W > 1:
        D[0, 1] = c(0, 1) + skip_pen
    for i in range(1, N):
        for j in range(W):
            opts = [(D[i - 1, j], j)]
            if j >= 1:
                opts.append((D[i - 1, j - 1], j - 1))
            if j >= 2:
                opts.append((D[i - 1, j - 2] + skip_pen, j - 2))
            v, b = min(opts)
            D[i, j] = v + c(i, j)
            B[i, j] = b
    j = int(np.argmin(D[N - 1] + np.array([skip_pen * (W - 1 - k) for k in range(W)])))
    path = [0] * N
    for i in range(N - 1, -1, -1):
        path[i] = j
        j = B[i, j]
    out, prev = [], None
    for i, wi in enumerate(path):
        out.append((words[wi].text, 3 if wi == prev else 2))
        prev = wi
    return out


def label_vocable(notes, vocable: str) -> list[tuple[str, int]]:
    v = VOCABLES.get(vocable.lower(), vocable)
    return [(v, 2) for _ in notes]


def phrases(notes, gap=0.6) -> list[list[int]]:
    groups, cur = [], []
    for i, n in enumerate(notes):
        if cur and n.start - notes[cur[-1]].end > gap:
            groups.append(cur)
            cur = []
        cur.append(i)
    if cur:
        groups.append(cur)
    return groups


def _lines(text: str) -> list[str]:
    """Split typed lyrics into phrases: one per line (or separated by ' / '), dropping '[0:12]' time tags."""
    out = []
    for raw in re.split(r"\n|\s/\s", text or ""):
        line = re.sub(r"^\s*\[[^\]]*\]", "", raw).strip()
        if line:
            out.append(line)
    return out


def words_editor_text(notes, labels: list[tuple[str, int]]) -> str:
    """One line per phrase: '[m:ss] word word ...' (one word per sung word, held notes not repeated)."""
    lines = []
    for g in phrases(notes):
        t = notes[g[0]].start
        ws = [labels[i][0].lower() for i in g if labels[i][1] == 2]
        lines.append(f"[{int(t // 60)}:{int(t % 60):02d}] " + " ".join(ws))
    return "\n".join(lines)


def label_edited(notes, auto: list[tuple[str, int]], text: str) -> list[tuple[str, int]]:
    """Apply a corrected word list. Where a phrase keeps the same number of words, each new word lands exactly
    where the old one was (timing kept); otherwise that phrase's words are spread by syllables."""
    lines = _lines(text)
    groups = phrases(notes)
    if len(lines) != len(groups):
        return label_custom(notes, "\n".join(lines))
    labels = list(auto)
    for g, line in zip(groups, lines):
        ws = [w for w in (clean_word(x) for x in line.split()) if w]
        starts = [i for i in g if auto[i][1] == 2]
        if not ws:
            for i in g:
                labels[i] = ("Ooh", 2)
        elif len(ws) == len(starts):
            k = -1
            for i in g:
                if auto[i][1] == 2:
                    k += 1
                labels[i] = (ws[max(k, 0)], 2 if auto[i][1] == 2 or k < 0 else 3)
        else:
            sub = label_custom([notes[i] for i in g], " ".join(ws), single=True)
            for i, lab in zip(g, sub):
                labels[i] = lab
    return labels


def label_custom(notes, text: str, single: bool = False) -> list[tuple[str, int]]:
    """Spread typed lyrics over the notes. One line per phrase if the line count matches the phrase count,
    otherwise spread over the whole part, proportional to syllables."""
    lines = [l for l in _lines(text) if any(clean_word(w) for w in l.split())]
    if single:
        lines = [" ".join(lines)]
    groups = phrases(notes)
    if len(lines) == len(groups) and len(lines) > 1:
        chunks = list(zip(groups, lines))
    else:
        chunks = [(list(range(len(notes))), " ".join(lines))]
    labels: list[tuple[str, int] | None] = [None] * len(notes)
    for idxs, line in chunks:
        ws = [clean_word(w) for w in line.split()]
        ws = [w for w in ws if w]
        if not ws:
            for i in idxs:
                labels[i] = ("Ooh", 2)
            continue
        syl = np.cumsum([0] + [syllables(w) for w in ws])
        S, N = syl[-1], len(idxs)
        prev = None
        for j, i in enumerate(idxs):
            pos = j * S / N
            wi = int(np.searchsorted(syl, pos, side="right") - 1)
            wi = min(wi, len(ws) - 1)
            labels[i] = (ws[wi], 3 if wi == prev else 2)
            prev = wi
    return labels  # type: ignore


# --------------------------------------------------------------------------- SoulX metadata
def build_segments(notes, labels, max_seg=20.0, split_gap=0.5, lead=0.12) -> list[dict]:
    """Turn a monophonic part into SoulX-Singer score metadata segments."""
    segs = []
    cur: list[int] = []

    def flush():
        if not cur:
            return
        t0 = max(0.0, notes[cur[0]].start - lead)
        items = []  # (abs_start, abs_end, text, phoneme, pitch, type)
        items.append([t0, notes[cur[0]].start, "<SP>", "<SP>", 0, 1])
        for k, i in enumerate(cur):
            n = notes[i]
            word, typ = labels[i][0], labels[i][1]
            # a label may carry the syllable's own phonemes (taken from its whole word); else look it up
            phon = labels[i][2] if len(labels[i]) > 2 and labels[i][2] else phonemes(word)
            s = max(n.start, items[-1][1])
            e = n.end if k == len(cur) - 1 else min(n.end, notes[cur[k + 1]].start)
            if e - s < 0.03:
                e = s + 0.03
            if s - items[-1][1] > 0.025:
                items.append([items[-1][1], s, "<SP>", "<SP>", 0, 1])
            else:
                s = items[-1][1]
            items.append([s, e, word, phon, int(np.clip(n.pitch, 1, 127)), typ])
        items.append([items[-1][1], items[-1][1] + lead, "<SP>", "<SP>", 0, 1])
        # 10 ms grid on absolute boundaries -> durations sum exactly to the segment length
        bounds = [round(items[0][0], 2)] + [round(it[1], 2) for it in items]
        durs = np.diff(bounds)
        keep = durs > 0
        items = [it for it, k in zip(items, keep) if k]
        durs = durs[keep]
        # a slur (type 3) must follow its word; if the word got merged away, make it a new word
        for k, it in enumerate(items):
            if it[5] == 3 and (k == 0 or items[k - 1][2] != it[2]):
                it[5] = 2
        segs.append({
            "index": f"seg_{int(bounds[0]*1000)}",
            "language": "English",
            "time": [int(round(bounds[0] * 1000)), int(round(bounds[-1] * 1000))],
            "duration": " ".join(f"{d:.2f}" for d in durs),
            "text": " ".join(it[2] for it in items),
            "phoneme": " ".join(it[3] for it in items),
            "note_pitch": " ".join(str(it[4]) for it in items),
            "note_type": " ".join(str(it[5]) for it in items),
        })
        cur.clear()

    for i, n in enumerate(notes):
        if cur:
            gap = n.start - notes[cur[-1]].end
            length = n.end - notes[cur[0]].start
            if gap > split_gap or length > max_seg:
                flush()
        cur.append(i)
    flush()
    return segs
