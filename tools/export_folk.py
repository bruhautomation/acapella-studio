r"""Export folk-tune melodies (Essen collection, music21 corpus; BSD) for tools/cowriter_eval.py.

    ai\.venv\Scripts\python.exe tools\export_folk.py      # writes tools/.cache/folk_tunes.json

Takes the first tunes in 3/4, 4/4 and 2/4 (read as 4/4 bars of quarters) of a few Essen files: melody notes
in quarter beats, the key (music21's analysis) and the pickup.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "tools" / ".cache" / "folk_tunes.json"


def main(limit: int = 60) -> int:
    from music21 import corpus

    files = [p for p in corpus.getPaths() if "essenFolksong" in str(p)]
    out = []
    for path in files:
        try:
            opus = corpus.parse(str(path))
        except Exception:  # noqa: BLE001
            continue
        scores = getattr(opus, "scores", None) or [opus]
        for s in list(scores)[:6]:
            try:
                ts = s.recurse().getElementsByClass("TimeSignature")
                if not ts or ts[0].denominator != 4 or ts[0].numerator not in (2, 3, 4):
                    continue
                num = ts[0].numerator
                notes = [(float(n.offset), float(n.offset + n.quarterLength), n.pitch.midi)
                         for n in s.flatten().notes if hasattr(n, "pitch")]
                if len(notes) < 16:
                    continue
                k = s.analyze("key")
                m = s.parts[0].getElementsByClass("Measure") if s.parts else []
                padding = float(m[0].paddingLeft) if m and m[0].paddingLeft else 0.0
                out.append({"name": f"{Path(str(path)).stem}:{s.metadata.title if s.metadata else ''}",
                            "num": num, "tonic": k.tonic.pitchClass, "mode": k.mode, "padding": padding,
                            "melody": notes})
            except Exception:  # noqa: BLE001
                continue
            if len(out) >= limit:
                break
        if len(out) >= limit:
            break
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out), encoding="utf-8")
    print(len(out), "tunes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
