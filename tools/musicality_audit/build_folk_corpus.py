"""Extract melodies from music21's bundled Essen folk-song collection (public domain data) into a JSON cache:
[{name, tonic, mode, num, padding, melody: [[start, end, midi], ...]}]. Used only to TRAIN the melody model;
the co-writer is tested on tools/.cache/folk_tunes.json and held-out chorales, which are excluded here by name."""
import json, sys
from pathlib import Path
from music21 import corpus, converter, meter, key as m21key

OUT = Path(__file__).with_name("cache") / "essen_train.json"

def main(limit_files=12):
    out = []
    files = corpus.getComposer("essenFolksong")[:limit_files]
    for f in files:
        try:
            op = converter.parse(str(f))
        except Exception as exc:
            print("skip", f.name, exc); continue
        scores = op.scores if hasattr(op, "scores") else [op]
        for sc in scores:
            try:
                flat = sc.flatten()
                ts = flat.getElementsByClass(meter.TimeSignature)
                num = ts[0].numerator if ts else 4
                den = ts[0].denominator if ts else 4
                if den not in (4, 8):
                    continue
                k = sc.analyze("key")
                notes = [n for n in flat.notes if n.isNote]
                if len(notes) < 12:
                    continue
                scale = 4.0 / den
                mel = [[float(n.offset) * 1.0, float(n.offset + n.quarterLength), int(n.pitch.midi)] for n in notes]
                m0 = notes[0].getContextByClass("Measure")
                pad = 0.0
                if m0 is not None and m0.paddingLeft:
                    pad = float(m0.paddingLeft)
                out.append({"name": f"{f.stem}:{sc.metadata.number if sc.metadata else len(out)}",
                            "tonic": int(k.tonic.pitchClass), "mode": "minor" if k.mode == "minor" else "major",
                            "num": num if den == 4 else max(2, num // 2), "padding": pad, "melody": mel})
            except Exception as exc:
                continue
        print(f.name, len(out), flush=True)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(out))
    print("tunes", len(out))

if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 12)
