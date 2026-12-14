"""Compare transcribed parts with ground truth: note-level F1 (onset within 70 ms, same pitch)."""
import sys

import mir_eval
import numpy as np
import pretty_midi


def arr(inst):
    iv = np.array([[n.start, n.end] for n in inst.notes]).reshape(-1, 2)
    p = np.array([pretty_midi.note_number_to_hz(n.pitch) for n in inst.notes])
    return iv, p


truth = pretty_midi.PrettyMIDI(sys.argv[1])
est = pretty_midi.PrettyMIDI(sys.argv[2])
print(f"truth parts: {len(truth.instruments)}   estimated parts: {len(est.instruments)}")
for t in truth.instruments:
    ti, tp = arr(t)
    best = (0, None)
    for e in est.instruments:
        if e.is_drum != t.is_drum or not e.notes:
            continue
        ei, ep = arr(e)
        if t.is_drum:  # compare as onsets of matching drum type
            f = np.mean([mir_eval.onset.f_measure(np.array([n.start for n in t.notes if n.pitch == k]),
                                                  np.array([n.start for n in e.notes if n.pitch == k]), 0.07)[0]
                         for k in (36, 38, 42)])
            onsets = mir_eval.onset.f_measure(ti[:, 0], ei[:, 0], 0.07)[0]
            print(f"  {t.name:6s} -> {e.name:32s} onset F1 {onsets:.2f}   kick/snare/hat type F1 {f:.2f}")
            best = (1, None)
            break
        p, r, f, _ = mir_eval.transcription.precision_recall_f1_overlap(ti, tp, ei, ep, onset_tolerance=0.07,
                                                                        offset_ratio=None)
        if f >= best[0]:
            best = (f, (e.name, p, r))
    if best[1]:
        n, p, r = best[1]
        print(f"  {t.name:6s} -> {n:32s} precision {p:.2f} recall {r:.2f} F1 {best[0]:.2f}")
