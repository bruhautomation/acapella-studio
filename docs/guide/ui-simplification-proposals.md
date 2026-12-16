# Where the writing and AI tools confuse, and how to simplify them

Found while writing [the singer's guide](writing-and-ai-tools.md), by reading the code and
photographing the real window. Ben approved them on 2026-12-08, except #5 (Convert to beatbox),
which waits for the beatbox rework. Each heading says what was done.

Ordered by how much each one would help a singer who opens Acapella Studio for the first time.

## 1. One Co-writer has seven doors and two look-alike panels

**Done:** one panel in the right-hand panel with a **Selected notes / Whole section** switch; every door opens it; the copy beside the roll and the button inside the wizard are gone. *Co-writer on the song* is now *Co-writer on a whole section* (still Ctrl+Shift+H).

The same Co-writer is reached from: Song > Co-writer (Ctrl+H), Song > Harmonize selection,
the Notes toolbar's ✦ Co-writer, the Notes ⋯ menu's Harmonize..., a clip's right-click
*Harmonize → new tracks...*, the right panel's Co-writer page (Ctrl+Shift+H, "Co-writer on
the song"), and a ✦ Co-writer button inside Arrange my melody's step 4. Two of these open a
panel beside the Notes roll, the others a panel in the right-hand side panel. The two panels
look identical but work on different things (one track's selection vs a section across
tracks), and both can be open at once.

**Proposal:** one Co-writer, in the right-hand panel only. At its top, a two-way switch:
**Selected notes** / **Whole section**. Every door opens that one panel (Harmonize doors
pre-pick Harmonize). Remove the second panel from the Notes roll and the button from the
wizard. Song menu keeps two entries: *Co-writer* (Ctrl+H) and *Arrange my melody...*.

## 2. Menus and tooltips say Claude writes the arrangement; it does not

**Done:** both tooltips now say Acapella Studio writes the parts at once, on this computer.

*Arrange my melody...* (Song menu tooltip) and *Arrange this melody...* (clip menu tooltip)
both say "Claude writes the other tracks". The theory engine writes them, offline; Claude is
an optional second opinion. This makes people think they need a Claude account, and hides
that it is instant.

**Proposal:** "Sing a melody, pick an a cappella style, and Acapella Studio writes the other parts
(instantly, on this computer), then sings them in a copy of your voice."

## 3. The README describes a Co-writer that no longer exists

The README's "Writing with Claude: the co-writer" section (now "Writing with the co-writer" in docs/guide/manual.md) described Next notes, 🎲 Roll, Safe ↔ Bold,
Direction, Fast / Best and "Suggest as I write". None of these are in the current panel (it
has nine idea buttons, A/B/C cards, Goes to, Accept / Reject / More like this). The README's
"Harmonising a line you sang once" described ⋯ → Add a harmony in the pitch editor, which
was retired. Anyone reading it to learn the feature was misled.

**Done** (docs only): both sections (now in docs/guide/manual.md) give a short, accurate summary and link to
docs/guide/writing-and-ai-tools.md.

## 4. "Rewrite my melody in this feel" is on by default

**Done:** off by default, renamed *Restyle my melody too (changes its rhythm)*, with the note shown when ticked.

On the Style step it is ticked, so arranging in jazz or folk silently re-rhythms your melody,
moves it to a new track and mutes your take. The name does not say it changes your tune.

**Proposal:** off by default, renamed **"Restyle my melody too (changes its rhythm)"**, with
a one-line note under it when ticked: "Your take is kept, muted, on its own track."

## 5. Convert to beatbox is only on a right-click

**Skipped** at Ben's request: the beatbox rework will redo this flow.

The Beat Box tab has *● Record beatbox* but no way to convert; the conversion is only on the
right-click menu of a take (or a beat track's name). A new user records a beatbox and then
has nothing to press.

**Proposal:** after a take is recorded on a beat track, a toast "Turn this into drums?
[Convert]". In the Beat Box tab, a **Convert a take...** button beside Record beatbox.

## 6. Practice is an unlabelled microphone icon

**Done:** the button reads **Practice** (with the mic icon).

The Practice button is a mic icon beside Record, easily read as "input" or "monitor". Its
name only appears in the tooltip.

**Proposal:** a text button **Practice** (the bar already fits *Song*, *Loop*, *Tap*,
*Click*, *Guide*). If space is short at 1280 px, drop the word *Monitor* to an icon instead.

## 7. In the Notes roll, the Co-writer's buttons scroll away

**Done** by #1 (full-height panel); the first-use hint now points at Accept instead of covering the top.

At a normal window height the panel beside the roll scrolls: once ideas arrive, the idea
buttons and the words box scroll out of sight above the cards, and Play / Solo / Loop /
Goes to below them (see img/cowriter_notes_harmonize.png). The first-run hint bubble
("Pick an idea, then Accept") also sits on top of the panel's title and first row.

**Proposal:** solved by proposal 1 (the right panel is full height). Otherwise put the nine
buttons in one drop-down ("Idea: Harmonize ▾") to free the height, and anchor the hint
below the panel instead of over it.

## 8. Rejected ideas leave a stale message

**Done:** Reject now says "Pick an idea button to get three new ideas."

After Reject, the status still reads "3 ideas in 132 ms... Accept adds 3 new tracks" while
Play and Accept are greyed (see img/beatbox.png, right panel).

**Proposal:** clear it to "Pick an idea button to get three ideas."

## 9. Engine jargon on the Arrange step

**Done:** the report is in plain words; the numbers are in its tooltip.

The report box shows "Chords per bar 2.7, parallel 5ths/8ves per bar 0.15... Outside the
style's bands: changes/bar 2.7 outside (3.2, 6.0); Mid harmony: only 3 pitches".

**Proposal:** plain words ("14 chords, good voice leading. The chords change a little slowly
for pop; Mid harmony moves very little."), with the numbers in the tooltip.

## 10. Smaller naming fixes

**Done:** Rhythm is **Beatbox groove**, Reharmonize is **New chords** (its tooltip explains), the words box says "…then Enter" and its tooltip explains Ask Claude.

- **Rhythm** (Co-writer) makes a vocal-percussion groove: call it **Beatbox groove**.
- **Harmonize** vs **Reharmonize**: add the difference to the button text's tooltip lead,
  or rename Reharmonize to **New chords**.
- The words box gives no hint that Enter runs it: placeholder "darker, barbershop, fewer
  notes... then Enter".
- *Ask Claude* in the Co-writer only appears after an unknown word, and only for
  Harmonize / Reharmonize. Fine as a fallback, but say so in the box's tooltip.
