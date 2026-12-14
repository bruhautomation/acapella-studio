# Acapella Studio's writing and AI tools: a singer's guide

Acapella Studio can do a lot more than record. It can write harmony for you, turn one sung
melody into a full a cappella arrangement, sing the new parts in a copy of your
voice, turn your beatboxing into drums, and coach your pitch while you practise.

This guide explains each of those tools in plain words: **what it is for, when to
reach for it, and exactly what to click.** It starts with a map, then gives
step-by-step recipes for the things people most often want to do, then covers each
tool on its own.

> **The one rule that makes all of this less scary:** nothing these tools do is
> permanent. Every idea is shown first as see-through "ghost" notes you can hear,
> and anything that lands in your song is **one undo step** (Ctrl+Z).

![The Acapella Studio window](img/overview.png)

**Finding your way around.** The song fills the top of the window. Down the left edge is a
thin strip of icons: **Sections**, **Claude** and **Undo history** each open there, and
clicking the icon again folds it away. Under the song is one row of tabs: **Notes** and
**Pitch** are the editors for the selected track (a beat track shows **Beat Box** and
**Steps** too), and
**Mixer**, set apart on the right, is where you balance every track at once. Each editor
keeps its own helpers in a drawer at its right edge (the **✦** Co-writer beside the Notes
piano roll, **Pitch tools** beside the Pitch editor). In the Mixer, a strip's **FX** button
opens that track's effects.

![The Mixer tab](img/mixer.png)

---

## 1. The map: which tool do I want?

| I want to... | Use | Where to find it |
|---|---|---|
| Turn **one melody I sang** into a **whole arrangement**, sung in my voice | **Arrange my melody** | Song menu, or right-click a take: *Arrange this melody...* |
| Add **harmony to a few bars** I already have | **Co-writer: Harmonize** | Notes tab: the **✦** icon at the piano roll's right edge, or Song menu: *Harmonize selection* |
| Get ideas for **what comes next**, a **variation**, an **answer**, a **bass line**, a **fill** or an **ending** | **Co-writer** | Notes tab: the **✦** icon at the piano roll's right edge (Ctrl+H) |
| Get harmony or a bass line for **a whole section, across all my tracks** | **Co-writer, Whole section** | The same **✦** Co-writer drawer, switched to *Whole section* (Ctrl+Shift+H) |
| Hear the written parts **sung in my own voice** | **AI voice** | AI menu: *Sing tracks in an AI voice...* |
| Turn my **beatboxing** into a drum part | **Beat Box** | Record it, then right-click the take: *Convert to beatbox* |
| **Practise** a part and see if I'm in tune | **Practice** | The **Practice** button next to Record (Alt+P) |
| **Fix the tuning** of a take note by note | **Pitch editor** | Double-click a sung clip |
| Ask for a change in plain words ("more reverb on the chorus") | **Claude** | AI menu: *Talk to Claude* |

### Who writes the notes?

This trips a lot of people up, so it is worth saying once:

- **The notes are written by Acapella Studio's own music-theory engine**, on your computer,
  in a fraction of a second. It knows about chords, voice leading, singable ranges
  and a dozen a cappella styles. It needs no internet and no Claude account.
- **Claude is optional.** In a few places you will see an **Ask Claude** button.
  Claude never writes notes itself; it acts like a producer, telling the engine
  things like "use richer chords in the chorus", and the engine still writes the
  parts. Use it when the engine did not understand what you typed.
- **The AI voice** (singing parts in your voice) and **reading a recording into
  notes** use Acapella Studio's **AI engine**, a separate download that runs on your graphics
  card. If it is missing, Acapella Studio says so and offers *Locate the AI engine*.

![The Song menu](img/song_menu.png)

---

## 2. Recipes

### Recipe A: Sing a melody, get a full arrangement in your voice

This is the headline feature. You sing a tune once, with any words or just "la", and
come out with four or five harmony parts, each sung in a copy of your voice.

**Song menu > Arrange my melody...** opens a six-step wizard. The steps are listed down
the left, and **Next** moves on. **Back** is always safe, and **Close** keeps whatever is
already in your song.

1. **Melody.** Choose where the tune comes from:
   - *A take in this song*: something you have already recorded.
   - *An audio file*: a WAV, MP3, FLAC or OGG of you singing.
   - *Sing it now*: press **Record**, sing, press **Stop recording**.

   Sing clearly, one note at a time, in a quiet room. 15 to 30 seconds is plenty.
   Leave *Move slightly out-of-tune notes onto the key's scale* ticked unless you are
   deliberately singing outside the key.

   ![Step 1: your melody](img/wizard_1_melody.png)

2. **Notes.** Acapella Studio listens and writes down the notes it heard, straight into your song.
   Press **Play** and check them. Fix any wrong note right there in the note editor
   (drag it up or down). Check two things the computer can guess wrong:
   - **The meter** (4/4, 3/4 or 6/8). Use the **Listen** buttons to hear your take with
     each click; pick the one that feels right. If none does, **Tap the downbeats...** and
     tap Space on beat 1 of each bar.
   - **Where bar 1 starts.** If your song starts with a pickup ("a-MA-zing grace"), set
     bar 1 to the strong syllable.

3. **Style.** Pick one of twelve styles: modern pop (Pentatonix-style), collegiate,
   barbershop, jazz, gospel, doo-wop, traditional choral, contemporary choral, close
   harmony, madrigal, folk and Christmas carol. The box on the right shows what the
   texture looks like. Then choose:
   - **Voices**: how many sung parts in all, counting your melody and the bass.
   - **Melody sung by**: which voice from the top carries your tune (barbershop puts it
     second).
   - **A bass voice** and **Vocal percussion**: tick for a bass line and a beatbox groove.
   - **Complexity**: *Simple* is easy to learn; *Rich* uses fuller chords.
   - **Feel** and **Restyle my melody too (changes its rhythm)**: off unless you tick it,
     so your melody is kept exactly as you sang it. Ticked, your melody's rhythm is
     reshaped to suit the style (swung for jazz, pushed for pop, 6/8 for a folk lilt) and
     the reshaped tune goes on a new track; your original take is muted, not deleted.
   - **Syllables**: what the backing sings (your words, "doo/bah", or open "ooh/ah").
   - **Notes**: anything else, in plain words ("keep it sparse", "build into the last chorus").

   ![Step 3: style](img/wizard_3_style.png)

4. **Arrange.** The new parts drop into your song as you watch. Press **Play**.
   - The table at the bottom lists each new part. **Solo** and **Mute** let you hear one
     at a time. **Keep** freezes a part you like while you change the others.
   - **Another version** writes a different arrangement in the same style.
   - Pick a section and press **Redo this section** to change only that part of the song.
   - Type a change in the box and press **Change it**: "make the altos simpler in the
     chorus", "busier bass", "different chords in the verse".
   - **Ask Claude for a take** gives you Claude's version to compare; **Use Claude's take**
     or **Back to the engine's** switches between them.
   - If your song already has tracks called Soprano, Alto and so on, tick *Write into my
     existing tracks* to fill those instead of adding new ones.

   ![Step 4: arrange](img/wizard_4_arrange.png)

5. **Voice.** Choose the voice that will sing the new parts: *Make a new voice from my
   melody* (about a minute) or *Use a voice I already have*. The table shows how each part
   sits against that voice's range. A voice made from a short clip is a rough copy; for one
   that really sounds like you, use **AI > Train an AI voice...** once (about 8 minutes of
   guided singing).

   ![Step 5: the voice](img/wizard_5_voice.png)

6. **Sing.** Tick the parts to sing, choose **Draft** (quick) or **Best** (about three
   times slower), and press **Sing the tracks**. Each part arrives on its own track as a
   take. If a part is too high or low for your voice, the **Octave** column moves it while
   singing and puts it back at the written pitch afterwards. Press **Finish**, then Space
   to hear the whole thing.

**What you end up with:** new tracks for each part, with written notes you can edit in
the Notes tab and an AI-sung take on each. You can then record yourself singing any part
for real, over the AI take, exactly like any other track.

---

### Recipe B: Add harmony to a phrase you already have

Use this when you have a melody (written or imported) and want two or three parts
under a few bars, not a whole new arrangement.

1. Click the melody's track, then the **Notes** tab at the bottom.
2. Select the notes you want harmonised (drag a box round them with **Select**). Select
   nothing to work on the section under the playhead.
3. Click the **✦** icon on the thin strip at the right edge of the piano roll (or Ctrl+H,
   or Song menu > *Harmonize selection*). The Co-writer slides open beside the notes, set to **Selected notes**. Press
   **Harmonize**: three ideas arrive, **A**, **B** and **C**, each with a short label such as
   "Open, hymn-like" or "Barbershop, ringing".
4. The chosen idea is drawn as dashed, coloured **ghost notes**, one colour per new part
   ("Alto (idea)", "Tenor (idea)"...). Nothing in your song has changed yet.
5. Press **▶** on a card (or Space) to hear it with the song. **Solo** hears it alone;
   **Loop** repeats the bars. Use **←** and **→** to flip between A, B and C.
6. Check the line above **Accept**. It says exactly what will happen, for example
   "new tracks 'Alto', 'Tenor', 'Bass'". **Goes to** changes that:
   - *New track*: each harmony part becomes a new track (usual for harmony).
   - *Replace selection*: the idea takes the place of the notes you selected.
   - *Merge*: added into the same track, replacing only the notes it overlaps.
7. Press **Accept** (or Enter). Not quite right? **More like this** gives three more in
   the same vein; **Reject** (Esc) clears them.

![Co-writer beside the Notes roll, with three harmony ideas](img/cowriter_notes_harmonize.png)

**Steer it with words.** Type in the box above the ideas and press Enter: "darker",
"brighter", "higher", "fewer notes", "busier", or a style ("barbershop", "jazz",
"hymn"). If Acapella Studio does not understand a word it says so, and for harmony an
**Ask Claude** button appears so Claude can interpret it.

---

### Recipe C: Get ideas for a whole section, across every track

It is the same Co-writer panel, switched from **Selected notes** to **Whole section**, so it
works on a stretch of the whole song instead of one track's notes.

1. Click a section in the ruler (Intro, Verse, Chorus...) or set a loop.
2. Open the Co-writer (the **✦** icon at the right edge of the Notes piano roll, or
   Ctrl+Shift+H) and choose **Whole section** at the top. The line under it says what it is working on:
   "Verse · bars 5–12 · Lead + 7 other tracks".
3. Pick an idea button (Harmonize, Bassline...). This is the one time the Co-writer reaches
   outside the piano roll: the ideas are drawn **in the song above**, on the tracks they
   would land on, and the panel says so.
4. Play, compare and **Accept** as in Recipe B.

The tune it builds on is the selected track if it sings in that stretch, otherwise the
highest part (usually the melody).

![Co-writer, Whole section, ideas drawn in the arrangement](img/cowriter_song_harmonize.png)

---

### Recipe D: Write a song from a small idea

You have two bars and do not know where to go next.

1. Write or record your two bars, select them in the Notes tab, open the **✦** Co-writer drawer.
2. **Continue**: two new bars that grow from your motif.
3. Keep one, select the new bars, and try **Answer** for a phrase that replies and comes
   home.
4. **Variation** on a phrase gives you the same bars ornamented, simplified, or with new
   notes on your rhythm, useful for a second verse.
5. Finish with **Ending** (two closing bars that settle on the home note), then use
   **Harmonize** and **Bassline** on the whole thing, or go to Recipe A.

![Co-writer: Continue](img/cowriter_notes_continue.png)

---

### Recipe E: Turn your beatboxing into drums

1. Make a beat track (**+ Add track** > Beat), or open the **Beat Box** tab and press
   **● Record beatbox**, which makes one for you.
2. Record your beatbox like any take. "b" or "boom" becomes a kick, "k" or "pf" a snare,
   "t" or "ts" a hi-hat, and a held "tss" an open hat.
3. **Right-click the take and choose *Convert to beatbox*.** (This step is easy to miss:
   it is only on the right-click menu.) Your recording is muted, not deleted, and drum
   blocks appear in its place.

   ![A take's right-click menu: Harmonize, Arrange this melody and Convert to beatbox all live here](img/clip_menu.png)
4. The **Beat Box** tab now shows the pattern as a grid. Click a cell to add or remove a
   hit. **Quantize** sets how tightly hits sit on the beat and **Swing** pushes every other
   step late.
5. The **Sounds** row at the top uses the cleanest example of each drum from your own
   take. **▶** plays it, **● Re-dub** lets you record a better one, **Built-in** uses the
   synthesised sound instead.
6. To use the beat elsewhere, right-click any track's empty space and choose *Add drums
   here*, or drag a drum block and stretch its right edge to repeat it.

![The Beat Box](img/beatbox.png)

**The other way: keep your real beatbox, just tighter.** If the performance is good and
only the timing is loose, double-click the take instead. The Pitch tab opens on **Beats**:
every hit is marked, and **Tighten** pulls them toward the grid while your own mouth still
makes the sound.

The detector sometimes mixes up snare and hi-hat on a real voice. The grid is there so
you can fix what it gets wrong.

---

### Recipe F: Learn and practise a part

1. Select (or arm) the track you want to learn. Its written notes show in the **Notes** tab.
2. Turn on **Guide** in the transport so the written parts play as reference tones. Solo
   your part to hear just your line, or leave the others on to tune against the chord.
3. Press **Practice** next to Record (or Alt+P). Nothing is recorded.
4. The song plays from the playhead. Your live pitch is drawn over the notes as a moving
   ball and trail: **green** in tune, **amber** close, **red** off. A meter in the
   banner says "ON PITCH ✓", "a little sharp", "too low" and so on, and the note you
   should be singing lights up.
5. Stop (Space) to end the pass and see your score. The notes you missed are outlined in
   red. Press **Sing again** to go round. The drop-down in the banner sets how strict it
   is: *Strict* (±25 cents), *Normal* (±40) or *Relaxed* (±50).
6. **Stop practice ✕** (or Esc) leaves Practice.

![The transport bar: Practice sits beside Record](img/transport.png)

---

### Recipe G: Fix a take's tuning

1. Double-click a sung clip. It opens in the **Pitch** tab.
2. Each sung note is a teal blob; the **amber box** behind it is the written note it
   should hit. Put the blob in the box.
3. **Move pitch** (1): drag a note up or down. It snaps to semitones; hold Alt for fine
   steps. **Move time** (2): drag sideways, or drag an edge to stretch. **Split** (3):
   click where one note should become two.
4. For the whole take at once, use **Auto-tune** in the **Pitch tools** drawer at the right
   edge of the Pitch editor (the sliders icon folds it open or shut) and pick
   *Gentle*, *Standard*, *Tight* or *Hard*. Your hand edits always win over Auto-tune.
5. The **⋯** menu has *Even out the loudness*, *Soften the "s" sounds*, and *Undo every
   note edit on this take*.

Or skip the detail: select a section and press **Ctrl+T** (Tune menu > *Tune this
section*) to tune every clip in it to the written notes.

![The Pitch editor](img/pitch_editor.png)

---

## 3. The tools one by one

### The Co-writer

**What it is:** a musical helper that suggests notes for a few bars of one track. It
always gives three different ideas, lets you hear each one in the song, and only writes
the one you accept, where you say.

**The nine idea buttons:**

| Button | What you get |
|---|---|
| **Harmonize** | Harmony parts under or around the selection: about three ways to voice it |
| **Continue** | Two new bars after the selection, grown from your motif |
| **Variation** | The same bars, ornamented, simplified, or new notes on your rhythm |
| **Answer** | A phrase that answers this one and comes home, in the bars after it |
| **New chords** | Reharmonize: different chords under the same melody, as new harmony parts |
| **Bassline** | A bass part: hymn-like, driving pop, walking, or a drone |
| **Beatbox groove** | A vocal-percussion groove for these bars |
| **Fill / pickup** | A short run at the end of the selection leading into the next note |
| **Ending** | Two closing bars that settle on the home note |

**What it works on:** the switch at the top decides. **Selected notes**: the notes selected in
the Notes tab (with nothing selected, that track's section at the playhead). **Whole
section**: the selected section or loop, across every track. The grey line under the switch
always says which ("Lead · bars 3–4").

**Keys:** ← → compare ideas, Space plays, Enter (or Tab in the roll) accepts, Esc rejects.

**One panel.** Every way in (the **✦** icon beside the piano roll, Ctrl+H, the Song menu, a
clip's right-click *Harmonize → new tracks...*) opens the same drawer at the right edge of
the Notes piano roll. Switching scope drops ideas you had not accepted; nothing in the
song changes.

### Arrange my melody

**What it is:** the whole journey from one sung tune to a finished multi-part arrangement
in your voice, in six guided steps (Recipe A). Use it when you are starting from just a
melody. Use the Co-writer instead when you already have most of the song and want help
with a few bars.

Behind the scenes, step 2 uses the AI engine to hear your notes, steps 3 and 4 use the
theory engine (instant, no internet), and steps 5 and 6 use the AI engine to make and sing
with your voice.

### AI voices

**AI menu:**

- **Make an AI voice...**: a quick copy of your voice from 10 to 20 seconds of you singing.
  No training needed.
- **Train an AI voice...**: about 8 minutes of guided singing across your range, then
  training on your graphics card. Sounds much more like you.
- **Sing tracks in an AI voice...** (Ctrl+Shift+V): tick parts and choose their words (the
  lyrics, or ooh/ah/doo/la). Each part is sung onto its track as a take named *AI voice
  (name)*. Singing again mutes the older AI take.
- **Manage AI voices...**: rename, re-make, export or remove voices. Voices work in every song.

### Beat Box

The tab for drum patterns made from your own mouth (Recipe E). Patterns work like FL
Studio's: a drum block in the song is a copy of a pattern, so editing the pattern changes
every copy. Right-click a block and choose *Make unique* to change one on its own.

### Practice

A mode, not a separate screen: it draws your live pitch over whichever editor you have
open (Notes or Pitch) and scores each pass (Recipe F). It listens to the armed vocal track,
or else the selected one.

### Pitch editor

Note-by-note tuning and tidying of one take (Recipe G). It can also open a beatbox take on
**Beats** to tighten its timing.

### Claude, your producer

**AI > Talk to Claude** (Ctrl+Shift+K), or Ctrl+K and type a question. Ask for anything in
plain words: "pan the altos a little left and put some reverb on the chorus", "label bars 9
to 16 as the bridge". Hold **Hold to talk** to speak instead of typing. Each request is one
undo step. It needs Claude switched on in **AI > Claude settings...** (your Claude
subscription, or an API key).

**AI > Check notes against the sheet music...** has Claude compare your tracks with the PDF
they came from and fix the pitches and lyrics you tick.

---

## 4. Quick answers

**Will the co-writer change my song?** Not until you press Accept, and Accept is one undo.

**Do I need internet or a Claude account?** Not for the Co-writer, the arranging, the Beat
Box, Practice or the Pitch editor. Only for the *Ask Claude* buttons and Talk to Claude.

**Do I need the AI engine?** Only to hear a recording as notes (step 2 of Arrange my melody,
Import from a recording) and for AI voices.

**My melody's rhythm changed after Arrange my melody.** *Restyle my melody too* was ticked on
the Style step. Go Back to Style, untick it, and arrange again. Your original take was muted,
not deleted.

**Where did "Add a harmony" in the pitch editor go?** Harmonies are now new tracks, made by
the Co-writer. Right-click a take and choose *Harmonize → new tracks...*.

**Where is Convert to beatbox?** On the right-click menu of a beatbox take, or of a beat
track's name.
