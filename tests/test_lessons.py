"""Learn Acapella Studio (ui/lessons.py): the hands-on lessons walk the real window on a copy of the demo song.

Every step of every lesson points at a real control, says what to do in plain words, and a step that asks
you to do something moves on by itself once it is done (here, done the way "Show me" or a user would).
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["ACAPELLA_NO_AUDIO"] = "1"

from PySide6.QtWidgets import QApplication  # noqa: E402

from acapella import demo_song  # noqa: E402
from acapella.core.studio import Studio  # noqa: E402
from acapella.ui import theme  # noqa: E402

#: Words a first-time user is not expected to know: each lesson that uses one explains it.
JARGON = ("track", "clip", "playhead", "take", "comp", "punch", "fader", "pan", "reverb", "export")


@pytest.fixture(scope="module")
def qt_app():
    app = QApplication.instance() or QApplication([])
    theme.apply(app)
    return app


@pytest.fixture(scope="module")
def config(tmp_path_factory):
    previous = os.environ.get("ACAPELLA_CONFIG_DIR")
    os.environ["ACAPELLA_CONFIG_DIR"] = str(tmp_path_factory.mktemp("lessons-cfg"))
    try:
        demo_song.ensure_demo()
        yield
    finally:
        if previous is not None:
            os.environ["ACAPELLA_CONFIG_DIR"] = previous
        else:
            os.environ.pop("ACAPELLA_CONFIG_DIR", None)


@pytest.fixture()
def window(config, qt_app):
    from acapella.ui.main_window import MainWindow

    studio = Studio()
    win = MainWindow(studio)
    win.resize(1600, 1000)
    win.show()
    pump(qt_app, 0.2)
    try:
        yield win
    finally:
        coach = getattr(win, "_coach", None)
        if coach is not None:
            coach.stop()
        win._timer.stop()
        studio.session._dirty = False
        win.close()
        studio.engine.close()


def pump(app, seconds: float = 0.05) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.005)


def test_the_lessons_cover_a_beginners_journey_in_plain_words():
    from acapella.ui.lessons import lessons

    all_lessons = lessons()
    keys = [lesson.key for lesson in all_lessons]
    assert keys == ["basics", "record", "comp", "punch", "pitch", "harmony", "mix", "share"]
    words = " ".join(s.title + " " + s.text + " " + s.task for lesson in all_lessons for s in lesson.steps).lower()
    for word in JARGON:
        assert word in words, word
    for lesson in all_lessons:
        assert lesson.steps and 1 <= lesson.minutes <= 6
        for step in lesson.steps:
            assert len(step.text.split()) <= 75, step.title           # a short paragraph, not a manual
            assert not step.task or len(step.task.split()) <= 20, step.task
            if step.task and step.watch is None and step.done is None:
                # Nothing can tell it is done: the card says Skip, so it must be something optional.
                assert step.title in {"Listen to one take"}, step.title
    comp = next(lesson for lesson in all_lessons if lesson.key == "comp")
    comp_words = " ".join(s.text + " " + s.task for s in comp.steps).lower()
    for idea in ("take", "comping", "drag across", "double-click", "ctrl+z", "ctrl+up", "stars", "▶"):
        assert idea in comp_words, idea


def test_every_step_points_at_a_real_control(window, qt_app):
    from acapella.ui import lessons

    for lesson in lessons.lessons():
        coach = window.start_lesson(lesson.key)
        assert coach is not None, lesson.key
        if lesson.demo:
            assert lessons.is_lesson_song(window) and window.studio.project.name == demo_song.TITLE
        for i, step in enumerate(lesson.steps):
            coach.go(i)
            pump(qt_app)
            assert coach.index == i
            assert coach.card.isVisible() and coach.card.title.text() == step.title
            if step.target is not None:
                hole = coach.target_rect()
                assert not hole.isNull(), f"{lesson.key}: {step.title}"
                # The card never covers what it points at.
                assert not coach.card.geometry().intersects(hole.adjusted(6, 6, -6, -6)) or \
                    hole.width() > window.width() // 2 or hole.height() > window.height() // 2, step.title
            assert window.rect().contains(coach.card.geometry()), step.title
        coach.go(len(lesson.steps))                                    # Finish
        pump(qt_app)
        assert window._coach is None
        assert lesson.key in window.studio.prefs.lessons_done
        assert window.learn_page.rows[lesson.key].tick.text() == "✓"


def test_the_comping_lesson_moves_on_when_each_step_is_done(window, qt_app):
    from acapella.ui import lessons

    coach = window.start_lesson("comp")
    studio = window.studio
    lead = lessons.lead_track(window)
    assert lead is not None and lead.name == "Lead"
    titles = [s.title for s in coach.lesson.steps]

    def at(title: str) -> None:
        coach.go(titles.index(title))
        pump(qt_app)

    def moves_on(title: str, do) -> None:
        at(title)
        last = titles.index(title) == len(titles) - 1
        assert coach.card.next.text() == ("Finish" if last else "Skip")
        do()
        pump(qt_app, 0.05)
        coach.tick()
        assert coach.card.task.text().startswith("✓"), title
        pump(qt_app, (coach.CHEER_MS + 200) / 1000)
        if last:
            assert window._coach is None and "comp" in studio.prefs.lessons_done
        else:
            assert coach.index == titles.index(title) + 1, title

    # Show the takes: select the Lead; then pin them with the layers button on its header.
    moves_on("Show the takes", lambda: window.arrangement._select_track(lead.id))
    moves_on("Keep them open", lambda: lessons._header_part(window, "takes_pill").click())
    assert lead.show_takes
    # Rate: a star on any take.
    take = next(t for t in studio.project.takes if t.track_id == lead.id)
    moves_on("Rate as you listen", lambda: studio.rate_take(take.id, 1 if take.rating != 1 else 2))
    # Pick the best stretch: the comp changes (Show me does it the way a drag does).
    before = lessons._lead_comp(window)
    moves_on("Pick the best stretch", coach.show_me)
    assert lessons._lead_comp(window) != before
    # Double-click a take: the whole take for the section.
    chorus = lessons._section(window, "Chorus")
    first = next(t for t in studio.project.takes if t.track_id == lead.id)
    moves_on("A whole take at once", lambda: studio.use_take_for_section(first.id, chorus.id))
    # Hide the takes again.
    moves_on("Hide the takes", coach.show_me)
    assert not lead.show_takes


def test_a_lesson_never_blocks_the_window(window, qt_app):
    """The ring lets clicks through and the card is small: the lesson is done on the real controls."""
    from PySide6.QtCore import Qt

    coach = window.start_lesson("basics")
    assert coach.ring.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    assert coach.card.width() < window.width() // 2 and coach.card.height() < window.height() // 2
    # Solo through the real S button on the Lead: the step notices.
    titles = [s.title for s in coach.lesson.steps]
    coach.go(titles.index("Hear one voice alone"))
    from acapella.ui import lessons

    lessons._header_part(window, "solo").click()
    coach.tick()
    assert coach.card.task.text().startswith("✓")


def test_a_new_lesson_replaces_the_last_lesson_song_without_asking(window, qt_app, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from acapella.ui import lessons

    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: asked.append(a) or QMessageBox.StandardButton.Cancel)
    window.start_lesson("basics")
    first = window.studio.session.folder
    window.studio.session.commit("test") if hasattr(window.studio.session, "commit") else None
    window.start_lesson("comp")
    assert not asked
    assert window.studio.session.folder != first and lessons.is_lesson_song(window)
    # Your own song with unsaved changes: Acapella Studio asks first (and Cancel keeps it).
    window._coach.stop()
    window.studio.new_project()
    window.studio.add_track("Mine")
    assert window.studio.session.dirty
    assert window.start_lesson("comp") is None and asked
    assert [t.name for t in window.studio.project.tracks][-1] == "Mine"


def test_help_offers_the_lessons_on_f1_and_the_quick_tour(window):
    found = {}
    for menu_action in window.menuBar().actions():
        menu = menu_action.menu()
        for action in menu.actions() if menu else []:
            found[(menu_action.text().replace("&", ""), action.text().replace("&", ""))] = action
    learn = found[("Help", "Learn Acapella Studio (lessons)")]
    assert learn.shortcut().toString() == "F1" and learn.toolTip()
    assert ("Help", "Quick tour") in found
    learn.trigger()
    assert window.left_panel.current_key() == "learn" and window.learn_page.isVisible()


def test_the_quick_tour_folds_the_effects_chain_it_opened(window, qt_app):
    """On a laptop an open chain left the Mixer with no room for faders after the tour."""
    window.start_lesson("basics")
    window._coach.stop()
    pane = window.mixer_pane
    assert not pane.chain_toggle.isChecked()
    window.show_tour()
    tour = window._tour
    titles = [item.title for item in tour.items]
    tour.go(titles.index("Effects"))
    pump(qt_app, 0.1)
    tour.go(len(tour.items))
    pump(qt_app, 0.1)
    assert not pane.chain_toggle.isChecked()


def test_the_tour_recommends_the_demo_on_an_empty_song(window, qt_app):
    window.show_tour()
    tour = window._tour
    assert not window.studio.project.tracks
    assert tour.demo.property("role") == "primary" and "recommended" in tour.demo.text()
    tour.finish()
