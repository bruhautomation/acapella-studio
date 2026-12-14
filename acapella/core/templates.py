"""Song templates: a new song that starts with its parts, buses and effects set up.

Three come with Acapella Studio (SATB choir, 5-part pop a cappella, vocal band). "Save as
template" keeps any song's layout -- its parts, buses, sends, effects, master,
tempo, key and sections -- without its recordings, notes or automation, as a
JSON file in the templates folder (``<settings>/templates`` unless the
preferences name another).
"""
from __future__ import annotations

import copy
import datetime as dt
import json
import re
from pathlib import Path

from ..fx import presets
from ..util.ids import new_id
from ..util.serial import from_jsonable, to_jsonable
from .model import ROLE_COLORS, Bus, FxSlot, PartRole, Project, ScorePart, Send, Track

SUFFIX = ".strata-template.json"

def _colour(role: PartRole) -> str:
    return ROLE_COLORS.get(role, "#8B5CFF")


def _part(project: Project, name: str, role: PartRole, output: str = "master") -> Track:
    colour = _colour(role)
    part = ScorePart(id=new_id("part"), name=name, role=role, color=colour)
    project.score.parts.append(part)
    track = Track(id=new_id("trk"), name=name, role=role, color=colour,
                  fx=presets.for_role(role), part_id=part.id, output=output)
    project.tracks.append(track)
    return track


def _reverb_return(project: Project, name: str = "Reverb return", size: float = 0.6) -> Bus:
    bus = Bus(id=new_id("bus"), name=name, color="#4f7a8a")
    bus.fx.slots.append(FxSlot(kind="builtin", name="reverb", params={
        "room_size": size, "damping": 0.5, "wet_level": 1.0, "dry_level": 0.0, "width": 1.0}))
    project.buses.append(bus)
    return bus


def _delay_return(project: Project) -> Bus:
    bus = Bus(id=new_id("bus"), name="Delay return", color="#4f7a8a")
    bus.fx.slots.append(FxSlot(kind="builtin", name="delay", params={
        "delay_seconds": 0.375, "feedback": 0.3, "mix": 1.0}))
    project.buses.append(bus)
    return bus


def _choir_bus(project: Project, name: str = "Choir") -> Bus:
    bus = Bus(id=new_id("bus"), name=name, fx=presets.choir_bus())
    project.buses.append(bus)
    return bus


def _satb(project: Project) -> None:
    choir = _choir_bus(project)
    reverb = _reverb_return(project, "Hall return", 0.75)
    for name, role in (("Soprano", PartRole.SOPRANO), ("Alto", PartRole.ALTO),
                       ("Tenor", PartRole.TENOR), ("Bass", PartRole.BASS)):
        track = _part(project, name, role, choir.id)
        track.sends.append(Send(target=reverb.id, level_db=-10.0))


def _pop5(project: Project) -> None:
    backing = _choir_bus(project, "Backing")
    reverb = _reverb_return(project)
    delay = _delay_return(project)
    lead = _part(project, "Lead", PartRole.LEAD)
    lead.sends += [Send(target=reverb.id, level_db=-12.0), Send(target=delay.id, level_db=-16.0)]
    for name, role in (("High harmony", PartRole.HARMONY), ("Mid harmony", PartRole.HARMONY),
                       ("Low harmony", PartRole.HARMONY)):
        _part(project, name, role, backing.id).sends.append(Send(target=reverb.id, level_db=-10.0))
    _part(project, "Bass", PartRole.VOCAL_BASS).sends.append(Send(target=reverb.id, level_db=-24.0))
    _part(project, "Vocal percussion", PartRole.VOCAL_PERCUSSION)
    # The backing ducks a little under the lead: a compressor keyed by the lead.
    backing.fx.slots.append(FxSlot(kind="builtin", name="compressor", params={
        "threshold_db": -30.0, "ratio": 2.0, "attack_ms": 10.0, "release_ms": 180.0,
        "sidechain": lead.id}))


def _band(project: Project) -> None:
    band = _choir_bus(project, "Band")
    reverb = _reverb_return(project, "Room return", 0.4)
    lead = _part(project, "Lead", PartRole.LEAD)
    lead.sends.append(Send(target=reverb.id, level_db=-12.0))
    for name, role in (("Tenor", PartRole.TENOR), ("Baritone", PartRole.BARITONE)):
        _part(project, name, role, band.id).sends.append(Send(target=reverb.id, level_db=-12.0))
    _part(project, "Vocal bass", PartRole.VOCAL_BASS)
    _part(project, "Vocal percussion", PartRole.VOCAL_PERCUSSION)


BUILTIN = {
    "SATB choir": (_satb, "Soprano, alto, tenor and bass into a choir bus, with a hall reverb return."),
    "5-part pop a cappella": (_pop5, "Lead, three harmonies, vocal bass and vocal percussion; "
                                     "reverb and delay returns, and the backing ducks under the lead."),
    "Vocal band": (_band, "Lead, tenor, baritone, vocal bass and vocal percussion, with a room reverb."),
}


def templates_dir(prefs=None) -> Path:
    custom = getattr(prefs, "templates_dir", "") if prefs is not None else ""
    if custom:
        return Path(custom)
    from .prefs import settings_dir
    return settings_dir() / "templates"


def user_templates(prefs=None) -> dict[str, Path]:
    folder = templates_dir(prefs)
    if not folder.is_dir():
        return {}
    return {p.name[: -len(SUFFIX)]: p for p in sorted(folder.glob(f"*{SUFFIX}"))}


def names(prefs=None) -> list[str]:
    return list(BUILTIN) + [n for n in user_templates(prefs) if n not in BUILTIN]


def build(name: str, prefs=None, song_name: str = "Untitled Song") -> Project:
    """A new song from a template (built-in or the user's own)."""
    now = dt.datetime.now().isoformat(timespec="seconds")
    if name in BUILTIN:
        project = Project(name=song_name, created=now, modified=now)
        project.master.fx = presets.master_transparent()
        BUILTIN[name][0](project)
        return project
    path = user_templates(prefs).get(name)
    if path is None:
        raise KeyError(f"no template called {name!r}")
    data = json.loads(path.read_text(encoding="utf-8"))
    project = from_jsonable(Project, data.get("project", data))
    _fresh_ids(project)
    project.name, project.created, project.modified = song_name, now, now
    return project


def strip(project: Project) -> Project:
    """The layout of a song, without anything sung, written or drawn."""
    out = copy.deepcopy(project)
    out.takes, out.clips, out.pattern_clips, out.progress = [], [], [], {}
    for part in out.score.parts:
        part.notes = []
    for track in out.tracks:
        track.automation = {}
        track.armed = track.solo = track.frozen = False
        track.show_takes = False
        # Files in this song's audio folder are not carried into a template.
        track.frozen_file = ""
        inst = getattr(track, "instrument", None)
        if inst is not None and getattr(inst, "sampler", None) is not None:
            inst.sampler.file = ""
            inst.sampler.slices = []
    for pattern in out.patterns:
        # The takes these point into are gone with the takes above.
        pattern.sounds = []
        pattern.source_take_id = ""
    out.score.source_file = ""
    out.score.markers = []
    return out


def save(project: Project, name: str, prefs=None) -> Path:
    clean = re.sub(r'[<>:"/\\|?*]+', "-", name).strip(" .")
    if not clean:
        raise ValueError("a template needs a name")
    folder = templates_dir(prefs)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{clean}{SUFFIX}"
    payload = {"template": clean, "project": to_jsonable(strip(project))}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    tmp.replace(path)
    return path


def _fresh_ids(project: Project) -> None:
    """New ids for every part and bus, rewriting the references between them, so
    two songs made from one template never share ids (and caches)."""
    mapping: dict[str, str] = {}
    for part in project.score.parts:
        mapping[part.id] = part.id = new_id("part")
    for bus in project.buses:
        old = bus.id
        bus.id = new_id("bus")
        mapping[old] = bus.id
    for track in project.tracks:
        old = track.id
        track.id = new_id("trk")
        mapping[old] = track.id
    for track in project.tracks:
        track.part_id = mapping.get(track.part_id, track.part_id)
        track.output = mapping.get(track.output, track.output)
        track.overdub_of = mapping.get(track.overdub_of, track.overdub_of)
        for send in track.sends:
            send.target = mapping.get(send.target, send.target)
    for group in project.groups:
        group.track_ids = [mapping.get(t, t) for t in group.track_ids]
    for rack in project.racks:
        rack.members = {mapping.get(t, t): p for t, p in rack.members.items()}
        for row in rack.rows:
            row.track_id = mapping.get(row.track_id, row.track_id)
    for bus in project.buses:
        bus.output = mapping.get(bus.output, bus.output)
    for owner in [*project.tracks, *project.buses, project.master]:
        for slot in owner.fx.slots:
            key = (slot.params or {}).get("sidechain")
            if key:
                slot.params["sidechain"] = mapping.get(key, key)
