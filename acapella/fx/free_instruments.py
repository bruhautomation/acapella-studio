"""Free VST3 instruments: the instrument half of the free-plug-in catalogue
(acapella/fx/plugin_library.py), in the shape the instrument picker lists.

Some install with one click (open source, pinned and checksummed); the rest open the
maker's official page ("Get it"), never accepting terms on the user's behalf.
"""
from __future__ import annotations

from dataclasses import dataclass

from . import plugin_library as lib


@dataclass(frozen=True)
class FreeInstrument:
    name: str
    maker: str
    what: str
    url: str
    match: tuple[str, ...]
    account: bool = False
    id: str = ""
    installable: bool = False


CATALOG: tuple[FreeInstrument, ...] = tuple(
    FreeInstrument(e.name, e.maker, e.what, e.page, e.match, e.account, e.id, e.installable)
    for e in lib.CATALOG if e.category in lib.INSTRUMENT_TYPES and e.id != "dave-choir"
)


def installed(entry: FreeInstrument, plugin_names: list[str]) -> bool:
    """Is ``entry`` among the scanned plug-ins (by name)?"""
    names = [n.lower() for n in plugin_names]
    return any(word in name for word in entry.match for name in names)
