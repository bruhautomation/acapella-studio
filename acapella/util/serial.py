"""Tolerant dataclass <-> JSON conversion.

Forward/backward compatible on purpose: unknown keys in a saved project are
ignored, missing keys fall back to the field default. A project written by an
older build of the app must still open in a newer one.
"""
from __future__ import annotations

import dataclasses
import enum
import types
import typing
from typing import Any, get_args, get_origin

_HINT_CACHE: dict[type, dict[str, Any]] = {}


def _hints(cls: type) -> dict[str, Any]:
    if cls not in _HINT_CACHE:
        _HINT_CACHE[cls] = typing.get_type_hints(cls)
    return _HINT_CACHE[cls]


_PLAIN = frozenset((str, int, float, bool, type(None)))
#: Per class: the field names to write (transient ones left out), or False for "not a dataclass".
_FIELD_NAMES: dict[type, tuple[str, ...] | bool] = {}


def to_jsonable(obj: Any) -> Any:
    """Convert dataclasses / enums / containers into JSON-safe primitives.

    This runs on every edit (the undo history snapshots the whole project), so the common cases come
    first and each class's field list is worked out once. The general version below asked
    ``dataclasses.fields()`` and checked metadata for every one of the ~330,000 objects in a
    five-part, four-minute song -- about 48 ms of frozen interface per edit.
    """
    t = type(obj)
    if t in _PLAIN:
        return obj
    if t is list or t is tuple:
        return [to_jsonable(v) for v in obj]
    if t is dict:
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    names = _FIELD_NAMES.get(t)
    if names is None:
        if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
            names = tuple(f.name for f in dataclasses.fields(obj) if not f.metadata.get("transient"))
        else:
            names = False
        _FIELD_NAMES[t] = names
    if names:
        return {n: to_jsonable(getattr(obj, n)) for n in names}
    return _to_jsonable_general(obj)


def _to_jsonable_general(obj: Any) -> Any:
    """Everything else: enums, sets, subclasses of the containers, numpy scalars passed through."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        out = {}
        for f in dataclasses.fields(obj):
            if f.metadata.get("transient"):
                continue
            out[f.name] = to_jsonable(getattr(obj, f.name))
        return out
    if isinstance(obj, enum.Enum):
        return obj.value
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, complex):
        raise TypeError("complex is not serialisable")
    return obj


def from_jsonable(tp: Any, data: Any) -> Any:
    """Rebuild a value of type ``tp`` from ``data``."""
    if tp is Any or tp is None:
        return data

    origin = get_origin(tp)

    # Optional[X] / Union[...] -- take the first arm that isn't None.
    # Both spellings: typing.Optional[X] and the newer X | None, which report
    # different origins. Missing the second would quietly hand back raw dicts
    # instead of rebuilding the dataclass inside an optional field.
    if origin is typing.Union or origin is types.UnionType:
        args = [a for a in get_args(tp) if a is not type(None)]
        if data is None:
            return None
        # An arm that matches the stored type exactly wins, before the arms are
        # tried in order. bool is a subclass of int, so `float | str | bool`
        # sent a stored True down the float arm and loaded it back as 1.0 --
        # which a VST3's boolean parameter then refuses, silently, on setattr.
        if type(data) in args:
            return data
        for arm in args:
            try:
                return from_jsonable(arm, data)
            except Exception:  # noqa: BLE001 - try the next arm
                continue
        return data

    if origin in (list, set, tuple):
        args = get_args(tp)
        item_t = args[0] if args else Any
        seq = [from_jsonable(item_t, v) for v in (data or [])]
        return set(seq) if origin is set else (tuple(seq) if origin is tuple else seq)

    if origin is dict:
        args = get_args(tp)
        kt, vt = (args + (Any, Any))[:2]
        return {
            (kt(k) if kt in (int, float) else k): from_jsonable(vt, v)
            for k, v in (data or {}).items()
        }

    if isinstance(tp, type) and issubclass(tp, enum.Enum):
        try:
            return tp(data)
        except ValueError:
            # Unknown enum value from a newer file: fall back to the first member.
            return list(tp)[0]

    if dataclasses.is_dataclass(tp):
        if not isinstance(data, dict):
            raise TypeError(f"expected dict for {tp.__name__}, got {type(data).__name__}")
        hints = _hints(tp)
        kwargs = {}
        for f in dataclasses.fields(tp):
            if f.name not in data or f.metadata.get("transient"):
                continue
            kwargs[f.name] = from_jsonable(hints.get(f.name, Any), data[f.name])
        return tp(**kwargs)

    if tp is float and isinstance(data, int):
        return float(data)
    return data
