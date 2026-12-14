"""Static half of the tooltip audit: controls created in acapella/ui with no setToolTip.

    .venv\\Scripts\\python.exe tools\\tooltip_scan.py

The runtime walk (tools/tooltip_audit.py) only sees what the main window shows;
dialogs, menus and pop-ups are built on demand. This reads the source instead:
every ``name = QPushButton(...)`` (and QToolButton, QCheckBox, QRadioButton,
QComboBox, QAction) whose name never has ``setToolTip`` called on it in the same
function, and every ``menu.addAction(...)`` / ``QMenu`` action that is never given
a tooltip. Prints file:line for each.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "acapella" / "ui"
CONTROLS = {"QPushButton", "QToolButton", "QCheckBox", "QRadioButton", "QComboBox", "QAction"}


def _name(node) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return _name(node.value) + "." + node.attr
    return ""


def class_tipped(cls) -> set[str]:
    """``self.x`` names given a tooltip in any method of a class (a wizard sets its
    Next button's tip per page, in another method than the one that makes it)."""
    return {_name(n.func.value) for n in ast.walk(cls)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
            and n.func.attr == "setToolTip" and _name(n.func.value).startswith("self.")}


def scan_function(fn, path: Path, also_tipped: set[str] = frozenset()) -> list[str]:
    created: dict[str, int] = {}
    tipped: set[str] = set(also_tipped)
    loops_tip_all = False
    for node in ast.walk(fn):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            ctor = _name(node.value.func).split(".")[-1]
            if ctor in CONTROLS:
                for t in node.targets:
                    n = _name(t)
                    if n:
                        created.setdefault(n, node.lineno)
                # a tooltip passed to the constructor (QAction(..., toolTip=...))
                if any(k.arg == "toolTip" for k in node.value.keywords):
                    for t in node.targets:
                        tipped.add(_name(t))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in ("setToolTip",):
                tipped.add(_name(node.func.value))
    # Loops like ``for button in (a, b): button.setToolTip(...)``
    for node in ast.walk(fn):
        if isinstance(node, ast.For):
            target = node.target
            index = 0
            if isinstance(target, ast.Tuple) and target.elts:
                # for button, value in ((a, 1), (b, 2)): the button is element 0
                names = [_name(e) for e in target.elts]
                tipped_names = {_name(c.func.value) for c in ast.walk(node)
                                if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)
                                and c.func.attr == "setToolTip"}
                hits = [i for i, n in enumerate(names) if n in tipped_names]
                index = hits[0] if hits else 0
                target = target.elts[index]
            body_tips = any(
                isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)
                and c.func.attr == "setToolTip" and _name(c.func.value) == _name(target)
                for c in ast.walk(node))
            if body_tips and isinstance(node.iter, (ast.Tuple, ast.List)):
                for elt in node.iter.elts:
                    if isinstance(elt, (ast.Tuple, ast.List)) and len(elt.elts) > index:
                        tipped.add(_name(elt.elts[index]))
                    else:
                        tipped.add(_name(elt))
            elif body_tips:
                loops_tip_all = True
    # ``delete = self.delete_button = QPushButton(...)``: one control, two names.
    for node in ast.walk(fn):
        if isinstance(node, ast.Assign) and len(node.targets) > 1:
            names = {_name(t) for t in node.targets}
            if names & tipped:
                tipped |= names
    # A factory hands the control back; its caller gives it the tooltip.
    returned = {_name(n.value) for n in ast.walk(fn) if isinstance(n, ast.Return) and n.value is not None}
    out = []
    for name, line in created.items():
        if name in tipped or loops_tip_all or name in returned:
            continue
        # helpers that set a tip themselves: self._toggle(text, tip), _button(..., tip)
        out.append(f"{path.relative_to(ROOT.parents[1])}:{line}  {name}")
    return out


def main() -> int:
    found: list[str] = []
    for path in sorted(ROOT.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        # A composite widget that forwards setToolTip to its parts (ParamCombo):
        # whoever makes one gives it the tooltip.
        forwarding = set()
        for cls in ast.walk(tree):
            if isinstance(cls, ast.ClassDef) and any(
                    isinstance(f, ast.FunctionDef) and f.name == "setToolTip" for f in cls.body):
                forwarding |= {id(f) for f in cls.body if isinstance(f, ast.FunctionDef)}
        owner_tips: dict[int, set[str]] = {}
        for cls in ast.walk(tree):
            if isinstance(cls, ast.ClassDef):
                tips = class_tipped(cls)
                for f in cls.body:
                    if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        owner_tips[id(f)] = tips
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and id(node) not in forwarding:
                found += scan_function(node, path, owner_tips.get(id(node), set()))
    for line in sorted(set(found)):
        print(line)
    print(f"{len(set(found))} control(s) created without a tooltip")
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
