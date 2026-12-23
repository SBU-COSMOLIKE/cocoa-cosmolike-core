"""Configure autodoc against the Python sources without building native code."""

from importlib import import_module
from pathlib import Path
import re
import sys
from textwrap import dedent
from types import ModuleType

from sphinx.ext.autodoc.mock import mock


MOCK_IMPORTS = [
    "cosmolike_core._cosmolike_core",
    "cosmolike_core.theory.bihalofit._native",
    "cobaya.log",
    "cobaya.parameterization",
    "cobaya.yaml",
    "camb",
    "getdist",
    "matplotlib",
    "mpi4py",
    "schwimmbad",
    "nautilus",
    "emcee",
    "derivkit",
    "baccoemu",
    "euclidemu2",
]


def configure(root: Path, config: dict) -> None:
    """Mirror the wheel layout and initialize the autodoc configuration."""
    sys.path[:0] = [str(root / "python"), str(root)]
    config["autodoc_mock_imports"] = MOCK_IMPORTS.copy()
    config["autodoc_preserve_defaults"] = True
    config["napoleon_custom_sections"] = [
        ("Side effects", "returns_style"),
        ("Array layout", "returns_style"),
    ]

    # The Cobaya adapters need a real Python base class for introspection.
    # Inheriting from an autodoc mock would mark the adapters as mocked too.
    class Theory:
        pass

    Theory.__module__ = "cobaya.theory"
    Theory.__qualname__ = "Theory"
    cobaya = ModuleType("cobaya")
    cobaya.__path__ = []
    cobaya_theory = ModuleType("cobaya.theory")
    cobaya_theory.Theory = Theory
    cobaya.theory = cobaya_theory
    sys.modules["cobaya"] = cobaya
    sys.modules["cobaya.theory"] = cobaya_theory

    # CMake installs these source directories beside the standalone Python
    # package. Extend its search paths the same way for documentation.
    with mock(MOCK_IMPORTS):
        theory = import_module("cosmolike_core.theory")
        bihalofit = import_module("cosmolike_core.theory.bihalofit")
    theory.__path__.append(str(root / "theory"))
    bihalofit.__path__.append(str(root / "theory" / "bihalofit"))


# A parameter entry starts with names at the indentation of the Arguments
# block. Restricting the match to that column avoids confusing expressions
# in the descriptions, such as "w0pwa = w + wa", with new arguments.
_PARAMETER = r"\*{0,2}[A-Za-z_]\w*(?:/\w+)?"
_ARGUMENT = re.compile(
    rf"^(\s+)({_PARAMETER}(?:,\s*{_PARAMETER})*)\s*[:=]\s*(.*)$"
)
_WRAPPED_NAMES = re.compile(r"^\s*\w+(?:,\s*\w+)*,\s*$")
_BULLET = re.compile(r"^(?:[-+*]|\d+[.)])\s+")
_ALIGNED = re.compile(r"^(?:--[A-Za-z][\w-]*(?:\s*/\s*--[\w-]+)?\s*$|\S.*?\s{2,}\S)")


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def _block_end(lines: list[str], start: int, indent: int) -> int:
    """Find the end of an indented block, including internal blank lines."""
    end = start
    while end < len(lines):
        if lines[end].strip() and _indent(lines[end]) < indent:
            break
        end += 1
    return end


def _dedent(lines: list[str]) -> list[str]:
    return dedent("\n".join(lines)).splitlines()


def _arguments(lines: list[str]) -> list[str]:
    """Adapt aligned argument entries and names wrapped across two lines."""
    base = min(_indent(line) for line in lines if line.strip())
    result = []
    index = 0
    while index < len(lines):
        line = lines[index]
        index += 1
        if line.strip() and _indent(line) == base:
            while _WRAPPED_NAMES.fullmatch(line) and index < len(lines):
                line = line.rstrip() + " " + lines[index].lstrip()
                index += 1
            entry = _ARGUMENT.fullmatch(line)
            if entry:
                names = []
                for param in entry[2].split(","):
                    param = param.strip()
                    # The source also abbreviates a paired range as
                    # logk_min/max. Spell out both parameter names.
                    name, sep, suffix = param.partition("/")
                    names.append(name)
                    if sep:
                        prefix, _, _ = name.rpartition("_")
                        names.append(prefix + "_" + suffix)
                line = f"{entry[1]}{', '.join(names)}: {entry[3]}"
            elif result:
                # Occasionally the continuation of an entry is at the
                # same indentation as the parameter itself.
                line = " " * (base + 4) + line.lstrip()
        result.append(line)
    return result


def _literal(block: list[str]) -> list[str]:
    """Preserve the source's fixed-column module maps, formulas and examples."""
    return ["", "::", "", *["    " + line if line else "" for line in block], ""]


def _format_prose(lines: list[str]) -> list[str]:
    """Give plain-text maps and lists explicit reST block boundaries.

    Python docstrings often align a map or an example using spaces, or
    place a list immediately after a sentence. The aligned text becomes
    a literal block so its columns and arithmetic remain intact.
    """
    result = []
    index = 0
    while index < len(lines):
        line = lines[index]
        if not line.strip():
            result.append("")
            index += 1
            continue

        indent = _indent(line)
        if line.rstrip().endswith("::") or line.lstrip().startswith(".. "):
            end = _block_end(lines, index + 1, indent + 1)
            result.extend(lines[index:end])
            index = end
        elif bullet := _BULLET.match(line.lstrip()):
            # Normalize each list item independently. A source bullet can
            # itself contain a displayed equation or a column-aligned map.
            end = index + 1
            while end < len(lines):
                entry = lines[end]
                if entry.strip() and _indent(entry) <= indent:
                    break
                end += 1
            marker = bullet.group()
            body = [line.lstrip()[len(marker):]]
            body.extend(
                entry[min(_indent(entry), indent + len(marker)):]
                for entry in lines[index + 1:end]
            )
            body = _format_prose(body)
            result.extend(["", marker + body[0]])
            result.extend(" " * len(marker) + entry if entry else "" for entry in body[1:])
            result.append("")
            index = end
        elif indent:
            end = _block_end(lines, index, indent)
            result.extend(_literal(_dedent(lines[index:end])))
            index = end
        elif _ALIGNED.match(line):
            # A fixed-column map can begin at the left margin too (for
            # example, the hybrid sampler's command-line options).
            end = index + 1
            while end < len(lines):
                entry = lines[end]
                if entry.strip() and not _indent(entry) and not _ALIGNED.match(entry):
                    break
                end += 1
            result.extend(_literal(lines[index:end]))
            index = end
        else:
            result.append(line)
            index += 1
    return result


# These sections in the source are free-form prose rather than a list of
# exception types or a "type: description" return annotation. Using a
# reST field keeps the full paragraphs and nested layouts together.
_PROSE_FIELDS = {
    "Returns:": "returns",
    "Raises:": "raises",
    "Side effects:": "Side effects",
    "Array layout:": "Array layout",
}


def process_docstring(app, what, name, obj, options, lines) -> None:
    """Translate the source argument style before Napoleon parses it."""
    result = []
    prose = []
    index = 0
    while index < len(lines):
        line = lines[index]
        if line == "Arguments:" or line in _PROSE_FIELDS:
            end = _block_end(lines, index + 1, 1)
            body = lines[index + 1:end]
            if not any(entry.strip() for entry in body):
                prose.append(line)
                index += 1
                continue

            result.extend(_format_prose(prose))
            prose = []
            if line == "Arguments:":
                result.extend(["", line, *_arguments(body), ""])
            else:
                field = _PROSE_FIELDS[line]
                body = _format_prose(_dedent(body))
                result.extend(["", f":{field}:"])
                result.extend("    " + entry if entry else "" for entry in body)
                result.append("")
            index = end
        else:
            prose.append(line)
            index += 1
    result.extend(_format_prose(prose))
    lines[:] = result


# Keep existing literal spans and valid emphasis. In plain prose the
# asterisks, bars and trailing underscores denote calculation expressions,
# wildcard patterns and Python names, not reST substitutions or links.
_INLINE_MARKUP = re.compile(
    r"(``[^\x60]*``|`[^\x60]*`"
    r"|(?<!\w)\*\*[^*\s](?:[^*]*?[^*\s])?\*\*(?!\w)"
    r"|(?<!\w)\*[^*\s](?:[^*]*?[^*\s])?\*(?!\w))"
)
_PROSE_MARKUP = re.compile(r"(?<!\\)[*|]|(?<=\w)_{1,2}(?!\w)")


def escape_inline_prose(app, what, name, obj, options, lines) -> None:
    """Escape unsafe inline markup after Napoleon formats the fields."""
    literal_indent = None
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        indent = _indent(line)
        if literal_indent is not None:
            if indent > literal_indent:
                continue
            literal_indent = None
        if line.rstrip().endswith("::") or line.lstrip().startswith(".. code-block::"):
            literal_indent = indent

        parts = _INLINE_MARKUP.split(line)
        for part_index in range(0, len(parts), 2):
            text = parts[part_index]
            bullet = _BULLET.match(text.lstrip()) if part_index == 0 else None
            start = _indent(text) + bullet.end() if bullet else 0
            parts[part_index] = text[:start] + _PROSE_MARKUP.sub(
                lambda match: "\\" + match.group(), text[start:]
            )
        lines[index] = "".join(parts)


def setup(app):
    app.connect("autodoc-process-docstring", process_docstring, priority=400)
    app.connect("autodoc-process-docstring", escape_inline_prose, priority=600)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
