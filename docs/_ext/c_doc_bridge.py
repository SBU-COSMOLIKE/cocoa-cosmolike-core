"""Stage documentation-only copies of the native sources for Hawkmoth."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
import re
import textwrap


SOURCE_DIRS = ("cosmolike", "cfastpt", "theory/bihalofit", "log.c")
SOURCE_SUFFIXES = {".h", ".hpp", ".c", ".cpp"}
HEADER_SUFFIXES = {".h", ".hpp"}
REGISTRATION_FILES = {
    "standalone_optical_bindings.cpp",
    "standalone_survey_bindings.cpp",
    "standalone_physics_bindings.cpp",
    "cosmolike_general_purpose_wrapper.cpp",
    "standalone_samples.cpp",
    "interface.cpp",  # theory/bihalofit/interface.cpp
}
IDENTIFIER = re.compile(r"[A-Za-z_]\w*")

# The source scanner does not expand macros or require a working C compiler.
# Treat a directive, quoted literal, or block comment as one token so braces
# and // inside them cannot change the surrounding declaration scope.
TOKEN = re.compile(
    r"(?P<directive>^[ \t]*\#(?:\\\n|[^\n])*)"
    r'|(?P<raw>(?:u8|u|U|L)?R"(?P<delimiter>[^()\\\s]{0,16})\(.*?\)(?P=delimiter)")'
    r'|(?P<string>"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\')'
    r"|(?P<block>/\*.*?\*/)"
    r"|(?P<comment>//[^\n]*)"
    r"|(?P<code>[A-Za-z_]\w*|::|[^\s])",
    re.MULTILINE | re.DOTALL,
)


@dataclass
class Comment:
    start: int
    end: int
    column: int
    trailing: bool
    lines: list[str]


@dataclass
class Declaration:
    start: int
    end: int
    kind: str
    name: str = ""
    arity: int = 0
    definition: bool = False
    internal: bool = False
    extern: bool = False
    leading: Comment | None = None
    trailing: Comment | None = None

    @property
    def key(self):
        return self.kind, self.name, self.arity


@dataclass
class Scope:
    kind: str
    name: str = ""
    tokens: list[tuple[str, int]] = field(default_factory=list)
    parens: int = 0
    brackets: int = 0
    argument_braces: int = 0


def _function(tokens):
    """Read the function name and argument count from a declaration."""
    if not tokens or tokens[0] in {"typedef", "using", "namespace"}:
        return None
    nesting = 0
    for opening, token in enumerate(tokens):
        if nesting:
            if token == "(":
                nesting += 1
            elif token == ")":
                nesting -= 1
            continue
        if token == "=" and "operator" not in tokens[:opening]:
            return None
        if token != "(" or opening == 0:
            continue
        prefix = tokens[:opening]
        if "operator" in prefix:
            name_start = prefix.index("operator")
        elif IDENTIFIER.fullmatch(prefix[-1]):
            name_start = len(prefix) - 1
            if prefix[-1] in {"decltype", "sizeof", "alignas", "__attribute__", "__declspec"}:
                nesting += 1
                continue
            if name_start and prefix[name_start - 1] == "~":
                name_start -= 1
        else:
            nesting = 1
            continue
        while name_start >= 2 and prefix[name_start - 1] == "::":
            name_start -= 2
        name = "".join(prefix[name_start:])
        # Commas in templates, default values and function-pointer arguments
        # are not argument separators.
        depth = angle = square = braces = commas = 0
        arguments = []
        for argument in tokens[opening + 1:]:
            if argument == ")" and depth == 0:
                arity = 0 if arguments in ([], ["void"]) else commas + 1
                return name, arity
            if argument == "," and not (depth or angle or square or braces):
                commas += 1
            if argument == "(":
                depth += 1
            elif argument == ")":
                depth -= 1
            elif argument == "<":
                angle += 1
            elif argument == ">":
                angle = max(0, angle - 1)
            elif argument == "[":
                square += 1
            elif argument == "]":
                square -= 1
            elif argument == "{":
                braces += 1
            elif argument == "}":
                braces -= 1
            arguments.append(argument)
    return None


def _variable_name(tokens):
    """Names of fields/globals, including arrays and initialized globals."""
    if not tokens or tokens[0] in {"typedef", "using", "namespace"}:
        return ""
    for index, token in enumerate(tokens):
        if token in {"=", "[", "{"}:
            tokens = tokens[:index]
            break
    return next((token for token in reversed(tokens)
                 if IDENTIFIER.fullmatch(token)), "")


def _scope_name(scopes, name):
    prefix = "::".join(scope.name for scope in scopes if scope.name)
    if not prefix or name.startswith(prefix + "::"):
        return name
    return prefix + "::" + name


def _scan(source):
    """Find declaration-scope line comments and their neighboring symbols."""
    scopes = [Scope("file")]
    declarations = []
    comments = []
    blocked = 0
    conditionals = []

    def declare(scope, end, definition=False, kind=None, name=""):
        if not scope.tokens:
            return
        words = [token for token, _ in scope.tokens]
        function = _function(words) if kind is None else None
        if function:
            kind = "function"
            name, arity = function
        else:
            kind = kind or "data"
            if kind == "data":
                if words[0] == "typedef":
                    kind = "type"
                elif len(words) == 2 and words[0] in {"struct", "class", "union", "enum"}:
                    kind = "type"
                elif words[0] == "using" and "=" not in words:
                    kind = "namespace"
            name = name or _variable_name(words)
            if not name and kind == "type":
                # A function-pointer typedef declares its name between
                # (* and ), rather than as the final token.
                for index, word in enumerate(words[:-2]):
                    if word == "(" and words[index + 1] == "*":
                        candidate = words[index + 2]
                        if IDENTIFIER.fullmatch(candidate):
                            name = candidate
                            break
                else:
                    name = words[-1]
            arity = 0
        internal = ("static" in words and scope.kind not in {"class", "struct"}
                    or any(entry.kind == "anonymous" for entry in scopes))
        declarations.append(Declaration(
            scope.tokens[0][1], end, kind, _scope_name(scopes, name),
            arity, definition, internal, "extern" in words,
        ))

    for match in TOKEN.finditer(source):
        token = match.group()
        start, end = match.span()
        category = match.lastgroup
        scope = scopes[-1]
        if category == "directive":
            directive = re.match(r"\s*#\s*(\w+)", token)
            keyword = directive[1] if directive else ""
            if keyword in {"if", "ifdef", "ifndef"}:
                conditionals.append((deepcopy(scopes), blocked, None))
            elif keyword in {"else", "elif"} and conditionals:
                beginning, depth, chosen = conditionals[-1]
                if chosen is None:
                    conditionals[-1] = beginning, depth, (scopes, blocked)
                scopes, blocked = deepcopy(beginning), depth
            elif keyword == "endif" and conditionals:
                _, _, chosen = conditionals.pop()
                if chosen is not None:
                    scopes, blocked = chosen
            if not blocked and not scope.parens and not scope.argument_braces:
                macro = re.match(r"\s*#\s*define\s+(\w+)", token)
                if macro:
                    declarations.append(Declaration(
                        start, end, "macro", macro[1],
                    ))
            continue
        if category == "block":
            continue
        if category == "comment":
            if (blocked or scope.parens or scope.brackets or scope.argument_braces
                    or any(entry.kind == "anonymous" for entry in scopes)):
                continue
            line_start = source.rfind("\n", 0, start) + 1
            trailing = bool(source[line_start:start].strip())
            column = start - line_start
            content = token[2:].removeprefix(" ")
            if comments:
                previous = comments[-1]
                gap = source[previous.end:start]
                if (not trailing and gap.count("\n") == 1 and not gap.strip()
                        and (not previous.trailing or previous.column == column)):
                    previous.end = end
                    previous.lines.append(content)
                    continue
            comments.append(Comment(start, end, column, trailing, [content]))
            continue
        # Skip every statement inside a function, initializer or lambda body.
        if blocked:
            if token == "{":
                blocked += 1
            elif token == "}":
                blocked -= 1
            continue
        if token == "(":
            scope.parens += 1
        elif token == ")":
            scope.parens -= 1
        elif token == "[":
            scope.brackets += 1
        elif token == "]":
            scope.brackets -= 1
        elif token == "{" and (scope.parens or scope.argument_braces):
            scope.argument_braces += 1
        elif token == "}" and scope.argument_braces:
            scope.argument_braces -= 1
        if scope.parens or scope.brackets or scope.argument_braces or token in {")", "]"}:
            scope.tokens.append((token, start))
            continue
        if token == "{":
            words = [word for word, _ in scope.tokens]
            if words[:1] == ["namespace"] or words[:2] == ["inline", "namespace"]:
                name = "".join(words[words.index("namespace") + 1:])
                declare(scope, start, kind="namespace", name=name)
                scope.tokens.clear()
                scopes.append(Scope("namespace" if name else "anonymous", name))
            elif words in (["extern", '"C"'], ["extern", '"C++"']):
                scope.tokens.clear()
                scopes.append(Scope("extern"))
            elif _function(words):
                declare(scope, start, definition=True)
                scope.tokens.clear()
                blocked = 1
            else:
                record = next(
                    (index for index, word in enumerate(words)
                     if word in {"class", "struct", "union", "enum"}
                     and all(item in {"typedef"} for item in words[:index])),
                    None,
                )
                if record is not None and "=" not in words:
                    kind = words[record]
                    names = words[record + 1:]
                    if names[:1] in (["class"], ["struct"]):
                        names = names[1:]
                    name = names[0] if names else f"anonymous@{start}"
                    declare(scope, start, kind="type", name=name)
                    scope.tokens.clear()
                    scopes.append(Scope(kind, name))
                else:
                    # Brace initialization of a global or data member.
                    scope.tokens.append((token, start))
                    blocked = 1
        elif token == "}":
            if len(scopes) > 1:
                scopes.pop()
        elif token == ";" or (token == "," and scope.kind == "enum"):
            declare(scope, end)
            scope.tokens.clear()
        elif token == ":" and len(scope.tokens) == 1 and scope.tokens[0][0] in {
            "public", "private", "protected",
        }:
            scope.tokens.clear()
        else:
            scope.tokens.append((token, start))
    return declarations, comments


def _associate(source, declarations, comments):
    """Match leading blocks and finished declarations with trailing comments."""
    declarations.sort(key=lambda declaration: declaration.start)
    starts = [declaration.start for declaration in declarations]
    endings = sorted(declarations, key=lambda declaration: declaration.end)
    ends = [declaration.end for declaration in endings]
    for comment in comments:
        if comment.trailing:
            index = bisect_right(ends, comment.start) - 1
            if index >= 0:
                declaration = endings[index]
                gap = source[declaration.end:comment.start]
                if "\n" not in gap and not gap.strip():
                    declaration.trailing = comment
        else:
            index = bisect_left(starts, comment.end)
            if index < len(starts):
                declaration = declarations[index]
                gap = source[comment.end:declaration.start]
                # A condition or compiler pragma may guard a declaration's
                # attribute or its complete signature.
                gap = re.sub(r"^[ \t]*#\s*(?:if\w*|elif|else|endif|pragma)\b[^\n]*",
                             "", gap, flags=re.MULTILINE)
                if not gap.strip():
                    declaration.leading = comment


def _inline(text):
    """Escape ordinary scientific prose while preserving inline literals."""
    text = re.sub(r"(?<!`)\`([^\`\n]+)\`(?!`)", r"``\1``", text)
    pieces = re.split(r"(``[^`]*``)", text)
    for index in range(0, len(pieces), 2):
        piece = pieces[index]
        piece = piece.replace("\\", "\\\\")
        piece = re.sub(r"([*|])", r"\\\1", piece)
        piece = re.sub(r"(?<=\w)(_+)(?=\W|$)",
                       lambda match: r"\_" * len(match[0]), piece)
        # Protect unpaired backticks and literal reST directive/role syntax.
        piece = piece.replace("`", r"\`")
        if piece.startswith(".. "):
            piece = r"\." + piece[1:]
        pieces[index] = piece
    return "".join(pieces)


SECTION = re.compile(
    r"^(Parameters|Returns|Cache invalidation|Validation|Thread safety|"
    r"Side effects|Units|Refuses|Ownership):\s*(.*)$", re.IGNORECASE,
)
PARAMETER_NAME = r"[A-Za-z_]\w*(?:\[[^\]]*\])*"
PARAMETER = re.compile(
    rf"^({PARAMETER_NAME}(?:\s*,\s*{PARAMETER_NAME})*)"
    r"\s*(?:\s+[-=]\s+|:\s+)(.*)$"
)
BULLET = re.compile(r"^([-+] |\d+[.)] )(.*)$")


def _paragraphs(lines):
    """Normalize prose, lists and indented formula/code examples."""
    result = []
    index = 0
    while index < len(lines):
        line = lines[index]
        index += 1
        if not line.strip():
            if result and result[-1]:
                result.append("")
            continue
        bullet = BULLET.match(line.lstrip())
        if bullet:
            if result and result[-1]:
                result.append("")
            marker, body = bullet.groups()
            result.append(marker + _inline(body))
            while index < len(lines) and lines[index].startswith(" ") and not BULLET.match(lines[index].lstrip()):
                result.append(" " * len(marker) + _inline(lines[index].strip()))
                index += 1
            result.append("")
        elif line.startswith(" "):
            literal = [line]
            while index < len(lines) and lines[index].startswith(" "):
                literal.append(lines[index])
                index += 1
            if result and result[-1]:
                result.append("")
            result.extend(["::", ""])
            result.extend("    " + item for item in textwrap.dedent("\n".join(literal)).splitlines())
            result.append("")
        else:
            line = _inline(line)
            if line.startswith(":") or re.fullmatch(r"[-=~^_+.#`:*|]{2,}", line):
                line = "\\" + line
            # A literal block is explicitly introduced above. A terminal ::
            # in ordinary prose would otherwise require a following indent.
            if line.endswith("::"):
                line = line[:-1] + r"\:"
            result.append(line)
    return result


def _fields(heading, content):
    """Convert conventional Parameters and Returns sections to reST fields."""
    name = heading.lower()
    if name == "parameters":
        indentation = min((len(line) - len(line.lstrip())
                           for line in content if line.strip()), default=0)
        result = []
        entries = []
        preamble = []
        for line in content:
            if not line.strip():
                continue
            match = PARAMETER.match(line[indentation:])
            if match:
                names, description = match.groups()
                entries.append((re.findall(PARAMETER_NAME, names), [description]))
            elif entries:
                entries[-1][1].append(line.strip())
            else:
                preamble.append(line.strip())
        if preamble:
            result.extend(["**Parameters:**", "", *_paragraphs(preamble)])
            if entries:
                result.append("")
        for names, description in entries:
            for spelling in names:
                parameter = spelling.split("[", 1)[0]
                shape = spelling[len(parameter):]
                first = (shape + " " if shape else "") + description[0]
                result.append(f":param {parameter}: {_inline(first)}")
                result.extend("    " + _inline(line) for line in description[1:])
        return result
    if name == "returns":
        body = [_inline(line.strip()) for line in content if line.strip()]
        if body:
            return [":returns: " + body[0], *("    " + line for line in body[1:])]
        return []
    return [f"**{heading}:**", "", *_paragraphs(textwrap.dedent("\n".join(content)).splitlines())]


def _sanitize(lines):
    """Prepare a comment body for the reST parser used by Hawkmoth."""
    lines = textwrap.dedent("\n".join(lines)).splitlines()
    lines = [
        "" if re.fullmatch(r"[-=]{3,}", line.strip())
        else line.replace("/*", "/ *").replace("*/", "* /").rstrip()
        for line in lines
    ]
    result = []
    section = None
    buffer = []
    for line in lines:
        heading = SECTION.match(line.strip())
        if heading:
            result.extend(_fields(section, buffer) if section else _paragraphs(buffer))
            if result and result[-1]:
                result.append("")
            section, first = heading.groups()
            buffer = [first] if first else []
        else:
            buffer.append(line)
    result.extend(_fields(section, buffer) if section else _paragraphs(buffer))
    return "\n".join(result).strip()


def _doc_comment(lines, column, trailing=False):
    body = _sanitize(lines)
    if not body:
        return ""
    indent = " " * column
    opening = "/**<" if trailing else "/**"
    return (opening + "\n" + "\n".join(
        indent + " *" + (" " + line if line else "")
        for line in body.splitlines()
    ) + "\n" + indent + " */")


def stage_sources(root: Path, destination: Path, *, hawkmoth=False):
    """Copy native sources, promoting comments only in the staged copies."""
    files = {}
    symbols = defaultdict(list)
    for directory in SOURCE_DIRS:
        for path in sorted((root / directory).rglob("*")):
            if not path.is_file() or path.suffix not in SOURCE_SUFFIXES:
                continue
            relative = path.relative_to(root)
            source = path.read_text(encoding="utf-8")
            declarations, comments = _scan(source)
            _associate(source, declarations, comments)
            files[relative] = source, declarations, comments
            if relative.name not in REGISTRATION_FILES:
                for declaration in declarations:
                    if "anonymous@" not in declaration.name:
                        symbols[declaration.key].append((relative, declaration))

    suppressed = set()
    inherited = {}
    private_types = defaultdict(set)
    for (kind, name, _), entries in symbols.items():
        headers = [(path, item) for path, item in entries if path.suffix in HEADER_SUFFIXES]
        definitions = [(path, item) for path, item in entries
                       if path.suffix not in HEADER_SUFFIXES and item.definition and not item.internal]
        if kind == "function" and definitions:
            for path, prototype in headers:
                if prototype.definition:
                    continue
                suppressed.add((path, prototype.start))
                fallback = prototype.leading or prototype.trailing
                for def_path, definition in definitions:
                    if fallback and not definition.leading:
                        inherited.setdefault((def_path, definition.start), fallback.lines)
        if kind == "data" and any(item.extern for _, item in headers):
            for path, item in entries:
                if path.suffix not in HEADER_SUFFIXES:
                    suppressed.add((path, item.start))
        if kind == "type" and headers:
            for path, item in entries:
                if path.suffix not in HEADER_SUFFIXES:
                    suppressed.add((path, item.start))
                    private_types[path].add(name + "::")
        if kind == "function" and name == "reset_variance_tables":
            for path, item in headers:
                if path.name == "structs.h":
                    suppressed.add((path, item.start))
        for path, item in entries:
            if item.internal and (path.suffix not in HEADER_SUFFIXES or len(entries) > 1):
                suppressed.add((path, item.start))

    for relative, (source, declarations, comments) in files.items():
        edits = []
        handled = set()
        for declaration in declarations:
            key = relative, declaration.start
            leading = declaration.leading
            trailing = declaration.trailing
            for comment in (leading, trailing):
                if comment:
                    handled.add(comment.start)
            if key in suppressed or any(declaration.name.startswith(prefix)
                                        for prefix in private_types[relative]):
                continue
            if trailing and declaration.kind == "data":
                lines = [*leading.lines, "", *trailing.lines] if leading else trailing.lines
                if hawkmoth:
                    # Hawkmoth 0.22 attaches comments to the next token's
                    # cursor, even for /**<. Put the same prose before the
                    # field in its input so it documents the intended field.
                    start = leading.start if leading else declaration.start
                    column = start - source.rfind("\n", 0, start) - 1
                    value = _doc_comment(lines, column)
                    if value:
                        suffix = "" if leading else "\n" + " " * column
                        edits.append((start, leading.end if leading else start,
                                      value + suffix))
                        edits.append((trailing.start, trailing.end, ""))
                else:
                    value = _doc_comment(lines, trailing.column, trailing=True)
                    if value:
                        if leading:
                            edits.append((leading.start, leading.end, ""))
                        edits.append((trailing.start, trailing.end, value))
            elif leading:
                value = _doc_comment(leading.lines, leading.column)
                if value:
                    # Clang associates the opening bracket of [[noreturn]]
                    # with the namespace. Place the prose after that attribute
                    # so Hawkmoth sees the function as the next declaration.
                    attribute = "[[noreturn]]"
                    if hawkmoth and source.startswith(attribute, declaration.start):
                        offset = declaration.start + len(attribute)
                        edits.append((leading.start, leading.end, ""))
                        edits.append((offset, offset, "\n" + value + "\n"))
                        continue
                    if hawkmoth and declaration.kind == "namespace":
                        value += "\n" + " " * leading.column + "/**/"
                    edits.append((leading.start, leading.end, value))
            elif key in inherited:
                start = declaration.start
                column = start - source.rfind("\n", 0, start) - 1
                value = _doc_comment(inherited[key], column)
                if value:
                    edits.append((start, start, value + "\n" + " " * column))
        for comment in comments:
            if comment.start in handled or comment.trailing:
                continue
            value = _doc_comment(comment.lines, comment.column)
            if value:
                if hawkmoth:
                    # Hawkmoth recognizes a following empty comment as the
                    # boundary of free-standing prose instead of attaching
                    # the prose to the next #include or declaration.
                    value += "\n" + " " * comment.column + "/**/"
                edits.append((comment.start, comment.end, value))
        for start, end, value in sorted(edits, reverse=True):
            source = source[:start] + value + source[end:]
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists() or target.read_text(encoding="utf-8") != source:
            target.write_text(source, encoding="utf-8")
