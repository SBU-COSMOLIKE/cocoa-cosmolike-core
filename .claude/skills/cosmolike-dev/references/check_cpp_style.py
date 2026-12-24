"""This report helps review C++ bindings and their calls to CosmoLike.

Run python check_cpp_style.py in a core checkout or supply paths to C++
sources. Every column counts places to inspect. A finding has no effect on
the exit status. The report is a source scan, with no macro expansion or
type resolution. It recognizes ordinary function headers at the start of
a line, including indented definitions. Complex declarators, conditional
compilation and operators can require a manual check.

ptr and char* count raw pointer declarations in signatures, including opaque
handles. malloc counts explicit C allocations. last and text count equality
comparisons with a literal on the right. last covers numbers, booleans and
nulls. It avoids guessing whether an uppercase name denotes a constant.
args and nohdr flag missing argument layout or function headers. nofn counts
diagnostics without an explicit function name or a context argument. auto,
map, tmpl and sstr count inferred types, maps, templates and string streams.
one-l and >80 flag multiple statements and long lines.
"""

from collections import Counter
from pathlib import Path
import re
import sys


# Keep character offsets and line breaks while hiding comments and literals.
# Between digits an apostrophe can separate groups of digits in a C++ number.
NON_NEWLINE = re.compile(pattern=r'[^\n]')
TOKENS = re.compile(
    pattern=r'//[^\n]*|/\*.*?\*/|'
    r'(?P<string>(?:u8|[uUL])?(?:R"(?P<tag>[^\s()\\]{0,16})\(.*?\)(?P=tag)"'
    r'|"(?:\\.|[^"\\])*"))|'
    r"(?<![\w])(?:u8|[uUL])?'(?:\\.|[^'\\])*'",
    flags=re.DOTALL,
)
# The type and function name must be separate. PYBIND11_MODULE has no
# return type, even though its expansion opens a block like a function.
SIGNATURE = re.compile(
    pattern=r'^[ \t]*(?:template\s*<[^;{}]+>\s*)?(?:\[\[.*?\]\]\s*)*'
    r'(?P<type>(?:(?:static|inline|constexpr|const|unsigned|long)\s+)*'
    r'[\w:]+(?:\s*<[^;{}()]+>)?[\s*&]+)'
    r'(?P<name>[a-zA-Z_]\w*(?:::\w+)*)\s*\(',
    flags=re.MULTILINE,
)
BODY = re.compile(pattern=r'\s*(?:const\s*)?(?:noexcept\s*)?([;{])')
# A run of stars and qualifiers describes one pointer, even for double**.
# The closing angle bracket also covers pointers to templated types.
POINTER = re.compile(
    pattern=r'(?:\b[A-Za-z_][\w:]*|>)(?:\s+const)?\s*\*'
            r'(?:\s*(?:(?:const|volatile)\b|\*))*'
)
CHAR_POINTER = re.compile(pattern=r'\b(?:const\s+char|char\s+const)\s*\*')
TEXT_COMPARE = re.compile(pattern=r'[\w)\]]\s*(?:==|!=)\s*@')
NUMBER = r"-?\d[\d']*(?:\.[\d']*)?(?:[eE][+-]?\d+)?[uUlLfF]*"
LITERAL = re.compile(pattern=rf'(?:{NUMBER}|nullptr|NULL|true|false)')
# Compare each operand with LITERAL after finding an equality operator.
# Capitalization alone cannot distinguish mass-grid constants from parameters.
RIGHT = re.compile(
    pattern=r"(?P<left>[\w.]+|[)\]])\s*(?:==|!=)\s*(?P<right>[\w.'+-]+)"
)
DIAGNOSTIC = re.compile(pattern=r'\b(?:critical|fail_interactive|log_fatal)\s*\(')
CONTEXT = re.compile(pattern=r'\b(?:fname|__func__|caller|context|where)\b')
LOOP = re.compile(pattern=r'\bfor\s*\([^;]*;[^;]*;[^)]*\)')
# A one-statement lambda inside a binding contributes a second semicolon.
# Suppress only the lambda body, keeping ordinary control blocks visible.
LAMBDA = re.compile(
    pattern=r'\[[^\[\]]*\]\s*(?:\([^;{}]*\))?\s*(?:mutable\s*)?'
            r'(?:noexcept\s*)?(?:->\s*[^;{}]+)?\{[^{};]*;\s*\}'
)
PATTERNS = {
    'malloc': r'\b[mc]alloc(?:[1-5]d(?:_int)?)?\s*\(',
    'auto': r'\bauto\b(?!\s*&?\s*\[)',
    'map': r'\bstd::(?:unordered_)?map\s*<',
    'tmpl': r'\btemplate\s*<|\bif\s+constexpr\b',
    'sstr': r'\b(?:std::)?[oi]?stringstream\b',
}
COLUMNS = (
    'ptr',
    'malloc',
    'char*',
    'last',
    'text',
    'args',
    'nohdr',
    'nofn',
    'auto',
    'map',
    'tmpl',
    'sstr',
    'one-l',
    '>80',
)


def mask_literal(match):
    """This substitution keeps line numbers and marks string starts.

    Arguments:
      match = a comment or literal matched by TOKENS.

    Returns:
      A string of the same length, with @ at the start of a string literal.
    """
    masked = NON_NEWLINE.sub(repl=' ', string=match[0])
    if match['string']:
        return '@' + masked[1:]
    return masked


def closing(
    code,  # source with comments and literals masked
    start,  # position of the opening parenthesis or brace
):
    """This search skips nested pairs of the same kind.

    Each opener raises the depth. Only the closer that brings it back to
    zero ends the outer pair, so nested expressions remain inside the call.

    Arguments:
      code  = masked C++ source.
      start = zero-based offset of the opening delimiter.

    Returns:
      The closing offset, or the source length for an unbalanced pair.
    """
    left = code[start]
    right = ')' if '(' == left else '}'
    depth = 1
    for index in range(start + 1, len(code)):
        if left == code[index]:
            depth += 1
        elif right == code[index]:
            depth -= 1
            if 0 == depth:
                return index
    return len(code)


def functions(code):
    """This iterator skips local variable constructions inside function bodies.

    After finding the closing brace, resume at the next declaration.
    A local construction such as vector x(n) can resemble a prototype.

    Arguments:
      code = masked C++ source.

    Yields:
      A signature match, the end of its parameters and the end of its body.
      For a prototype, the last two offsets are equal.
    """
    skip_until = 0
    for match in SIGNATURE.finditer(string=code):
        if match.start() < skip_until:
            continue
        if match['type'].strip() in ('return', 'throw') or 'if' == match['name']:
            continue
        end = closing(code=code, start=match.end() - 1)
        suffix = BODY.match(string=code, pos=end + 1)
        if suffix is None:
            continue
        stop = end
        if '{' == suffix[1]:
            stop = closing(code=code, start=suffix.start(1))
        skip_until = stop
        yield match, end, stop


def missing_name(
    name,  # unqualified function name
    source,  # original arguments of a diagnostic call
    masked,  # arguments with comments and literals removed
):
    """This check accepts a context argument or an explicit name in a message.

    Arguments:
      name   = enclosing C++ function.
      source = unmodified text inside the diagnostic call.
      masked = the same range of the masked source.

    Returns:
      True if the message lacks a recognizable function label.
    """
    if CONTEXT.search(string=masked):
        return False
    escaped = re.escape(pattern=name)
    label = re.compile(pattern=rf'(?<!\w){escaped}(?!\w)')
    for token in TOKENS.finditer(string=source):
        if token['string'] and label.search(string=token['string']):
            return False
    return True


def declarations(parameters):
    """This iterator yields arguments without their default expressions.

    Arguments:
      parameters = text inside the parameter list, with literals masked.

    Yields:
      Declarations separated by top-level commas, so a product in a default
      value cannot be mistaken for a pointer.
    """
    depth = 0
    start = 0
    default = None
    for index, char in enumerate(iterable=parameters):
        if 0 == depth and ',' == char:
            end = index if default is None else default
            yield parameters[start:end]
            start = index + 1
            default = None
        elif 0 == depth and '=' == char and default is None:
            default = index
        elif char in '(<[{':
            depth += 1
        elif char in ')>]}' and 0 < depth:
            depth -= 1
    if parameters.strip():
        yield parameters[start:default]


def scan(source):
    """This function counts review items in one translation unit or header.

    The masked copy keeps text in comments and strings out of token counts.
    The original supplies physical line lengths, comments and diagnostic text.

    Arguments:
      source = complete C++ file as text.

    Returns:
      A Counter keyed by the columns described above.
    """
    counts = Counter()
    code = TOKENS.sub(repl=mask_literal, string=source)
    for name, pattern in PATTERNS.items():
        counts[name] = len(re.findall(pattern=pattern, string=code))
    counts['text'] = len(TEXT_COMPARE.findall(string=code))
    for comparison in RIGHT.finditer(string=code):
        if LITERAL.fullmatch(string=comparison['left']):
            continue
        if LITERAL.fullmatch(string=comparison['right']):
            counts['last'] += 1

    for line in source.splitlines():
        if 80 < len(line):
            counts['>80'] += 1
    for line in code.splitlines():
        statements = LOOP.sub(repl='', string=line)
        statements = LAMBDA.sub(repl='{}', string=statements)
        if 1 < statements.count(';'):
            counts['one-l'] += 1

    for signature in functions(code=code):
        (
            match,
            end,
            stop,
        ) = signature
        parameters = code[match.end():end]
        arguments = list(declarations(parameters=parameters))
        header = match['type'] + ', ' + ', '.join(arguments)
        counts['ptr'] += len(POINTER.findall(string=header))
        counts['char*'] += len(CHAR_POINTER.findall(string=header))
        if stop == end:
            continue
        preceding = source[:match.start()].rstrip()
        prefix_lines = preceding.rsplit(sep='\n', maxsplit=1)
        previous_line = prefix_lines[-1].strip()
        if not previous_line.startswith('//') and not previous_line.endswith('*/'):
            counts['nohdr'] += 1

        count = len(arguments)
        if 1 < count:
            documented = source[match.end():end].count('//')
            if len(parameters.splitlines()) < count or documented < count:
                counts['args'] += 1

        name = match['name'].split(sep='::')[-1]
        if 'fail_interactive' == name:
            continue
        calls = DIAGNOSTIC.finditer(
            string=code,
            pos=end,
            endpos=stop,
        )
        for call in calls:
            first = call.end()
            last = closing(code=code, start=first - 1)
            if missing_name(
                name=name,
                source=source[first:last],
                masked=code[first:last],
            ):
                counts['nofn'] += 1
    return counts


def default_paths():
    """This search locates the core checkout from the script or working directory.

    Returns:
      Core source folders and any sibling Cocoa project interfaces.
      A missing checkout gives an empty list.
    """
    folder = Path.cwd()
    script = Path(__file__).resolve()
    roots = list(script.parents)
    roots.append(folder)
    roots.extend(folder.parents)
    for root in roots:
        if (root / 'cosmolike').is_dir() and (root / 'CMakeLists.txt').is_file():
            paths = [root / 'cosmolike', root / 'theory']
            projects = root.parent.parent.parent / 'projects'
            paths.extend(projects.glob(pattern='*/interface/interface.cpp'))
            return paths
    return []


def files(paths):
    """This iterator lists C++ files and reports missing inputs on stderr.

    Arguments:
      paths = files or directories selected for inspection.

    Yields:
      Regular .cpp and .hpp files under the selected paths.
    """
    for path in paths:
        if path.is_symlink() or not path.exists():
            message = f'Cannot scan {path}. Supply a regular file or directory.'
            print(message, file=sys.stderr)
            continue
        entries = path.rglob(pattern='*') if path.is_dir() else [path]
        for file in entries:
            if file.suffix not in ('.cpp', '.hpp'):
                continue
            if not file.is_symlink() and file.is_file():
                yield file


def main():
    """This command prints the review counts for the selected C++ files.

    Arguments on the command line select files or directories. With no arguments,
    the script looks for a core checkout and its sibling project interfaces.

    Returns:
      None.

    Side effects:
      Writes the table to stdout. Reports missing or unreadable paths on stderr
      and continues with the other files. Findings leave the exit status at zero.
    """
    paths = [Path(arg) for arg in sys.argv[1:]]
    if not paths:
        paths = default_paths()
    unique_paths = set(files(paths=paths))
    selected = sorted(unique_paths)
    if not selected:
        print('No C++ files scanned. Pass a core checkout or C++ paths.', file=sys.stderr)
        return
    totals = Counter()
    print(' '.join(COLUMNS), ' file')
    for path in selected:
        try:
            source = path.read_text(encoding='utf-8')
        except (OSError, UnicodeError) as error:
            print(error, file=sys.stderr)
            continue
        counts = scan(source=source)
        totals.update(counts)
        row = [counts[column] for column in COLUMNS]
        print(*row, path)
    total = [totals[column] for column in COLUMNS]
    print(*total, 'total')


if __name__ == '__main__':
    main()
