"""Stage the repository's GitHub Markdown guides as Sphinx/MyST sources."""

from __future__ import annotations

from pathlib import Path
import re
from urllib.parse import quote, unquote, urlsplit

from markdown_it import MarkdownIt


# Keep the staged documents aligned with the toctrees in guides/index.rst.
GUIDES = (
    "README.md",
    "STANDALONE.md",
    "python/README.md",
    "python/examples/README.md",
    "python/cmake/README.md",
    "cosmolike/README.md",
    "cosmolike/nonlimber/README.md",
    "cosmolike/pk_1loop/README.md",
    "cosmolike/cluster_data_vector/README.md",
    "cosmolike/cmb_data_vector/README.md",
    "cosmolike/covariances/README.md",
    "cosmolike/3pcf/README.md",
    "cosmolike/3pcf/COVARIANCE.md",
    "cosmolike/3pcf/NUMERICS.md",
    "cosmolike/3pcf/RADIAL_REUSE.md",
    "cosmolike/3pcf/CREDITS.md",
    "theory/bihalofit/README.md",
    "theory/bacco_bispectrum/README.md",
    "cosmolike_notebook_utils/README.md",
    "cosmolike_notebook_utils/covariance/README.md",
    "cosmolike_notebook_utils/3pcf/README.md",
    "shared_test_units/README.md",
    "shared_test_units/MAINTAINERS.md",
)

FIGURES = (
    "cosmolike/figures/histogram_original_cubic_vs_three_five_seven_akima.png",
    "python/examples/figures/des_3pcf_aperture.png",
    "python/examples/figures/des_y3_4x2pt_n_counts.png",
    "python/examples/figures/des_y3_6x2pt_cmb_cmb_lensing.png",
    "python/examples/figures/des_y3_6x2pt_n_xi_minus.png",
    "python/examples/figures/lsst_y1_3x2pt_xi_plus.png",
    "python/examples/figures/roman_fourier_3x2pt_clustering.png",
    "python/examples/figures/roman_real_3x2pt_correlation.png",
    "python/examples/figures/des_y3_4x2pt_n_correlation.png",
    "python/examples/figures/des_y3_6x2pt_cmb_correlation.png",
    "python/examples/figures/des_y3_6x2pt_cmb_fisher.png",
    "python/examples/figures/des_y3_6x2pt_n_correlation.png",
    "python/examples/figures/des_y3_6x2pt_n_fisher.png",
    "python/examples/figures/lsst_y1_3x2pt_correlation.png",
    "python/examples/figures/lsst_y1_3x2pt_fisher.png",
    "python/examples/figures/roman_fourier_3x2pt_correlation.png",
    "python/examples/figures/roman_fourier_3x2pt_fisher.png",
    "python/examples/figures/roman_real_3x2pt_fisher.png",
    "python/examples/figures/short_C_ss.png",
    "python/examples/figures/short_xi.png",
)

# These guides start with a manual contents list instead of a page title.
PAGE_TITLES = {
    "README.md": "Core repository overview",
    "cosmolike/README.md": "Native theory and observables",
    "cosmolike/covariances/README.md": "Analytic covariance calculations",
    "cosmolike_notebook_utils/README.md": "Notebook utilities",
    "cosmolike_notebook_utils/covariance/README.md": "Notebook covariance tools",
    "shared_test_units/README.md": "Shared numerical and data-vector tests",
}

ANCHOR = re.compile(r'<a name="([^"\n]+)"></a>')
HEADING = re.compile(r"^(#{1,6})\s+(.+)$")
CONTENTS = re.compile(r"^#{1,6} (?:Table of contents|Contents)\s*$")
CONTENTS_ENTRY = re.compile(r"^\s*\d+\. \[.+\]\(#[^)]+\)\s*$")
EMOJI_NUMBERS = {
    name: str(number)
    for number, name in enumerate(
        ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine"),
        start=1,
    )
}

# Process inline constructs from left to right. An ordinary code span consumes
# its entire contents, including a newline or shorter runs of backticks. The
# GitHub math alternative must precede the code-span alternative.
INLINE = re.compile(
    r"(?P<escape>\\[^\w\s])"
    r"|\$`(?P<math>[^`\n]+)`\$"
    r"|(?P<code>(?<!`)(?P<ticks>`+)(?!`).*?(?<!`)(?P=ticks)(?!`))"
    r"|(?P<image>!)?\[(?P<label>(?:\[[^\[\]]*\]|[^\[\]])*)\]"
    r"\((?P<destination>[^\s()]+)\)"
    r"|:(?P<emoji>one|two|three|four|five|six|seven|eight|nine):",
    re.DOTALL,
)


def _strip_contents(lines: list[str]) -> list[str]:
    """Remove only the top, heading-led GitHub contents list."""
    for index, line in enumerate(lines[:5]):
        if not CONTENTS.fullmatch(line):
            continue
        end = index + 1
        while end < len(lines):
            entry = lines[end]
            if entry.strip() and not CONTENTS_ENTRY.fullmatch(entry):
                if entry != "### Common questions":
                    break
            end += 1
        return lines[:index] + lines[end:]
    return lines


def _scoped_label(guide: Path, anchor: str) -> str:
    docslug = guide.with_suffix("").as_posix().lower().replace("/", "--")
    return f"{docslug}--{anchor}"


def _prepare_guide(guide: Path, source: str) -> tuple[str, set[str]]:
    """Normalize headings and anchors while retaining Markdown source layout."""
    lines = _strip_contents(source.splitlines())
    supplied_title = PAGE_TITLES.get(guide.as_posix())
    if supplied_title:
        lines = [f"# {supplied_title}", ""] + lines

    # Markdown-it is already a MyST dependency. Its block maps distinguish
    # indented code from prose inside lists and detect actual Markdown headings.
    parser = MarkdownIt("commonmark").enable("table")
    tokens = parser.parse("\n".join(lines))
    protected = set()
    headings = set()
    for token in tokens:
        if token.type in ("fence", "code_block"):
            start, end = token.map
            protected.update(range(start, end))
            if token.type == "fence":
                language = token.info.strip()
                if language == "math":
                    lines[start] = re.sub(r"math\s*$", "{math}", lines[start])
                elif language in ("mermaid", "make"):
                    # Mermaid has no renderer in the approved dependencies.
                    # The make snippets are file lists rather than makefiles.
                    # Preserve their contents as plain-text literal blocks.
                    lines[start] = re.sub(rf"{language}\s*$", "text", lines[start])
        elif token.type == "heading_open":
            headings.add(token.map[0])

    result = []
    anchors = set()
    previous_level = 0
    body_shift = 0
    for index, line in enumerate(lines):
        if index in protected:
            result.append(line)
            continue
        heading = HEADING.fullmatch(line) if index in headings else None
        if heading:
            hashes, title = heading.groups()
            level = len(hashes)
            if previous_level:
                if level == 1:
                    body_shift = 1
                level = min(level + body_shift, previous_level + 1, 6)
            previous_level = level
            line = f"{'#' * level} {title}"

        # The source anchors are either attached to headings or alone on a
        # line preceding a paragraph. MyST targets need their own line.
        matches = ANCHOR.findall(line) if heading or ANCHOR.fullmatch(line) else []
        for anchor in matches:
            if anchor in anchors:
                raise ValueError(f"Duplicate anchor in {guide}: {anchor}")
            anchors.add(anchor)
            if result and result[-1].strip():
                result.append("")
            result.append(f"({_scoped_label(guide, anchor)})=")
        if matches:
            line = ANCHOR.sub("", line).rstrip()
            if not line:
                continue
        result.append(line)
    return "\n".join(result) + "\n", anchors


def _rewrite_inline(
    guide: Path,
    source: str,
    root: Path,
    guide_anchors: dict[Path, set[str]],
    figures: set[Path],
    repo_url: str,
    ref: str,
) -> str:
    """Translate GitHub inline syntax and links in a prose block."""

    def replace(match: re.Match[str]) -> str:
        if match["math"] is not None:
            return f"${match['math']}$"
        if match["emoji"] is not None:
            return f"**{EMOJI_NUMBERS[match['emoji']]}.**"
        if match["destination"] is None:
            return match[0]

        label = INLINE.sub(replace, match["label"])
        destination = match["destination"]
        image_prefix = match["image"] or ""
        url = urlsplit(destination)
        if not url.scheme and not url.netloc:
            target = guide
            if url.path:
                target = (root / guide.parent / unquote(url.path)).resolve()
                target = target.relative_to(root)

            if target in guide_anchors:
                if url.fragment in guide_anchors[target]:
                    destination = f"#{_scoped_label(target, url.fragment)}"
            elif target not in figures:
                # Source files, directories, and excluded internal guides live
                # in the repository rather than in the Sphinx source tree.
                if not repo_url or not ref:
                    return f"`{match['destination']}`"
                kind = "tree" if (root / target).is_dir() else "blob"
                destination = (
                    f"{repo_url.rstrip('/')}/{kind}/{quote(ref, safe='')}/"
                    f"{quote(target.as_posix())}"
                )
                if url.fragment:
                    destination += f"#{url.fragment}"
        return f"{image_prefix}[{label}]({destination})"

    return INLINE.sub(replace, source)


def _rewrite_prose(
    guide: Path,
    source: str,
    root: Path,
    guide_anchors: dict[Path, set[str]],
    figures: set[Path],
    repo_url: str,
    ref: str,
) -> str:
    """Rewrite prose without changing fenced or indented code blocks."""
    lines = source.splitlines(keepends=True)
    parser = MarkdownIt("commonmark").enable("table")
    protected = set()
    for token in parser.parse(source):
        if token.type in ("fence", "code_block"):
            protected.update(range(*token.map))

    result = []
    prose = []
    for index, line in enumerate(lines):
        if index not in protected and line.strip():
            prose.append(line)
            continue
        if prose:
            result.append(
                _rewrite_inline(
                    guide, "".join(prose), root, guide_anchors, figures, repo_url, ref
                )
            )
            prose.clear()
        result.append(line)
    if prose:
        result.append(
            _rewrite_inline(
                guide, "".join(prose), root, guide_anchors, figures, repo_url, ref
            )
        )
    return "".join(result)


def _write_if_changed(path: Path, content: bytes) -> None:
    if not path.exists() or path.read_bytes() != content:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


def stage_guides(root: Path, destination: Path, repo_url: str, ref: str) -> None:
    """Copy the selected guides and figures into the generated Sphinx tree."""
    root = root.resolve()
    prepared_guides = {}
    guide_anchors = {}
    figures = set(map(Path, FIGURES))
    for name in GUIDES:
        guide = Path(name)
        source = (root / guide).read_text(encoding="utf-8")
        prepared_guides[guide], guide_anchors[guide] = _prepare_guide(guide, source)

    # Every anchor must be known before resolving links between different guides.
    for guide, source in prepared_guides.items():
        rewritten = _rewrite_prose(
            guide, source, root, guide_anchors, figures, repo_url, ref
        )
        _write_if_changed(destination / guide, rewritten.encode("utf-8"))
    for figure in figures:
        _write_if_changed(destination / figure, (root / figure).read_bytes())
