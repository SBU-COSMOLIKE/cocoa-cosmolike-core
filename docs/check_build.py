"""Verify the generated API and links after the warning-free Sphinx build."""

from collections import Counter
from pathlib import Path
import re
import sys
from urllib.parse import unquote, urlsplit

from bs4 import BeautifulSoup

from _ext import c_doc_bridge, gh_markdown

DOCS = Path(__file__).resolve().parent


def _tokens(path):
    """Keep every token other than whitespace and comments, including macros."""
    for match in c_doc_bridge.TOKEN.finditer(path.read_text(encoding="utf-8")):
        if match.lastgroup not in {"comment", "block"}:
            yield match.group().strip()


def check_native_sources():
    """Each file has one home in the API, apart from registration-only bindings."""
    staged = DOCS / "_generated_src"
    expected = {
        path.relative_to(DOCS.parent)
        for group in c_doc_bridge.SOURCE_DIRS
        for path in (DOCS.parent / group).rglob("*")
        if path.is_file() and path.suffix in c_doc_bridge.SOURCE_SUFFIXES
    }
    for path in expected:
        if not (staged / path).is_file():
            raise ValueError(f"Missing staged source {path}")
        if list(_tokens(staged / path)) != list(_tokens(DOCS.parent / path)):
            raise ValueError(f"Staging changed code in {path}")
    documented = Counter()
    for page in DOCS.glob("api_c*/*.rst"):
        for name in re.findall(r"[\w./-]+\.(?:cpp|hpp|c|h)\b", page.read_text()):
            documented[Path(name)] += 1
    required = {p for p in expected if p.name not in c_doc_bridge.REGISTRATION_FILES}
    if documented != Counter(required):
        raise ValueError(
            f"Check native API coverage for {required ^ set(documented)} "
            f"and repeated files {documented - Counter(required)}"
        )
    print(f"Staged {len(expected)} native files, documented {len(required)}")


def check_html(output):
    """Read actual HTML, including targets beyond Sphinx's reference inventory."""
    targets = {}
    references = []
    modules = set()
    for page in output.rglob("*.html"):
        soup = BeautifulSoup(page.read_bytes(), "html.parser", from_encoding="utf-8")
        targets[page] = {node["id"] for node in soup.find_all(id=True)}
        if page == output / "_generated_guides/cosmolike/README.html":
            if not soup.select_one("span.math") or not soup.select_one("div.math"):
                raise ValueError(f"Missing inline or displayed equations in {page}")
        if page == output / "api_c/utilities.html":
            # Hawkmoth can move trailing comments to the next field. A lookup
            # of the name alone would pass even if it described the wrong density.
            for field, text in (("Omega_b", "baryon"), ("Omega_m", "matter")):
                term = soup.find("dt", id=f"c.cosmopara.{field}")
                description = term.find_next_sibling("dd") if term else None
                if not description or text not in description.get_text().lower():
                    raise ValueError(f"Check the description of {field}")
        if page.parent.name == "api_python":
            modules.update(t[7:] for t in targets[page] if t.startswith("module-"))
            if re.search(r"object at 0x|__sphinx_mock__", soup.get_text()):
                raise ValueError(f"Python implementation detail in {page}")
        for link in soup.find_all("a", href=True):
            url = urlsplit(link["href"])
            if not url.scheme and not url.netloc and not url.path.startswith("/"):
                dest = (page.parent / unquote(url.path)).resolve() if url.path else page
                references.append((page, dest, unquote(url.fragment)))

    for page, dest, fragment in references:
        if not dest.is_file() or (fragment and dest in targets and fragment not in targets[dest]):
            raise ValueError(f"Broken link from {page} to {dest}#{fragment}")

    expected = {name for rst in DOCS.glob("api_python/*.rst")
                for name in re.findall(r"^\.\. automodule:: (\S+)", rst.read_text(), re.M)}
    if not expected or modules != expected:
        raise ValueError(f"Check module anchors for {expected ^ modules}")

    for guide in gh_markdown.GUIDES:
        html = output / "_generated_guides" / Path(guide).with_suffix(".html")
        if html not in targets:
            raise ValueError(f"Missing guide {guide}")
    for image in gh_markdown.FIGURES:
        if not (output / "_images" / Path(image).name).is_file():
            raise ValueError(f"Missing figure {image}")

    # A successful import alone does not ensure the text was attached to
    # the right field, or that the two Cobaya theory classes were indexed.
    checks = {
        "api_c/cosmology": ("c.chi", "c.chi_all"),
        "api_c/threepcf": ("c.physics_create_3pcf", "c.physics_input_3pcf"),
        "api_c/utilities": ("c.cosmopara.Omega_b", "c.cosmopara.Omega_m"),
        "api_cpp/optical": ("initial_setup",),
        "api_cpp/threepcf": ("bind_threepcf_notebook", "physics_grid_owner_3pcf"),
        "api_python/theory_and_sampling": (
            "bihalofit.bihalofit.bihalofit",
            "bacco_bispectrum.bacco_bispectrum.bacco_bispectrum",
        ),
    }
    for document, names in checks.items():
        anchors = targets[output / (document + ".html")]
        for name in names:
            if not any(name in anchor for anchor in anchors):
                raise ValueError(f"Missing {name} in {document}")
    print(f"Checked {len(targets)} HTML pages, {len(modules)} modules "
          f"and {len(references)} local links")


if __name__ == "__main__":
    check_native_sources()
    check_html(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else DOCS / "_build/html")
