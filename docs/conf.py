"""Build the reference from a checkout, without importing a compiled survey."""

import os
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import urlsplit

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent
sys.path.insert(0, str(DOCS / "_ext"))

import c_doc_bridge
import gh_markdown
import native_api
import python_api


def _git(*args):
    # An exported source tree may sit inside an unrelated parent repository.
    if not (ROOT / ".git").exists():
        return ""
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), *args], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return ""


def repository():
    """Use the repository that built this page, including forks and pull requests."""
    env = os.environ
    remote = env.get("DOCS_REPO_URL")
    if not remote and env.get("GITHUB_REPOSITORY"):
        server = env.get("GITHUB_SERVER_URL", "https://github.com")
        remote = f"{server.rstrip('/')}/{env['GITHUB_REPOSITORY']}"
    remote = remote or env.get("READTHEDOCS_GIT_CLONE_URL") or _git(
        "config", "--get", "remote.origin.url"
    )
    ref = (env.get("DOCS_GIT_REF") or env.get("GITHUB_SHA")
           or env.get("READTHEDOCS_GIT_COMMIT_HASH") or _git("rev-parse", "HEAD"))

    # Convert SSH remotes to browser URLs. Never copy credentials from a clone URL.
    remote = re.sub(r"^git@([^:/]+):", r"https://\1/", remote)
    url = urlsplit(remote)
    path = url.path.strip("/").removesuffix(".git")
    if (url.scheme not in ("https", "ssh") or not url.hostname
            or not re.fullmatch(r"[A-Za-z0-9.-]+", url.hostname)
            or not re.fullmatch(r"[\w.-]+/[\w.-]+", path)):
        return "", ""
    return f"https://{url.hostname}/{path}", ref


project = "cosmolike-core"
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "myst_parser",
    "hawkmoth",
]
exclude_patterns = ["_build", "_generated_src"]
myst_enable_extensions = ["dollarmath", "amsmath", "colon_fence", "deflist"]
myst_heading_anchors = 4
html_theme = "pydata_sphinx_theme"
html_baseurl = os.environ.get("READTHEDOCS_CANONICAL_URL", "")
html_show_copyright = False
html_theme_options = {
    "show_toc_level": 2,
    "navigation_with_keys": False,
    "navbar_end": ["theme-switcher", "navbar-icon-links"],
}
repo_url, git_ref = repository()
if repo_url:
    html_theme_options["github_url"] = repo_url

native_api.configure(DOCS, DOCS / "_generated_src", globals())
python_api.configure(ROOT, globals())


def _stage(app):
    # GitHub Markdown and native comments remain the authored sources. Sphinx
    # sees copies with its own markup and references to the current revision.
    gh_markdown.stage_guides(ROOT, DOCS / "_generated_guides", repo_url, git_ref)
    c_doc_bridge.stage_sources(ROOT, DOCS / "_generated_src", hawkmoth=True)


def setup(app):
    native_api.setup(app)
    python_api.setup(app)
    app.connect("builder-inited", _stage)
