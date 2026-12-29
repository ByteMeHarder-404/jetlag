"""MkDocs hook: point links from docs/ to the rest of the repository at GitHub.

The pages in docs/ link to files outside it (figures, results, scripts, the README) with
relative paths, which work when browsing the repository but not on the documentation site.
At build time those links are rewritten to the repository on GitHub, and images load from
raw.githubusercontent.com. The markdown itself is not changed. Used from mkdocs.yml.
"""

from __future__ import annotations

import re

REPO_URL = "https://github.com/ByteMeHarder-404/jetlag"
RAW_URL = "https://raw.githubusercontent.com/ByteMeHarder-404/jetlag"
BRANCH = "main"
LINK = re.compile(r"(!?)\[([^\]]*)\]\(\.\./([^)\s]+)\)")


def github_url(path: str, image: bool = False) -> str:
    """Where ``path`` (relative to the repository root) lives on GitHub."""
    if image:
        return f"{RAW_URL}/{BRANCH}/{path}"
    kind = "tree" if path.endswith("/") else "blob"
    return f"{REPO_URL}/{kind}/{BRANCH}/{path}"


def on_page_markdown(markdown: str, **kwargs: object) -> str:
    return LINK.sub(
        lambda m: f"{m[1]}[{m[2]}]({github_url(m[3], image=bool(m[1]))})", markdown)
