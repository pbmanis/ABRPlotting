"""Version information for abrplotting.

The version number is held only in pyproject.toml, and is read here from the
installed package metadata. The short git hash of the current commit is read
directly from the repository's .git directory (no git command is run).
"""

import importlib.metadata
from pathlib import Path


def get_version_string() -> str:
    """Return the package version followed by the short git hash.

    Returns
    -------
    str
        Version string such as "2026.12.9.0 (cac41bb)". The hash is replaced by
        "no git" if the package is not running from a git repository.
    """
    try:
        version: str = importlib.metadata.version("abrplotting")
    except importlib.metadata.PackageNotFoundError:
        version = "unknown"

    git_hash: str = "no git"
    # this file is at <repo>/src/abrplotting/version.py
    git_dir: Path = Path(__file__).resolve().parents[2] / ".git"
    head_file: Path = git_dir / "HEAD"
    if head_file.is_file():
        head: str = head_file.read_text().strip()
        if not head.startswith("ref:"):  # detached HEAD holds the hash itself
            git_hash = head[:7]
        else:
            ref: str = head.split(maxsplit=1)[1]
            ref_file: Path = git_dir / ref
            if ref_file.is_file():
                git_hash = ref_file.read_text().strip()[:7]
            elif (git_dir / "packed-refs").is_file():
                line: str
                for line in (git_dir / "packed-refs").read_text().splitlines():
                    if line.endswith(" " + ref):
                        git_hash = line[:7]
                        break
    return f"{version} ({git_hash})"
