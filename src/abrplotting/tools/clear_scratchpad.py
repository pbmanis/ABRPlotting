"""
Clear a Claude scratchpad folder: every file and folder in it.

Lists what it would delete and deletes nothing unless --yes is given.

Usage::

    python -m abrplotting.tools.clear_scratchpad FOLDER [--yes]

FOLDER is the scratchpad, e.g. /private/tmp/claude-501/<project>/<session>/scratchpad.
"""

import argparse
import shutil
from pathlib import Path

from abrplotting.version import get_version_string


def main() -> None:
    """List (and with --yes, delete) the contents of the scratchpad folder."""
    print(f"clear_scratchpad  version {get_version_string():s}")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument("folder", type=Path, help="the scratchpad folder")
    parser.add_argument("--yes", action="store_true", help="delete (default: only list)")
    args: argparse.Namespace = parser.parse_args()
    folder: Path = args.folder.resolve()
    # a guard against pointing it at the wrong place
    if "claude" not in str(folder) or folder.name != "scratchpad":
        raise SystemExit(f"not a Claude scratchpad folder: {folder!s}")
    targets: list[Path] = sorted(folder.iterdir())
    for path in targets:
        is_folder: bool = path.is_dir() and not path.is_symlink()
        print(f"{'deleting' if args.yes else 'would delete':s}  {path.name:s}"
              f"{'/' if is_folder else '':s}")  # fmt: skip
        if args.yes:
            if is_folder:
                shutil.rmtree(path)
            else:
                path.unlink()
    print(f"{len(targets):d} items {'deleted' if args.yes else 'listed; rerun with --yes':s}")


if __name__ == "__main__":
    main()
