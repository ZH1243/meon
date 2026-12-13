from functools import lru_cache
from importlib.metadata import distribution
from pathlib import Path
import sys


@lru_cache(maxsize=1)
def data_root():
    """Find the same configuration and CuTe sources in an editable or wheel install."""
    # Locate the shared sources independently of the caller's launch profiles.
    marker = Path("metadata/metadata_cute.py")
    package = Path(__file__).resolve().parent
    for root in (package.parents[1], Path(sys.prefix) / "share/meon", package.parent / "share/meon"):
        if (root / marker).is_file():
            return root
    # User-site and custom installation schemes record the actual relative data path.
    for entry in distribution("meon").files or ():
        if entry.parts[-4:] == ("share", "meon", *marker.parts):
            return Path(entry.locate()).resolve().parents[1]
    raise FileNotFoundError(f"meon installation is missing {marker}")
