"""Find input files whose names were typed in another Unicode normalization form.

Files copied from a Mac or an iPhone often keep Korean names decomposed (NFD),
while names typed or pasted on Windows are composed (NFC). Both look the same
but are different strings, so a plain lookup reports the file as missing.
"""

import unicodedata
from pathlib import Path


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def _find_entry(directory: Path, name: str) -> Path | None:
    wanted = _nfc(name)
    try:
        entries = list(directory.iterdir())
    except OSError:
        return None
    for entry in entries:
        if _nfc(entry.name) == wanted:
            return entry
    return None


def resolve_input_path(path: str | Path) -> Path:
    """Return the existing file that ``path`` names, matching names by NFC form.

    Each missing path component is looked up again among its directory's
    entries after NFC normalization. When nothing matches, ``path`` is returned
    unchanged so the caller reports it as given.
    """
    requested = Path(path)
    if requested.exists():
        return requested
    current = Path(requested.anchor)
    parts = requested.parts[1:] if requested.anchor else requested.parts
    for part in parts:
        step = current / part
        if not step.exists():
            match = _find_entry(current, part)
            if match is None:
                return requested
            step = match
        current = step
    return current
