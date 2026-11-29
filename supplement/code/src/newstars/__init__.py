"""newstars: find transiting-planet candidates in public TESS data that no catalog lists yet."""
__version__ = "0.1.0"


def code_fingerprint() -> str:
    """Short hash of this package's source files: identifies the exact code that produced a result."""
    import hashlib
    from pathlib import Path

    h = hashlib.sha256()
    for f in sorted(Path(__file__).parent.glob("*.py")):
        h.update(f.name.encode()); h.update(f.read_bytes())
    return h.hexdigest()[:12]
