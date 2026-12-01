"""C00 - Provide the released SpineLib files to a working copy of the repository from a local SpineToolkit copy,
verified file by file against the git blob SHA-1 pinned in scripts/spinelib_files.csv (SpineToolkit commit 62f39cf).
Equivalent to scripts/fetch_spinelib.py without network access; a file is copied only if its hash matches.

Usage: python c00_spinelib_local.py <SpineToolkit source folder containing SpineLib/> <repository root>
"""
import csv
import hashlib
import sys
from pathlib import Path


def blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def main(src: Path, repo: Path) -> int:
    rows = list(csv.DictReader(open(repo / "scripts" / "spinelib_files.csv", encoding="utf-8")))
    dest = repo / "code" / "third_party"
    ok = 0
    for r in rows:
        f = src / r["path"]
        if not f.exists():
            print("MISSING", r["path"])
            continue
        data = f.read_bytes()
        if blob_sha1(data) != r["git_blob_sha1"]:
            # git normalizes CRLF to LF in the blob; accept a checkout whose only difference is line endings
            lf = data.replace(b"\r\n", b"\n")
            if blob_sha1(lf) != r["git_blob_sha1"]:
                print("BAD    ", r["path"])
                continue
            data = lf
        out = dest / r["path"]
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
        ok += 1
    print(f"{ok}/{len(rows)} SpineLib files verified against SpineToolkit@62f39cf and copied")
    return 0 if ok == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))
