# -*- coding: utf-8 -*-
"""Check that every file listed in WEIGHTS_SHA256.txt is in work/ with the listed size and sha256.

    python tools/check_weights.py          # exit code 0 when every file is OK
"""
import hashlib
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    n, bad = 0, 0
    with open(os.path.join(ROOT, "WEIGHTS_SHA256.txt"), encoding="utf-8") as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            digest, size, rel = line.rstrip("\n").split(None, 2)
            n += 1
            path = os.path.join(ROOT, "work", rel)
            if not os.path.isfile(path):
                status = "MISSING"
            elif os.path.getsize(path) != int(size):
                status = "WRONG SIZE"
            elif sha256(path) != digest:
                status = "WRONG SHA256"
            else:
                status = "OK"
            bad += status != "OK"
            print("%-12s work/%s" % (status, rel), flush=True)
    print("all %d files OK" % n if not bad else "%d of %d files have problems" % (bad, n))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
