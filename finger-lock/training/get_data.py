#!/usr/bin/env python3
"""Download the photos you collected on the board's web page to this laptop.

Usage (from the ArduinoApps folder):
    finger-lock/training/.venv/bin/python finger-lock/training/get_data.py

Copies /home/arduino/ArduinoApps/finger-lock/data/images from the board into
finger-lock/training/data/images, replacing what was there (so bursts you
deleted on the web page disappear here too). Uses the same USB / Wi-Fi board
search as tools/deploy.py.
"""
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "tools"))
from deploy import REMOTE_DIR, SSH_OPTS, find_board, remote, run  # noqa: E402

REMOTE_IMAGES = f"{REMOTE_DIR}/finger-lock/data/images"
LOCAL = HERE / "data"


def main():
    board = find_board()
    r = remote(board, f"test -d {REMOTE_IMAGES}", check=False, quiet=True, timeout=15)
    if r is None or r.returncode != 0:
        sys.exit("No photos on the board yet. Collect some on the web page first.")

    incoming = LOCAL / "incoming"
    shutil.rmtree(incoming, ignore_errors=True)
    incoming.mkdir(parents=True)
    kind, target = board
    if kind == "adb":
        run(["adb", "pull", REMOTE_IMAGES, str(incoming)])
    else:
        run(["scp", *SSH_OPTS, "-r", "-q", f"{target}:{REMOTE_IMAGES}", str(incoming)])

    shutil.rmtree(LOCAL / "images", ignore_errors=True)
    (incoming / "images").rename(LOCAL / "images")
    shutil.rmtree(incoming)

    print("\nPhotos per finger count:")
    for d in range(6):
        n = len(list((LOCAL / "images" / str(d)).glob("*.jpg")))
        print(f"  {d}: {n}")
    print(f"Saved in {LOCAL / 'images'}")


if __name__ == "__main__":
    main()
