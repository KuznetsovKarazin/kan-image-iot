"""Network-independent regression check for a PNG served under a COCO .jpg name."""

import hashlib
import io
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prepare import prepare


class Replay:
    def __init__(self, correct):
        self.payloads = iter([b"not an image", image("JPEG", "red"), correct])
        self.requests = 0

    def get(self, url):
        self.requests += 1
        return SimpleNamespace(status_code=200, content=next(self.payloads))


def image(fmt, color):
    buf = io.BytesIO()
    Image.new("RGB", (128, 128), color).save(buf, fmt)
    return buf.getvalue()


def run():
    png = image("PNG", "green")
    row = {
        "filename": "person/COCO_val2014_000000320612.jpg",
        "sha256": hashlib.sha256(image("JPEG", "green")).hexdigest(),
    }
    with TemporaryDirectory() as root:
        dest = Path(root)
        client = Replay(png)
        if prepare(row, dest, None, client) != "ok" or client.requests != 3:
            raise ValueError("Mirrors did not reject malformed and wrong images")
        if prepare(row, dest, None, None) != "cache":
            raise ValueError("Cache replay")
        path = dest / row["filename"]
        path.write_bytes(b"changed")
        try:
            prepare(row, dest, None, client)
        except ValueError:
            if path.read_bytes() != b"changed":
                raise ValueError("Existing file modified")
        else:
            raise ValueError("Existing mismatch ignored")
        print(
            "PASS. A PNG payload at a .jpg URL was accepted only after digest verification."
        )


if __name__ == "__main__":
    run()
