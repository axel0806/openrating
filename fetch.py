"""Fetch only selected Parquet tables from a public Kaggle archive."""

import functools
import io
import os
import re
import subprocess
import zipfile
from pathlib import Path

import requests

URL = "https://www.kaggle.com/api/v1/datasets/download/zhangx1ang/cs2-s-tier-demos-member-a"
CACHE = Path(".cache")
CACHE.mkdir(exist_ok=True)


@functools.cache
def download_url():
    location = subprocess.check_output(
        ["curl", "-fsS", "-r", "0-499", "-o", os.devnull, "-w", "%{redirect_url}", URL],
        text=True,
    ).strip()
    if not location.startswith("https://storage.googleapis.com"):
        raise RuntimeError(
            "Kaggle download unavailable. See README for manual extraction."
        )
    return location


class Archive(io.RawIOBase):
    def __init__(self):
        self.pos = 0
        self.size = 20145580511
        self.start = self.size - 5_000_000
        index = CACHE / f"central-{self.size}"
        if not index.exists():
            index.write_bytes(self.get(self.start, self.size))
        self.tail = index.read_bytes()

    @staticmethod
    def get(a, b):
        with requests.get(
            download_url(),
            headers={"Range": f"bytes={a}-{b - 1}"},
            stream=True,
            timeout=100,
        ) as resp:
            if resp.status_code != 206:
                raise ValueError(f"Range request returned {resp.status_code}")
            data = resp.content
        if len(data) != b - a:
            raise ValueError("Incomplete byte range")
        return data

    def tell(self):
        return self.pos

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.pos = [0, self.pos, self.size][whence] + offset
        return self.pos

    def read(self, n=-1):
        a = self.pos
        b = self.size if n < 0 else min(self.size, a + n)
        self.pos = b
        return (
            self.tail[a - self.start : b - self.start]
            if a >= self.start
            else self.get(a, b)
        )


def extract(group):
    import struct
    import zlib

    first = group[0].header_offset
    last = group[-1]
    raw = Archive.get(
        first, min(20145580511, last.header_offset + last.compress_size + 512)
    )
    for f in group:
        off = f.header_offset - first
        a, b = struct.unpack_from("<HH", raw, off + 26)
        offset = off + 30 + a + b
        data = raw[offset : offset + f.compress_size]
        if f.compress_type == zipfile.ZIP_DEFLATED:
            data = zlib.decompress(data, -15)
        if zlib.crc32(data) != f.CRC:
            raise ValueError(f.filename)
        target = CACHE.joinpath(*f.filename.split("/")[-3:])
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


def fetch(ids, ticks=False):
    from concurrent.futures import ThreadPoolExecutor

    z = zipfile.ZipFile(Archive())
    groups = {}
    for f in z.infolist():
        parts = f.filename.split("/")
        if len(parts) < 5 or parts[-3] not in ids:
            continue
        match, mapname, name = parts[-3:]
        if not re.fullmatch("m[0-9]+_de_[a-z0-9]+", mapname):
            continue
        if not name.endswith(".parquet") or (CACHE / match / mapname / name).exists():
            continue
        if name in ["bomb.parquet", "damages.parquet"]:
            index = 0
        elif name in ["kills.parquet", "rounds.parquet"]:
            index = 1
        elif name == "ticks.parquet" and ticks:
            index = 2
        else:
            continue
        groups.setdefault((match, mapname, index), []).append(f)
    print(f"Downloading {len(groups)} ranges", flush=True)
    with ThreadPoolExecutor(4) as pool:
        for i, _ in enumerate(pool.map(extract, groups.values())):
            if i % 20 == 19:
                print(i + 1, flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--astana", action="store_true", help="Include the external test event"
    )
    parser.add_argument(
        "--rio", action="store_true", help="Include IEM Rio for third-event validation"
    )
    args = parser.parse_args()
    ids = set(range(2394971, 2395003))
    if args.astana:
        ids.update(range(2394116, 2394157))
    if args.rio:
        ids.update(range(2393081, 2393089))
        ids.update(range(2393224, 2393246))
    fetch({str(i) for i in ids}, True)
