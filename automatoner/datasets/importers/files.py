"""Read user files into row dicts / DataFrames."""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd


def read_table(path: Path) -> pd.DataFrame:
    ext = path.suffix.lower()
    if ext in (".csv", ".txt"):
        return pd.read_csv(path)
    if ext == ".tsv":
        return pd.read_csv(path, sep="\t")
    if ext == ".parquet":
        return pd.read_parquet(path)
    if ext in (".jsonl", ".ndjson"):
        return pd.read_json(path, lines=True)
    if ext == ".json":
        return pd.read_json(path)
    raise ValueError(f"unsupported table format: {ext}")


def read_records(path: Path) -> list[dict[str, Any]]:
    ext = path.suffix.lower()
    if ext in (".jsonl", ".ndjson"):
        rows = []
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path.name} line {i}: invalid JSON ({e.msg})") from e
        return rows
    if ext == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data = data.get("data") or data.get("rows") or [data]
        return list(data)
    df = read_table(path)
    return json.loads(df.to_json(orient="records", force_ascii=False))


MAX_ZIP_MEMBERS = 20000


class TooLarge(ValueError):
    pass


def _limit(max_bytes: int | None) -> int:
    if max_bytes is not None:
        return max_bytes
    from ... import config
    return config.max_unpacked_bytes()


def _zip_members(zf: zipfile.ZipFile, max_bytes: int):
    """(info, chunks) for each file in a zip. Counts the bytes that really come out, not the sizes the archive claims."""
    infos = [i for i in zf.infolist() if not i.is_dir()]
    if len(infos) > MAX_ZIP_MEMBERS:
        raise TooLarge(f"the zip holds {len(infos)} files; the limit is {MAX_ZIP_MEMBERS}")
    left = [max_bytes]

    def chunks(info: zipfile.ZipInfo):
        with zf.open(info) as src:
            while True:
                block = src.read(1 << 20)
                if not block:
                    return
                left[0] -= len(block)
                if left[0] < 0:
                    raise TooLarge(f"the zip unpacks to more than {max_bytes // (1024 * 1024)} MB; raise AUTOMATONER_MAX_UNPACKED_MB if that is intended")
                yield block

    for info in infos:
        yield info, chunks(info)


def safe_extract_zip(data: bytes, dest: Path, max_bytes: int | None = None) -> list[Path]:
    """Extract a zip, refusing paths that escape dest (zip slip) and archives that unpack beyond the size limit (zip bombs)."""
    dest = dest.resolve()
    out = []
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        for info in zf.infolist():
            target = (dest / info.filename).resolve()
            if dest != target and dest not in target.parents:
                raise ValueError(f"unsafe path in zip: {info.filename}")
        for info, chunks in _zip_members(zf, _limit(max_bytes)):
            target = (dest / info.filename).resolve()
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("wb") as dst:
                for block in chunks:
                    dst.write(block)
            out.append(target)
    return out


def read_zip_members(data: bytes, max_bytes: int | None = None) -> list[bytes]:
    """The contents of every file in a zip, in memory, within the unpacked-size limit."""
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        return [b"".join(chunks) for _, chunks in _zip_members(zf, _limit(max_bytes))]


def gunzip(data: bytes, max_bytes: int | None = None) -> bytes:
    """Decompress gzip data (returned unchanged when it is not gzip), refusing output beyond the size limit."""
    if data[:2] != b"\x1f\x8b":
        return data
    import zlib
    limit = _limit(max_bytes)
    d = zlib.decompressobj(wbits=zlib.MAX_WBITS | 16)
    out, size, rest = [], 0, data
    while rest:
        block = d.decompress(rest, 1 << 22)
        size += len(block)
        if size > limit:
            raise TooLarge(f"the gzip file unpacks to more than {limit // (1024 * 1024)} MB; raise AUTOMATONER_MAX_UNPACKED_MB if that is intended")
        out.append(block)
        if d.unconsumed_tail:
            rest = d.unconsumed_tail
        elif d.eof and d.unused_data:  # several gzip members back to back, as log shippers write them
            rest, d = d.unused_data, zlib.decompressobj(wbits=zlib.MAX_WBITS | 16)
        else:
            break
    return b"".join(out)
