"""16-bit PNG metadata inspection, lossless RGB/RGBA serialization, and 2x Lanczos3 downscaling.

Top-level imports intentionally exclude numpy and torch so encode-only workers
(which only install Pillow) can inspect PNG headers and validate intermediates.
"""

from __future__ import annotations

import os
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PIL import Image

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
PNG_IEND = bytes.fromhex("0000000049454e44ae426082")


@dataclass(frozen=True)
class PngHeader:
    width: int
    height: int
    bit_depth: int
    color_type: int
    has_trns: bool

    @property
    def is_u16_rgb_opaque(self) -> bool:
        return self.bit_depth == 16 and self.color_type == 2 and not self.has_trns

    @property
    def is_u16_rgba(self) -> bool:
        return self.bit_depth == 16 and self.color_type == 6


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    body = chunk_type + data
    return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)


def _read_ihdr_and_flags(path: Path) -> tuple[PngHeader, int] | None:
    with path.open("rb") as fp:
        if fp.read(8) != PNG_SIGNATURE:
            return None
        header = fp.read(8)
        if len(header) != 8:
            return None
        ihdr_len, chunk_type = struct.unpack(">I4s", header)
        if chunk_type != b"IHDR" or ihdr_len < 13:
            return None
        ihdr = fp.read(ihdr_len)
        if len(ihdr) != ihdr_len or len(fp.read(4)) != 4:
            return None
        width, height, bit_depth, color_type, _comp, _filt, interlace = struct.unpack(">IIBBBBB", ihdr[:13])
        has_trns = False
        while True:
            chunk = fp.read(8)
            if len(chunk) < 8:
                break
            length, ctype = struct.unpack(">I4s", chunk)
            if ctype == b"tRNS":
                has_trns = True
                break
            if ctype in (b"IDAT", b"IEND"):
                break
            fp.seek(length + 4, os.SEEK_CUR)
    return PngHeader(width=width, height=height, bit_depth=bit_depth, color_type=color_type, has_trns=has_trns), interlace


def inspect_png(path: Path) -> PngHeader | None:
    """Return PNG IHDR metadata and tRNS presence without decoding pixel buffers."""
    parsed = _read_ihdr_and_flags(path)
    return parsed[0] if parsed is not None else None


def validate_png_file(path: Path, expected_size: tuple[int, int]) -> PngHeader:
    """Validate signature, IHDR dimensions, Pillow CRC verification, full decode, and IEND trailer."""
    from PIL import Image

    header = inspect_png(path)
    if header is None or (header.width, header.height) != expected_size:
        raise ValueError(
            f"expected PNG {expected_size}, got {None if header is None else (header.width, header.height)}"
        )
    with path.open("rb") as stream:
        with Image.open(stream) as image:
            if image.format != "PNG" or image.size != expected_size:
                raise ValueError(f"expected PNG {expected_size}, got {image.format} {image.size}")
            image.verify()
        stream.seek(0, os.SEEK_END)
        if stream.tell() < len(PNG_IEND):
            raise ValueError("incomplete IEND")
        stream.seek(-len(PNG_IEND), os.SEEK_END)
        if stream.read() != PNG_IEND:
            raise ValueError("incomplete IEND")
    with Image.open(path) as image:
        image.load()
    return header


def float_to_u16(rgb_f32) -> object:
    """Quantize [0, 1] float32 RGB [H, W, 3] to contiguous uint16."""
    import numpy as np

    arr = np.asarray(rgb_f32)
    if arr.ndim != 3 or arr.shape[2] != 3 or not np.issubdtype(arr.dtype, np.floating):
        raise ValueError(f"Expected float RGB [H, W, 3], got {arr.dtype} {arr.shape}")
    return np.ascontiguousarray(np.round(np.clip(arr, 0.0, 1.0) * 65535.0).astype(np.uint16))


def write_png_u16(path: Path, pixels, *, compress_level: int = 6) -> None:
    """Write a lossless 16-bit RGB (shape HxWx3) or RGBA (HxWx4) PNG."""
    import numpy as np

    arr = np.asarray(pixels)
    if arr.dtype != np.uint16 or arr.ndim != 3 or arr.shape[2] not in (3, 4) or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError(f"Expected uint16 [H, W, 3|4] image, got {arr.dtype} {arr.shape}")

    height, width, channels = arr.shape
    color_type = 2 if channels == 3 else 6
    row_bytes = width * channels * 2

    scanlines = np.empty((height, 1 + row_bytes), dtype=np.uint8)
    scanlines[:, 0] = 0
    scanlines[:, 1:] = np.ascontiguousarray(arr, dtype=">u2").view(np.uint8).reshape(height, row_bytes)

    ihdr = _png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 16, color_type, 0, 0, 0))
    idat = _png_chunk(b"IDAT", zlib.compress(memoryview(scanlines), level=compress_level))
    iend = _png_chunk(b"IEND", b"")

    path.parent.mkdir(parents=True, exist_ok=True)
    import tempfile

    fd, tmp_str = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp = Path(tmp_str)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(PNG_SIGNATURE)
            stream.write(ihdr)
            stream.write(idat)
            stream.write(iend)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def _unfilter_scanlines(raw_rows, row_bytes: int, bpp: int):
    import numpy as np

    height = raw_rows.shape[0]
    out = np.empty((height, row_bytes), dtype=np.uint8)
    prior = bytearray(row_bytes)
    for y in range(height):
        flt = int(raw_rows[y, 0])
        src = bytes(raw_rows[y, 1:])
        if flt == 0:
            cur = bytearray(src)
        elif flt == 1:
            cur = bytearray(row_bytes)
            for i in range(row_bytes):
                left = cur[i - bpp] if i >= bpp else 0
                cur[i] = (src[i] + left) & 0xFF
        elif flt == 2:
            cur = bytearray((src[i] + prior[i]) & 0xFF for i in range(row_bytes))
        elif flt == 3:
            cur = bytearray(row_bytes)
            for i in range(row_bytes):
                left = cur[i - bpp] if i >= bpp else 0
                cur[i] = (src[i] + ((left + prior[i]) >> 1)) & 0xFF
        elif flt == 4:
            cur = bytearray(row_bytes)
            for i in range(row_bytes):
                left = cur[i - bpp] if i >= bpp else 0
                up = prior[i]
                up_left = prior[i - bpp] if i >= bpp else 0
                cur[i] = (src[i] + _paeth(left, up, up_left)) & 0xFF
        else:
            raise ValueError(f"Unsupported PNG filter byte {flt}")
        out[y] = np.frombuffer(cur, dtype=np.uint8)
        prior = cur
    return out


def read_png_u16_rgb(path: Path):
    """Read an opaque image into contiguous uint16 [H, W, 3] preserving native 16-bit PNG pixels."""
    import numpy as np

    parsed = _read_ihdr_and_flags(path)
    if parsed is None:
        raise ValueError(f"Not a valid PNG file: {path}")
    header, interlace = parsed

    if header.is_u16_rgb_opaque and interlace == 0:
        idat_chunks: list[bytes] = []
        with path.open("rb") as fp:
            fp.seek(8)
            while True:
                chunk_hdr = fp.read(8)
                if len(chunk_hdr) < 8:
                    break
                length, ctype = struct.unpack(">I4s", chunk_hdr)
                if ctype == b"IDAT":
                    payload = fp.read(length)
                    if len(payload) != length or len(fp.read(4)) != 4:
                        raise ValueError(f"Truncated IDAT in {path}")
                    idat_chunks.append(payload)
                elif ctype == b"IEND":
                    break
                else:
                    fp.seek(length + 4, os.SEEK_CUR)
        raw = zlib.decompress(b"".join(idat_chunks))
        row_bytes = header.width * 6
        expected_len = header.height * (1 + row_bytes)
        if len(raw) != expected_len:
            raise ValueError(f"Unexpected decompressed PNG size in {path}: {len(raw)} != {expected_len}")
        rows = np.frombuffer(raw, dtype=np.uint8).reshape(header.height, 1 + row_bytes)
        if bool(np.all(rows[:, 0] == 0)):
            payload = np.ascontiguousarray(rows[:, 1:])
        else:
            payload = _unfilter_scanlines(rows, row_bytes, 6)
        u16_be = payload.reshape(-1).view(">u2")
        return np.ascontiguousarray(u16_be.astype(np.uint16)).reshape(header.height, header.width, 3)

    from PIL import Image

    with Image.open(path) as im:
        rgb = im.convert("RGB")
        return np.ascontiguousarray(np.asarray(rgb, dtype=np.uint16) * np.uint16(257))


def lanczos3_downscale_2x_f32(rgb_f32):
    """High-precision separable Lanczos-3 2x downscale on float32 RGB [2H, 2W, 3]."""
    import numpy as np

    arr = np.asarray(rgb_f32, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] < 2 or arr.shape[1] < 2 or arr.shape[0] % 2 or arr.shape[1] % 2:
        raise ValueError(f"Expected even-dimension [2H, 2W, 3] RGB array, got {arr.shape}")

    offsets = np.arange(-5, 7, dtype=np.float32) - 0.5  # Symmetric 12 taps around 2*j + 0.5
    weights = (np.sinc(offsets / 2.0) * np.sinc(offsets / 6.0)).astype(np.float32)
    weights /= weights.sum()

    h2, w2, _ = arr.shape
    h1, w1 = h2 // 2, w2 // 2

    # Horizontal pass
    base_x = np.arange(w1, dtype=np.intp) * 2
    horiz = np.zeros((h2, w1, 3), dtype=np.float32)
    for k, weight in enumerate(weights):
        idx = np.clip(base_x + (k - 5), 0, w2 - 1)
        horiz += arr[:, idx, :] * weight

    # Vertical pass
    base_y = np.arange(h1, dtype=np.intp) * 2
    out = np.zeros((h1, w1, 3), dtype=np.float32)
    for k, weight in enumerate(weights):
        idx = np.clip(base_y + (k - 5), 0, h2 - 1)
        out += horiz[idx, :, :] * weight

    return np.ascontiguousarray(np.clip(out, 0.0, 1.0), dtype=np.float32)
