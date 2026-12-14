#!/usr/bin/env python3
"""Simple single-image CLI for nadeshiko-hdr v3 (Display P3 PQ 16-bit PNG / optional Gain Map AVIF)."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

import torch

import nadeshiko_hdr
import png16


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate HDR (Display P3 PQ) output with nadeshiko-hdr v3.")
    parser.add_argument("--model", required=True, help="Path to nadeshiko-hdr-v3.safetensors")
    parser.add_argument("--input", required=True, help="Input sRGB image (PNG)")
    parser.add_argument("--output", required=True, help="Output path (.png for Display P3 PQ 16-bit PNG, or .avif with --avif)")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="Execution device (default: auto)")
    parser.add_argument("--avif", action="store_true", help="Encode ISO 21496-1 Gain Map AVIF via avifenc instead of PQ PNG")
    parser.add_argument("--quality", type=int, default=70, help="AVIF base quality (default: 70)")
    parser.add_argument("--qgain-map", type=int, default=60, help="AVIF gain map quality (default: 60)")
    parser.add_argument("--speed", type=int, default=6, help="avifenc speed (default: 6)")
    args = parser.parse_args()

    device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device)
    if device == "cpu":
        torch.set_num_threads(1)

    in_path = Path(args.input)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model = nadeshiko_hdr.load_model(Path(args.model), device=device)
    srgb_u16 = png16.read_png_u16_rgb(in_path)
    ctx = nadeshiko_hdr.predict_lr_context(model, srgb_u16, device=device)
    del model
    pq_u16, alt_headroom_max = nadeshiko_hdr.compose_pq_u16(ctx, srgb_u16, device=device)

    if not args.avif and out_path.suffix.lower() != ".avif":
        png16.write_png_u16(out_path, pq_u16)
        print(f"Wrote Display P3 PQ 16-bit PNG: {out_path} (alt_headroom_max={alt_headroom_max})")
        return

    avifenc = shutil.which("avifenc")
    if not avifenc:
        raise RuntimeError("avifenc not found on PATH; install libavif >= 1.3 with gain map support")

    with tempfile.TemporaryDirectory(prefix="nadeshiko-hdr-") as td:
        pq_path = Path(td) / "hdr_pq.png"
        png16.write_png_u16(pq_path, pq_u16)
        cmd = [
            avifenc,
            "--codec", "aom",
            "--yuv", "444",
            "--depth", "10",
            "--cicp", "1/13/1",
            "-q", str(args.quality),
            "--speed", str(args.speed),
            "--gain-map", str(pq_path),
            "--gain-map-cicp", "12/16/12",
            "--qgain-map", str(args.qgain_map),
            "--downscale-gain-map", "2",
        ]
        if alt_headroom_max is not None:
            cmd.extend(["--alt-headroom-max", f"{alt_headroom_max:.4f}"])
        cmd.extend([str(in_path), str(out_path)])
        subprocess.run(cmd, check=True)
    print(f"Wrote Gain Map AVIF: {out_path} (alt_headroom_max={alt_headroom_max})")


if __name__ == "__main__":
    main()
