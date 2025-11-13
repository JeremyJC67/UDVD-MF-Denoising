#!/usr/bin/env python3
"""
convert_jpg_stack.py

Convert a folder of JPEG frames into a single float32 stack that UDVD can read.
Example:
    python convert_jpg_stack.py \
        --input-dir /home/jicwang/atom-research/dataset/1742 \
        --output /home/jicwang/atom-research/dataset/1742/1742_stack.npy
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import tifffile


def load_jpg_stack(input_dir: Path, pattern: str = "*.jpg") -> np.ndarray:
    files = sorted(input_dir.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files matched {pattern} in {input_dir}")
    frames = []
    for fp in files:
        img = Image.open(fp).convert("F")  # grayscale float32
        frames.append(np.array(img, dtype=np.float32))
    stack = np.stack(frames).astype(np.float32)  # [num_frames, H, W]
    return stack


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True, help="Directory with JPEG frames")
    parser.add_argument(
        "--output",
        required=True,
        help="Output file (.npy or .tif); extension decides the format",
    )
    parser.add_argument("--pattern", default="*.jpg", help="Glob pattern, default *.jpg")
    args = parser.parse_args()

    input_dir = Path(args.input_dir).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()

    stack = load_jpg_stack(input_dir, args.pattern)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.suffix.lower() == ".npy":
        np.save(output_path, stack)
    elif output_path.suffix.lower() in {".tif", ".tiff"}:
        tifffile.imwrite(output_path, stack, dtype=np.float32)
    else:
        raise ValueError("Output must end with .npy or .tif/.tiff")

    print(f"Saved {stack.shape[0]} frames to {output_path}")


if __name__ == "__main__":
    main()
