#!/usr/bin/env python3
"""
Content-aware image retargeting (seam carving).

Resizes an image to a new width/height while preserving important content
by removing (or inserting) low-energy pixel paths ("seams") instead of
uniformly scaling.

Usage:
    python retarget.py input.jpg output.jpg --width 600
    python retarget.py input.jpg output.jpg --width 500 --height 400
    python retarget.py input.jpg output.jpg --width 500 --protect mask.png
    python retarget.py input.jpg output.jpg --width 900      # enlarge

Mask: grayscale image, same size as input; white (>128) = protect from seams.

Requires: numpy, Pillow
"""
import argparse
import sys

import numpy as np
from PIL import Image

PROTECT_WEIGHT = 1e6


def energy_map(img):
    """Gradient-magnitude energy (sum of absolute x/y gradients over channels)."""
    f = img.astype(np.float64)
    dx = np.abs(np.gradient(f, axis=1)).sum(axis=2)
    dy = np.abs(np.gradient(f, axis=0)).sum(axis=2)
    return dx + dy


def find_vertical_seam(energy):
    """Dynamic programming: return column index of the min-energy seam per row."""
    h, w = energy.shape
    M = energy.copy()
    back = np.zeros((h, w), dtype=np.int64)
    cols = np.arange(w)
    inf = np.full(1, np.inf)
    for i in range(1, h):
        prev = M[i - 1]
        left = np.concatenate([inf, prev[:-1]])
        right = np.concatenate([prev[1:], inf])
        choices = np.vstack([left, prev, right])
        k = np.argmin(choices, axis=0)
        back[i] = cols + (k - 1)
        M[i] += choices[k, cols]

    seam = np.zeros(h, dtype=np.int64)
    seam[-1] = np.argmin(M[-1])
    for i in range(h - 1, 0, -1):
        seam[i - 1] = back[i, seam[i]]
    return seam


def remove_seam(arr, seam):
    h, w = arr.shape[:2]
    keep = np.ones((h, w), dtype=bool)
    keep[np.arange(h), seam] = False
    if arr.ndim == 3:
        return arr[keep].reshape(h, w - 1, arr.shape[2])
    return arr[keep].reshape(h, w - 1)


def shrink_width(img, n, mask=None, verbose=True):
    img = img.copy()
    mask = None if mask is None else mask.copy()
    for i in range(n):
        e = energy_map(img)
        if mask is not None:
            e = e + mask * PROTECT_WEIGHT
        seam = find_vertical_seam(e)
        img = remove_seam(img, seam)
        if mask is not None:
            mask = remove_seam(mask, seam)
        if verbose and (i + 1) % 20 == 0:
            print(f"  removed {i + 1}/{n} seams", file=sys.stderr)
    return img, mask


def enlarge_width(img, n, mask=None, verbose=True):
    """Find n seams on a copy, then duplicate those seams in the original."""
    h, w = img.shape[:2]
    n = min(n, w // 2)  # stay stable: at most +50% per pass
    work = img.copy()
    wmask = None if mask is None else mask.copy()
    idx = np.tile(np.arange(w), (h, 1))
    rows = np.arange(h)
    counts = np.ones((h, w), dtype=np.int64)

    for i in range(n):
        e = energy_map(work)
        if wmask is not None:
            e = e + wmask * PROTECT_WEIGHT
        seam = find_vertical_seam(e)
        counts[rows, idx[rows, seam]] += 1
        work = remove_seam(work, seam)
        idx = remove_seam(idx, seam)
        if wmask is not None:
            wmask = remove_seam(wmask, seam)
        if verbose and (i + 1) % 20 == 0:
            print(f"  found {i + 1}/{n} seams", file=sys.stderr)

    out = np.zeros((h, w + n, img.shape[2]), dtype=img.dtype)
    new_mask = None if mask is None else np.zeros((h, w + n), dtype=mask.dtype)
    for r in range(h):
        out[r] = np.repeat(img[r], counts[r], axis=0)
        if new_mask is not None:
            new_mask[r] = np.repeat(mask[r], counts[r])
    return out, new_mask


def resize_width(img, target_w, mask=None):
    w = img.shape[1]
    if target_w < w:
        return shrink_width(img, w - target_w, mask)
    if target_w > w:
        return enlarge_width(img, target_w - w, mask)
    return img, mask


def retarget(img, width=None, height=None, mask=None):
    if width is not None:
        img, mask = resize_width(img, width, mask)
    if height is not None:
        # Transpose so rows become columns, reuse the vertical-seam code
        t = img.transpose(1, 0, 2)
        tm = None if mask is None else mask.T
        t, tm = resize_width(t, height, tm)
        img = t.transpose(1, 0, 2)
    return np.ascontiguousarray(img)


def main():
    p = argparse.ArgumentParser(description="Content-aware image retargeting (seam carving)")
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--width", type=int, help="target width in pixels")
    p.add_argument("--height", type=int, help="target height in pixels")
    p.add_argument("--protect", help="mask image; white areas are protected")
    args = p.parse_args()

    if args.width is None and args.height is None:
        p.error("give --width and/or --height")

    img = np.array(Image.open(args.input).convert("RGB"))
    mask = None
    if args.protect:
        m = Image.open(args.protect).convert("L")
        if m.size != (img.shape[1], img.shape[0]):
            p.error("mask size must match input image size")
        mask = (np.array(m) > 128).astype(np.float64)

    print(f"Input: {img.shape[1]}x{img.shape[0]}", file=sys.stderr)
    out = retarget(img, args.width, args.height, mask)
    Image.fromarray(out).save(args.output)
    print(f"Saved {args.output}: {out.shape[1]}x{out.shape[0]}", file=sys.stderr)


if __name__ == "__main__":
    main()