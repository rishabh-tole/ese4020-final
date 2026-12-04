"""Download MOVi-A (128x128 TFDS shards) and convert to 64x64 uint8 arrays.

Shards are streamed one at a time (download -> convert -> delete), so peak disk use stays
around a few hundred MB even though the full train split is ~62 GB. Converted shards are
saved as small .npz files, which makes the job resumable; `consolidate` then concatenates
them into one memory-mappable .npy per split.

Usage:
    python -m slotcourse.data.prepare download --split validation
    python -m slotcourse.data.prepare download --split train --max-shards 64
    python -m slotcourse.data.prepare consolidate
"""

from __future__ import annotations

import argparse
import json
import logging
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from numpy.lib.format import open_memmap
from tqdm import tqdm

from slotcourse.config import DATA_DIR, FRAME_SIZE, NUM_FRAMES
from slotcourse.data.tfrecord import decode_png_stack, iter_records, parse_example

log = logging.getLogger(__name__)

BASE_URL = "https://storage.googleapis.com/kubric-public/tfds/movi_a/128x128/1.0.0"
NUM_SHARDS = {"train": 512, "validation": 16}
KEYS = {"video", "segmentations", "metadata/video_name"}


def shard_url(split: str, index: int) -> str:
    return f"{BASE_URL}/movi_a-{split}.tfrecord-{index:05d}-of-{NUM_SHARDS[split]:05d}"


def downsample_video(video: np.ndarray, size: int = FRAME_SIZE) -> np.ndarray:
    """Area-average [T, H, W, 3] uint8 frames down to [T, size, size, 3]."""
    t, h, w, c = video.shape
    f = h // size
    if h != w or h % size:
        raise ValueError(f"Cannot downsample {h}x{w} to {size}")
    pooled = video.reshape(t, size, f, size, f, c).astype(np.float32).mean(axis=(2, 4))
    return np.round(pooled).astype(np.uint8)


def downsample_seg(seg: np.ndarray, size: int = FRAME_SIZE) -> np.ndarray:
    """Nearest-neighbour downsample of integer masks [T, H, W(,1)] -> [T, size, size]."""
    seg = seg[..., 0] if seg.ndim == 4 else seg
    f = seg.shape[1] // size
    return seg[:, f // 2 :: f, f // 2 :: f].astype(np.uint8)


def convert_shard(path: Path) -> dict[str, np.ndarray]:
    videos, segs, names = [], [], []
    for record in iter_records(path):
        ex = parse_example(record, KEYS)
        video = decode_png_stack(ex["video"])
        seg = decode_png_stack(ex["segmentations"])
        if video.shape[0] != NUM_FRAMES:
            raise ValueError(f"Expected {NUM_FRAMES} frames, got {video.shape[0]}")
        videos.append(downsample_video(video))
        segs.append(downsample_seg(seg))
        names.append(ex["metadata/video_name"][0].decode())
    return {"video": np.stack(videos), "seg": np.stack(segs), "name": np.asarray(names)}


def process_shard(split: str, index: int, out_dir: Path) -> Path:
    out = out_dir / f"{split}-{index:05d}.npz"
    if out.exists():
        return out
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        raw = Path(tmp) / "shard.tfrecord"
        urllib.request.urlretrieve(shard_url(split, index), raw)  # noqa: S310 (fixed https URL)
        arrays = convert_shard(raw)
    partial = out.with_suffix(".partial.npz")
    np.savez(partial, **arrays)
    partial.rename(out)
    return out


# Fresh held-out test set: official train shards that no experiment has ever downloaded
# (training uses shards 0-63). Kept in their own folder so `consolidate` never mixes them into train.
HELDOUT_SHARDS = range(480, 512)
HELDOUT_DIR = "heldout_shards"


def download(split: str, max_shards: int | None, workers: int, data_dir: Path,
             indices: range | None = None, subdir: str = "shards") -> None:
    out_dir = data_dir / subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    if indices is None:
        indices = range(min(NUM_SHARDS[split], max_shards or NUM_SHARDS[split]))
    n = len(indices)
    failures: list[tuple[int, str]] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(process_shard, split, i, out_dir): i for i in indices}
        for fut in tqdm(as_completed(futures), total=n, desc=f"{split} shards"):
            try:
                fut.result()
            except Exception as exc:  # keep going; report at the end so reruns resume
                failures.append((futures[fut], repr(exc)))
                log.error("Shard %s/%d failed: %r", split, futures[fut], exc)
    if failures:
        raise RuntimeError(f"{len(failures)} shard(s) failed; rerun to resume: {failures[:3]}")


def _write_arrays(files: list[Path], data_dir: Path, stem: str) -> int:
    counts = []
    for f in files:
        with np.load(f) as z:
            counts.append(len(z["name"]))
    total = sum(counts)
    shape = (total, NUM_FRAMES, FRAME_SIZE, FRAME_SIZE)
    vid = open_memmap(data_dir / f"{stem}_video.npy", "w+", np.uint8, shape + (3,))
    seg = open_memmap(data_dir / f"{stem}_seg.npy", "w+", np.uint8, shape)
    names: list[str] = []
    start = 0
    for f, c in zip(files, counts):
        with np.load(f) as z:
            vid[start : start + c] = z["video"]
            seg[start : start + c] = z["seg"]
            names.extend(z["name"].tolist())
        start += c
    vid.flush()
    seg.flush()
    (data_dir / f"{stem}_names.json").write_text(json.dumps(names))
    return total


def consolidate_heldout(data_dir: Path) -> None:
    """heldout_shards/train-004xx.npz -> heldout_video.npy / heldout_seg.npy (fresh test set)."""
    files = sorted((data_dir / HELDOUT_DIR).glob("train-*[0-9].npz"))
    if len(files) != len(HELDOUT_SHARDS):
        raise RuntimeError(f"expected {len(HELDOUT_SHARDS)} held-out shards, found {len(files)}; rerun download")
    total = _write_arrays(files, data_dir, "heldout")
    log.info("heldout: %d videos from %d shards", total, len(files))


def consolidate(data_dir: Path) -> None:
    """Concatenate shard .npz files into {split}_video.npy / {split}_seg.npy + names json."""
    shard_dir = data_dir / "shards"
    for split in NUM_SHARDS:
        files = sorted(shard_dir.glob(f"{split}-*[0-9].npz"))
        if not files:
            log.warning("No shards for split %s", split)
            continue
        counts = []
        for f in files:
            with np.load(f) as z:
                counts.append(len(z["name"]))
        total = sum(counts)
        shape = (total, NUM_FRAMES, FRAME_SIZE, FRAME_SIZE)
        vid = open_memmap(data_dir / f"{split}_video.npy", "w+", np.uint8, shape + (3,))
        seg = open_memmap(data_dir / f"{split}_seg.npy", "w+", np.uint8, shape)
        names: list[str] = []
        start = 0
        for f, c in zip(files, counts):
            with np.load(f) as z:
                vid[start : start + c] = z["video"]
                seg[start : start + c] = z["seg"]
                names.extend(z["name"].tolist())
            start += c
        vid.flush()
        seg.flush()
        (data_dir / f"{split}_names.json").write_text(json.dumps(names))
        log.info("%s: %d videos from %d shards", split, total, len(files))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download")
    d.add_argument("--split", choices=list(NUM_SHARDS), required=True)
    d.add_argument("--max-shards", type=int, default=None, help="limit shards (train has 512, ~19 videos each)")
    d.add_argument("--workers", type=int, default=4)
    sub.add_parser("consolidate")
    h = sub.add_parser("heldout", help="download + consolidate the fresh held-out test shards (480-511)")
    h.add_argument("--workers", type=int, default=6)
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = p.parse_args()
    if args.cmd == "download":
        download(args.split, args.max_shards, args.workers, args.data_dir)
    elif args.cmd == "heldout":
        download("train", None, args.workers, args.data_dir, indices=HELDOUT_SHARDS, subdir=HELDOUT_DIR)
        consolidate_heldout(args.data_dir)
    else:
        consolidate(args.data_dir)


if __name__ == "__main__":
    main()
