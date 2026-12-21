"""Stage 1: timestamped CLIP frame retrieval. Run with --help."""
import argparse
import json
import math
import os
from pathlib import Path
import time

import cv2
import numpy as np

MODEL = "openai/clip-vit-base-patch32"


def normalize(values):
    values = np.asarray(values, dtype=np.float32)
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    if not np.isfinite(values).all() or np.any(norms <= 0):
        raise ValueError("Embeddings must be finite and nonzero")
    return values / norms


class Encoder:
    def __init__(self, model=MODEL, revision="main", device="auto"):
        import torch
        from transformers import CLIPModel, CLIPProcessor
        self.torch = torch
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        if self.device == "cpu":
            torch.set_num_threads(4)
        cache = os.environ.get("HF_HOME", str(Path(".cache/huggingface").resolve()))
        self.model = CLIPModel.from_pretrained(model, revision=revision, cache_dir=cache).to(self.device).eval()
        self.revision = getattr(self.model.config, "_commit_hash", None) or revision
        self.processor = CLIPProcessor.from_pretrained(model, revision=self.revision, cache_dir=cache)

    def encode(self, *, images=None, texts=None):
        if texts is not None:
            inputs = self.processor(text=texts, padding=True, return_tensors="pt")
            if inputs["input_ids"].shape[1] > self.model.config.text_config.max_position_embeddings:
                raise ValueError("Query exceeds CLIP's token limit; shorten it")
        else:
            inputs = self.processor(images=images, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with self.torch.inference_mode():
            if texts is not None:
                pooled = self.model.text_model(**inputs).pooler_output
                features = self.model.text_projection(pooled)
            else:
                pooled = self.model.vision_model(**inputs).pooler_output
                features = self.model.visual_projection(pooled)
        return normalize(features.float().cpu().numpy())


def sample_frames(path, seconds):
    """Decode sequentially; use decoder timestamps, falling back to FPS if absent."""
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Sampling interval must be positive and finite")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(fps) or fps <= 0:
        cap.release()
        raise ValueError(f"Invalid video frame rate: {path}")
    next_time, number, previous = 0.0, 0, -1.0
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if not math.isfinite(timestamp) or timestamp <= previous:
                timestamp = number / fps
            if timestamp < previous:
                raise ValueError("Nonmonotonic timestamps; transcode video to constant frame rate")
            previous = timestamp
            if timestamp + 1e-6 >= next_time:
                yield number, timestamp, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                next_time = (math.floor((timestamp + 1e-6) / seconds) + 1) * seconds
            number += 1
    finally:
        cap.release()


def rank(embeddings, frames, query, k=5, gap=2.0):
    if k < 1 or not math.isfinite(gap) or gap < 0:
        raise ValueError("k must be positive; gap must be finite and nonnegative")
    scores = embeddings @ normalize(query).reshape(-1)
    results = []
    for i in np.argsort(-scores, kind="stable"):
        frame = frames[int(i)]
        if any(r["video"] == frame["video"] and abs(r["seconds"] - frame["seconds"]) < gap for r in results):
            continue
        results.append({**frame, "score": float(scores[i])})
        if len(results) == k:
            break
    return results


def load_index(path):
    with np.load(path, allow_pickle=False) as stored:
        embeddings = normalize(stored["embeddings"])
        metadata = json.loads(str(stored["metadata"].item()))
    if metadata["schema"] != 1 or len(embeddings) != len(metadata["frames"]) or not len(embeddings):
        raise ValueError("Invalid or empty index")
    return embeddings, metadata


def build(args):
    if args.batch_size < 1 or not math.isfinite(args.interval) or args.interval <= 0:
        raise ValueError("Batch size and sampling interval must be positive")
    paths = [Path(p).resolve(strict=True) for p in args.videos]
    if len({p.name for p in paths}) != len(paths):
        raise ValueError("Each video must have a unique filename")
    output = Path(args.index)
    if output.exists():
        raise ValueError("Index already exists; choose a new --index path")
    started = time.perf_counter()
    encoder = Encoder(device=args.device)
    model_ready = time.perf_counter()
    frames, vectors, batch = [], [], []
    for path in paths:
        count = 0
        for number, seconds, rgb in sample_frames(path, args.interval):
            frames.append({"video": path.name, "frame": number, "seconds": seconds})
            batch.append(rgb)
            count += 1
            if len(batch) == args.batch_size:
                vectors.append(encoder.encode(images=batch))
                batch.clear()
        if not count:
            raise ValueError(f"No frames decoded: {path}")
        print(f"Sampled {count} frames from {path.name}", flush=True)
    if batch:
        vectors.append(encoder.encode(images=batch))
    matrix = np.concatenate(vectors)
    metadata = {"schema": 1, "model": MODEL, "revision": encoder.revision,
                "device": encoder.device, "interval_seconds": args.interval,
                "frames": frames, "index_seconds": time.perf_counter() - started}
    metadata["model_load_seconds"] = model_ready - started
    metadata["decode_and_encode_seconds"] = time.perf_counter() - model_ready
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, embeddings=matrix, metadata=json.dumps(metadata))
    os.replace(temporary, output)
    print(json.dumps({"index": str(output), "frames": len(frames),
                      "seconds": metadata["index_seconds"], "device": encoder.device}, indent=2))


def search(args):
    started = time.perf_counter()
    embeddings, metadata = load_index(args.index)
    encoder = Encoder(metadata["model"], metadata["revision"], args.device)
    if not args.query.strip():
        raise ValueError("Query cannot be empty")
    warm_start = time.perf_counter()
    query = encoder.encode(texts=[args.query])[0]
    results = rank(embeddings, metadata["frames"], query, args.k, args.gap)
    result = {"query": args.query, "results": results,
              "encode_and_rank_seconds": time.perf_counter() - warm_start,
              "total_seconds": time.perf_counter() - started}
    print(json.dumps(result, indent=2))
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    index = sub.add_parser("index", help="Create a CLIP index from local videos")
    index.add_argument("videos", nargs="+")
    index.add_argument("--index", default="artifacts/index.npz")
    index.add_argument("--interval", type=float, default=1.0)
    index.add_argument("--batch-size", type=int, default=16)
    index.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    index.set_defaults(func=build)
    query = sub.add_parser("search", help="Retrieve timestamped moments")
    query.add_argument("query")
    query.add_argument("--index", default="artifacts/index.npz")
    query.add_argument("--k", type=int, default=5)
    query.add_argument("--gap", type=float, default=2.0, help="Suppress nearby results in the same video")
    query.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    query.add_argument("--output")
    query.set_defaults(func=search)
    args = parser.parse_args()
    try:
        args.func(args)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
