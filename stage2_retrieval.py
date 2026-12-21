"""Proposed Stage 2 improvement. Written but not executed or validated yet."""
import json
import math
import os
from pathlib import Path
import time

import cv2
import numpy as np

from baseline_main import write_json
from retrieval import Encoder, MODEL, normalize, sample_frames

# Same weights as the measured Stage 1 baseline; only image views/scoring change.
REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
LOCAL_WEIGHT = 0.4


def square_pad(rgb):
    """Keep every original pixel before CLIP's square center crop."""
    h, w = rgb.shape[:2]
    if min(h, w) < 1:
        raise ValueError("Cannot pad an empty image")
    side = max(h, w)
    canvas = np.full((side, side, 3), (123, 117, 104), dtype=np.uint8)
    x, y = (side - w) // 2, (side - h) // 2
    canvas[y:y + h, x:x + w] = rgb
    return canvas


def image_views(rgb):
    """Original global view, padded global view, and four overlapping 60% tiles."""
    h, w = rgb.shape[:2]
    if min(h, w) < 2:
        raise ValueError("Frame dimensions must be at least 2 pixels")
    yield "global", [0, 0, w, h], rgb
    yield "padded_global", [0, 0, w, h], square_pad(rgb)
    cw, ch = math.ceil(w * .6), math.ceil(h * .6)
    for row, y in enumerate((0, h - ch)):
        for col, x in enumerate((0, w - cw)):
            box = [x, y, x + cw, y + ch]
            yield f"tile_{row}_{col}", box, square_pad(rgb[y:y + ch, x:x + cw])


def fuse_scores(view_scores, local_weight=LOCAL_WEIGHT):
    """One score per original frame; column 0 is the unmodified baseline view."""
    scores = np.asarray(view_scores, dtype=np.float32)
    if scores.ndim != 2 or scores.shape[1] != 6 or not np.isfinite(scores).all():
        raise ValueError("Expected six finite view scores per frame")
    if not 0 <= local_weight <= 1:
        raise ValueError("Local weight must lie in [0, 1]")
    global_scores = scores[:, 0]
    local_scores = scores[:, 1:].max(axis=1)
    # Include global score as a fallback; crops cannot lower a frame's own score.
    best = np.maximum(global_scores, local_scores)
    return (1 - local_weight) * global_scores + local_weight * best


def select_results(scores, frames, global_scores, view_scores, k=5, gap=2.):
    results = []
    for i in np.argsort(-scores, kind="stable"):
        frame = frames[int(i)]
        if any(r["video"] == frame["video"] and abs(r["seconds"] - frame["seconds"]) < gap
               for r in results):
            continue
        results.append({**frame, "score": float(scores[i]),
                        "global_score": float(global_scores[i]),
                        "best_view": int(view_scores[i].argmax()),
                        "best_view_score": float(view_scores[i].max())})
        if len(results) == k:
            break
    return results


def build_multiscale(args):
    if args.batch_size < 1 or not math.isfinite(args.interval) or args.interval <= 0:
        raise ValueError("Batch size and sampling interval must be positive")
    folder = Path(args.videos)
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv", ".webm"})
    if not paths or len({p.stem for p in paths}) != len(paths):
        raise ValueError("Provide videos with unique filename stems")
    destination = Path(args.out) / "frames.npz"
    if destination.exists():
        raise ValueError("Index already exists; choose a new --out directory")
    start = time.perf_counter()
    encoder = Encoder(revision=REVISION, device=args.device)
    ready = time.perf_counter()
    frames, batches, pending = [], [], []
    per_video = {}
    for path in paths:
        count = 0
        for number, seconds, rgb in sample_frames(path, args.interval):
            views = list(image_views(rgb))
            frames.append({"video": path.name, "frame": number, "seconds": seconds,
                           "views": [{"name": name, "box_xyxy": box} for name, box, _ in views]})
            for _, _, image in views:
                pending.append(image)
                if len(pending) == args.batch_size:
                    batches.append(encoder.encode(images=pending))
                    pending.clear()
            count += 1
        if not count:
            raise ValueError(f"No frames decoded: {path}")
        per_video[path.stem] = count
        print(f"Sampled {count} frames / {count * 6} views from {path.name}", flush=True)
    if pending:
        batches.append(encoder.encode(images=pending))
    embeddings = np.concatenate(batches).reshape(len(frames), 6, -1)
    metadata = {"schema": 2, "method": "multiscale", "model": MODEL,
                "revision": encoder.revision, "device": encoder.device,
                "interval_seconds": args.interval, "local_weight": LOCAL_WEIGHT,
                "frames": frames, "views_per_frame": 6}
    decode_encode = time.perf_counter() - ready
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".npz.tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, embeddings=embeddings, metadata=json.dumps(metadata))
    os.replace(temporary, destination)
    write_json(destination.parent / "metrics.json", {
        **{k: v for k, v in metadata.items() if k != "frames"},
        "sampled_frames": len(frames), "frames_per_video": per_video,
        "image_views_encoded": len(frames) * 6,
        "embedding_array_bytes": int(embeddings.nbytes),
        "index_bytes": destination.stat().st_size,
        "model_load_seconds": ready - start, "decode_and_encode_seconds": decode_encode,
        "total_index_seconds": time.perf_counter() - start,
        "memory_note": "embedding_array_bytes excludes image batches, metadata, weights and temporary copies; not peak RSS"})


def search_multiscale(args):
    queries = json.loads(Path(args.queries).read_text(encoding="utf-8-sig"))
    if not isinstance(queries, list) or any(not isinstance(q, dict) or "id" not in q or
            not isinstance(q.get("text"), str) or not q["text"].strip() for q in queries):
        raise ValueError("Queries must be an array with id and nonempty text")
    if not queries:
        write_json(args.out, [])
        return
    with np.load(Path(args.index) / "frames.npz", allow_pickle=False) as stored:
        embeddings = normalize(stored["embeddings"])
        metadata = json.loads(str(stored["metadata"].item()))
    if metadata.get("schema") != 2 or embeddings.ndim != 3 or embeddings.shape[:2] != (len(metadata["frames"]), 6):
        raise ValueError("Invalid multiscale index")
    frames = metadata["frames"]
    if not frames:
        raise ValueError("Empty index")
    encoder = Encoder(metadata["model"], metadata["revision"], args.device)
    encoder.encode(texts=["a video frame"])
    answers, diagnostics, times = [], [], []
    for query in queries:
        start = time.perf_counter()
        vector = encoder.encode(texts=[query["text"]])[0]
        view_scores = embeddings @ vector
        scores = fuse_scores(view_scores, metadata["local_weight"])
        top = select_results(scores, frames, view_scores[:, 0], view_scores)
        times.append(time.perf_counter() - start)
        best = top[0]
        answers.append({"id": query["id"], "status": "FOUND", "video_id": Path(best["video"]).stem,
                        "time_s": best["seconds"], "score": best["score"]})
        # Keep every frame's two scores so before/after can compare identical evidence.
        diagnostics.append({"id": query["id"], "text": query["text"], "top5": top,
            "frame_scores": [{"video": f["video"], "frame": f["frame"], "seconds": f["seconds"],
                              "global_score": float(view_scores[i, 0]), "score": float(scores[i])}
                             for i, f in enumerate(frames)]})
    write_json(args.out, answers)
    write_json(Path(args.out).with_suffix(".diagnostics.json"), diagnostics)
    write_json(Path(args.out).with_suffix(".metrics.json"), {
        "model": metadata["model"], "revision": metadata["revision"], "device": encoder.device,
        "method": metadata["method"], "local_weight": metadata["local_weight"],
        "query_count": len(queries), "warm_query_seconds": times,
        "warm_query_median_seconds": float(np.median(times)),
        "warm_query_p95_seconds": float(np.percentile(times, 95)),
        "timing_scope": "warm text encoding, all-view scoring, fusion and ranking; excludes load and serialization"})
    print(f"Wrote {len(answers)} answers to {args.out}")
