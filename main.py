"""Assessment interface. See README.md for reproducible commands."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from retrieval import Encoder, build, load_index, rank


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def index(args):
    if getattr(args, "method", "multiscale") == "multiscale":
        from stage2_retrieval import build_multiscale
        return build_multiscale(args)
    directory = Path(args.videos)
    if not directory.is_dir():
        raise ValueError(f"Video directory does not exist: {directory}")
    videos = sorted(p for p in directory.iterdir() if p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv", ".webm"})
    if not videos:
        raise ValueError("Video directory contains no supported files")
    if len({p.stem for p in videos}) != len(videos):
        raise ValueError("Video IDs (filename stems) must be unique")
    started = time.perf_counter()
    destination = Path(args.out) / "frames.npz"
    build(argparse.Namespace(videos=videos, index=str(destination), interval=args.interval,
                             batch_size=args.batch_size, device=args.device))
    _, metadata = load_index(destination)
    report = {key: value for key, value in metadata.items() if key != "frames"}
    report.update(frames_processed=len(metadata["frames"]),
                  frames_per_video={p.stem: sum(f["video"] == p.name for f in metadata["frames"]) for p in videos},
                  index_bytes=destination.stat().st_size,
                  total_index_seconds=time.perf_counter() - started)
    write_json(Path(args.out) / "metrics.json", report)


def search(args):
    with np.load(Path(args.index) / "frames.npz", allow_pickle=False) as stored:
        schema = json.loads(str(stored["metadata"].item())).get("schema")
    if schema == 2:
        from stage2_retrieval import search_multiscale
        return search_multiscale(args)
    queries = json.loads(Path(args.queries).read_text(encoding="utf-8-sig"))
    if not isinstance(queries, list) or any(not isinstance(q, dict) or "id" not in q or
            not isinstance(q.get("text"), str) or not q["text"].strip() for q in queries):
        raise ValueError("Queries must be an array of objects with id and nonempty text")
    if not queries:
        write_json(args.out, [])
        return
    matrix, metadata = load_index(Path(args.index) / "frames.npz")
    encoder = Encoder(metadata["model"], metadata["revision"], args.device)
    # Warm the exact inference path before timing individual queries.
    encoder.encode(texts=["a video frame"])
    answers, diagnostics, latencies = [], [], []
    for query in queries:
        started = time.perf_counter()
        embedding = encoder.encode(texts=[query["text"]])[0]
        results = rank(matrix, metadata["frames"], embedding, k=5, gap=2.0)
        latencies.append(time.perf_counter() - started)
        best = results[0]
        answers.append({"id": query["id"], "status": "FOUND", "video_id": Path(best["video"]).stem,
                        "time_s": best["seconds"], "score": best["score"]})
        diagnostics.append({"id": query["id"], "text": query["text"], "top5": results})
    write_json(args.out, answers)
    write_json(Path(args.out).with_suffix(".metrics.json"), {
        "device": encoder.device, "query_count": len(queries), "model": metadata["model"],
        "revision": metadata["revision"], "warm_query_seconds": latencies,
        "warm_query_median_seconds": float(np.median(latencies)),
        "warm_query_p95_seconds": float(np.percentile(latencies, 95)),
        "timing_scope": "text processing, encoding, GPU synchronization through CPU copy, exact ranking; excludes model/index load and JSON I/O"})
    write_json(Path(args.out).with_suffix(".diagnostics.json"), diagnostics)
    print(f"Wrote {len(answers)} answers to {args.out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    build_parser = commands.add_parser("index")
    build_parser.add_argument("--videos", required=True)
    build_parser.add_argument("--out", required=True)
    build_parser.add_argument("--interval", type=float, default=.5)
    build_parser.add_argument("--batch-size", type=int, default=16)
    build_parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    build_parser.add_argument("--method", choices=["baseline", "multiscale"], default="multiscale")
    build_parser.set_defaults(func=index)
    search_parser = commands.add_parser("search")
    search_parser.add_argument("--index", required=True)
    search_parser.add_argument("--queries", required=True)
    search_parser.add_argument("--out", required=True)
    search_parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    search_parser.add_argument("--no-rejection", action="store_true", help="Reproduce Stage 2")
    search_parser.add_argument("--legacy", action="store_true", help="Reproduce Stage 3 search")
    search_parser.set_defaults(func=search)
    args = parser.parse_args()
    if args.func == search and not args.legacy and not args.no_rejection:
        from temporal import search as temporal_search
        return temporal_search(args)
    try:
        args.func(args)
        if args.func == search and not args.no_rejection:
            from rejection import reject_answers
            config = json.loads((Path(__file__).parent / "stage3/rejection_config.json").read_text())
            answers = json.loads(Path(args.out).read_text())
            write_json(args.out, reject_answers(answers, config["threshold"]))
    except (ValueError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
