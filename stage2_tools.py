"""Preparation and evidence comparison helpers. Run manually; see STAGE2.md."""
import argparse
import json
import os
from pathlib import Path
import shutil
import textwrap

import cv2
from PIL import Image, ImageDraw

from baseline_main import write_json


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def prepare(args):
    target = Path(args.out)
    target.mkdir(parents=True, exist_ok=True)
    queries, seen = [], set()
    for packet in args.packets:
        packet = Path(packet)
        for source in sorted((packet / "videos").glob("*.mp4")):
            dest = target / source.name
            if dest.exists():
                if not os.path.samefile(source, dest):
                    raise ValueError(f"Conflicting video filename: {dest}")
            else:
                # Same-volume hard links avoid duplicating the original video bytes.
                try:
                    os.link(source, dest)
                except OSError as error:
                    raise ValueError("Use an output directory on the packets' drive for hard links") from error
        for query in read_json(packet / "queries.json"):
            if query["id"] in seen:
                raise ValueError(f"Duplicate query ID: {query['id']}")
            seen.add(query["id"])
            queries.append(query)
    write_json(args.queries_out, queries)
    print(f"Prepared {len(queries)} queries; videos are hard linked in {target}")


def compare(args):
    before = read_json(Path(args.before).with_suffix(".diagnostics.json"))
    after = read_json(Path(args.after).with_suffix(".diagnostics.json"))
    by_id = {q["id"]: q for q in after}
    if len(before) != len(after) or {q["id"] for q in before} != set(by_id):
        raise ValueError("Before and after must contain the same query IDs")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lines = ["# Stage 2 paired evidence comparison", "",
             "Generated scores and ranked frames only. Human relevance judgments are still required.", "",
             "Both columns use the same query, archive, sampling interval and CLIP weights.", ""]
    for qi, old in enumerate(before):
        new = by_id[old["id"]]
        if old["text"] != new["text"]:
            raise ValueError("Query text changed between conditions")
        # Compare the union of top-three candidates at identical original frame IDs.
        score_map = {(f["video"], f["frame"]): f for f in new["frame_scores"]}
        union = {}
        for frame in old["top5"][:3] + new["top5"][:3]:
            key = (frame["video"], frame["frame"])
            if key not in score_map:
                raise ValueError("Frame sets differ; rebuild both indexes with the same sampling")
            union[key] = score_map[key]
        for frame in old["top5"]:
            score = score_map[(frame["video"], frame["frame"])]["global_score"]
            if abs(score - frame["score"]) > 0.002:
                raise ValueError("Global scores differ; verify baseline weights, preprocessing and inputs")
        sheet = Image.new("RGB", (1440, 1380), "#18202b")
        draw = ImageDraw.Draw(sheet)
        for col, condition in enumerate((old, new)):
            for row, frame in enumerate(condition["top5"][:3]):
                cap = cv2.VideoCapture(str(Path(args.videos) / frame["video"]))
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame["frame"])
                ok, bgr = cap.read()
                cap.release()
                if not ok:
                    raise ValueError(f"Cannot decode evidence: {frame}")
                image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                image.thumbnail((720, 390))
                x, y = col * 720, row * 460
                sheet.paste(image, (x + (720 - image.width) // 2, y))
                label = f'{"BEFORE" if col == 0 else "AFTER"} #{row + 1} | {frame["video"]} {frame["seconds"]:.3f}s | {frame["score"]:.4f}'
                draw.text((x + 8, y + 394), label, fill="white", font_size=18)
                draw.text((x + 8, y + 420), str(old["id"]), fill="white", font_size=18)
        filename = f"query_{qi + 1:02d}.jpg"
        sheet.save(out / filename)
        lines += [f'## {old["id"]}', "", old["text"], "", f'![Before and after top three]({filename})', "",
                  "| Same original frame | Baseline cosine | Improved fused score |",
                  "|---|---:|---:|"]
        for frame in union.values():
            lines.append(f'| {frame["video"]} / frame {frame["frame"]} / {frame["seconds"]:.3f}s | {frame["global_score"]:.5f} | {frame["score"]:.5f} |')
        lines += ["", "Manual judgment: **PENDING**. Record visible evidence, relevance, and any regression.", ""]
    for label, location in (("Baseline", args.before_index), ("Improved", args.after_index)):
        metrics = read_json(Path(location) / "metrics.json")
        shutil.copyfile(Path(location) / "metrics.json", out / f"{label.lower()}_index_metrics.json")
        lines += [f"## {label} indexing cost", "", "```json", json.dumps(metrics, indent=2), "```", ""]
    for label, location in (("Baseline", args.before), ("Improved", args.after)):
        metrics = read_json(Path(location).with_suffix(".metrics.json"))
        lines += [f"## {label} query cost", "", "```json", json.dumps(metrics, indent=2), "```", ""]
    (out / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote paired evidence to {out}; inspect it before claiming improvements")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--packets", nargs="+", default=["AI2SEE_Stage_1", "AI2SEE_Stage_2"])
    prep.add_argument("--out", default="data/stage2/videos")
    prep.add_argument("--queries-out", default="stage2/queries_all.json")
    prep.set_defaults(func=prepare)
    report = sub.add_parser("compare")
    report.add_argument("--videos", required=True)
    report.add_argument("--before", required=True)
    report.add_argument("--after", required=True)
    report.add_argument("--before-index", required=True)
    report.add_argument("--after-index", required=True)
    report.add_argument("--out", default="stage2/comparison")
    report.set_defaults(func=compare)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
