"""Render retrieved evidence without changing any search results."""
import argparse
import json
from pathlib import Path
import textwrap

import cv2
from PIL import Image, ImageDraw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", required=True)
    parser.add_argument("--queries", required=True)
    parser.add_argument("--answers", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    queries = {q["id"]: q["text"] for q in json.loads(Path(args.queries).read_text())}
    answers = json.loads(Path(args.answers).read_text())
    width, height = 720, 480
    sheet = Image.new("RGB", (width * 2, height * ((len(answers) + 1) // 2)), "#18202b")
    draw = ImageDraw.Draw(sheet)
    for i, answer in enumerate(answers):
        video = next(p for p in Path(args.videos).iterdir() if p.stem == answer["video_id"])
        cap = cv2.VideoCapture(str(video))
        cap.set(cv2.CAP_PROP_POS_MSEC, answer["time_s"] * 1000)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            raise ValueError(f"Cannot extract {answer}")
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        image.thumbnail((width, 390))
        x, y = (i % 2) * width, (i // 2) * height
        sheet.paste(image, (x + (width - image.width) // 2, y))
        label = f'{answer["id"]} | {answer["video_id"]} | {answer["time_s"]:.3f}s | cosine {answer["score"]:.4f}'
        draw.text((x + 12, y + 395), label, fill="white", font_size=20)
        draw.text((x + 12, y + 425), "\n".join(textwrap.wrap(queries[answer["id"]], 66)), fill="white", font_size=17)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out)


if __name__ == "__main__":
    main()
