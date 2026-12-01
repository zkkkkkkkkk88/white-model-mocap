"""Mark two actors' full-body rectangles at selected frames with the capture Python."""

import argparse
import hashlib
import json
from pathlib import Path


def collect(source, frames, identities):
    import cv2

    video = cv2.VideoCapture(str(source))
    if not video.isOpened():
        raise ValueError(f"Cannot open video: {source}")
    subjects = [{"identity": name, "keys": []} for name in identities]
    try:
        numerator = video.get(cv2.CAP_PROP_SAR_NUM)
        denominator = video.get(cv2.CAP_PROP_SAR_DEN)
        sar = numerator / denominator if numerator > 0 and denominator > 0 else 1.0
        for frame in frames:
            if not video.set(cv2.CAP_PROP_POS_FRAMES, frame):
                raise ValueError(f"Cannot seek to frame {frame}")
            ok, pixels = video.read()
            if not ok:
                raise ValueError(f"Cannot decode frame {frame}")
            height, width = pixels.shape[:2]
            scale = min(1, 1080 / (width * sar), 700 / height)
            width, height = max(1, round(width * sar * scale)), max(1, round(height * scale))
            display = cv2.resize(pixels, (width, height))
            for index, subject in enumerate(subjects, 1):
                window = f"Actor {index} - {subject['identity']} - frame {frame} - Enter to accept, C to cancel"
                x, y, w, h = cv2.selectROI(window, display, showCrosshair=True)
                cv2.destroyWindow(window)
                if not w or not h:
                    raise ValueError("Annotation cancelled")
                box = [x / width, y / height, (x + w) / width, (y + h) / height]
                subject["keys"].append({"frame": frame, "box": box})
    finally:
        video.release()
        cv2.destroyAllWindows()
    with source.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"schema_version": 1, "source_sha256": digest, "subjects": subjects}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--frames", required=True, help="Increasing comma-separated source frames, starting from zero")
    parser.add_argument("--identities", nargs=2, required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        frames = [int(value) for value in args.frames.split(",")]
    except ValueError:
        parser.error("--frames expects comma-separated integers")
    if frames[0] < 0 or frames != sorted(set(frames)):
        parser.error("Frame numbers must be nonnegative and strictly increasing")
    if any(not name.strip() or name != name.strip() for name in args.identities) or len(set(args.identities)) != 2:
        parser.error("Provide two distinct, nonempty actor IDs")
    if args.output.exists():
        parser.error(f"Output exists: {args.output}")
    guide = collect(args.source, frames, args.identities)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(guide, output, ensure_ascii=False, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
