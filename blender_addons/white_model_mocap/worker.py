"""Run single-camera pose detection in an isolated local Python process."""

import argparse
from contextlib import ExitStack
from fractions import Fraction
from itertools import groupby
import json
from pathlib import Path
import sys


def picture_aperture(frames, np):
    """Find persistent paired black borders without treating a dark shot as a crop."""
    if len(frames) < 3:
        return [0.0, 0.0, 1.0, 1.0]
    visible = np.maximum.reduce(frames) > 24

    def edges(activity):
        lit = np.flatnonzero(activity > 0.055)
        if not len(lit):
            return 0.0, 1.0
        size = len(activity)
        start, end = float(lit[0] / size), float((lit[-1] + 1) / size)
        if 0.025 < min(start, 1 - end) and max(start, 1 - end) < 0.28 and abs(start + end - 1) < 0.045:
            return start, end
        return 0.0, 1.0

    left, right = edges(visible.mean(axis=0))
    top, bottom = edges(visible.mean(axis=1))
    return [left, top, right, bottom]


def lower_body_mostly_hidden(samples):
    visible = sum(
        row is not None and all(row[i][5] >= 0.64 and 0 <= row[i][3] <= 1 and 0 <= row[i][4] <= 1
                                for i in (23, 24, 25, 26, 27, 28))
        for row in samples
    )
    return visible < 0.7 * len(samples)


def pose_samples(result):
    return [
        [[xyz.x, xyz.y, xyz.z, uv.x, uv.y, min(uv.visibility, uv.presence)]
         for xyz, uv in zip(world, picture, strict=True)]
        for world, picture in zip(result.pose_world_landmarks, result.pose_landmarks, strict=True)
    ]


def capture_track(metadata, samples, subject, wrist_guard, request, rate):
    result = dict(metadata, samples=samples)
    if wrist_guard is not None:
        result["wrist_reacquisition_rejections"] = wrist_guard.report()
    if subject is not None:
        result["subject_tracking"] = subject.report()
    if request.get("track_image_motion") or (request.get("gait_mode") == "auto" and lower_body_mostly_hidden(samples)):
        from image_motion import track_torso_motion

        result["image_torso_motion"] = track_torso_motion(metadata["source"], samples, metadata["source_range"][0], rate,
                                                         display_size=metadata.get("analysis_size"))
    return result


def capture(request):
    if request["packages"]:
        sys.path.insert(0, request["packages"])
    sys.path.insert(0, str(Path(request["toolkit"]) / "scripts"))
    # Isolated Python excludes the directory of the worker script.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import cv2
    import mediapipe as mp
    import numpy as np
    from mediapipe.tasks.python import BaseOptions, vision
    from capture_geometry import detector_size
    from video_ops import probe

    source = request["source"]
    info = probe(source)
    width, height = detector_size(info)
    first, last = request["first"], request["last"]
    if not 0 <= first < last < info["frame_count"]:
        raise ValueError(f"源帧范围须包含至少两帧，且位于 0–{info['frame_count'] - 1} 内")
    rate = Fraction(info["video"]["avg_frame_rate"])
    coded_size = (info["video"]["width"], info["video"]["height"])
    subject = None
    dual = None
    independent = None
    regions = request.get("subject_regions")
    pair_mode = request.get("pair_mode", "independent")
    region_tracks = request.get("region_tracks")
    if region_tracks is not None and (regions is None or pair_mode != "independent"):
        raise ValueError("全身范围轨迹仅用于双人逐人动捕")
    if regions is not None:
        if request.get("subject_region") is not None:
            raise ValueError("请分别使用单人范围或双人范围")
        if pair_mode == "independent":
            from independent_capture import IndependentPair

            independent = IndependentPair(regions, width, height, rate, region_tracks, first, last)
        elif pair_mode == "shared":
            from subject_tracking import DualSubjectTracker

            dual = DualSubjectTracker(regions, width, height, rate)
        else:
            raise ValueError("双人捕捉模式须为 independent 或 shared")
    elif request.get("subject_region") is not None:
        from subject_tracking import SubjectTracker

        subject = SubjectTracker(request["subject_region"], width, height, rate)
    pair = independent or dual
    subjects = pair.tracks if pair is not None else (subject,)
    wrist_guards = [None] * len(subjects)
    if request.get("body_view", "auto") == "auto":
        from wrist_tracking import WristReacquisitionGuard

        wrist_guards = [WristReacquisitionGuard(rate) for _ in subjects]
    model = Path(request["model"]).read_bytes()

    def detector(mode, count):
        # Passing bytes also supports Windows model paths containing non-ASCII characters.
        return vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=model), running_mode=mode, num_poses=count,
        ))

    video = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
    if not video.isOpened():
        video.release()
        raise ValueError("OpenCV 无法打开源视频")

    tracks = [[] for _ in subjects]
    orientation = request.get("capture_orientation", "auto")
    region = request.get("subject_region")
    probing = False
    rotated = {}
    if subject is not None and request.get("body_view", "auto") == "auto":
        from orientation_seed import choose_orientation, should_probe_orientation
        from recumbent_detection import RecumbentDetector
        probing = orientation == "auto" and should_probe_orientation(region, width, height)
        directions = ("head_left", "head_right") if probing else (orientation,) if orientation != "auto" else ()
        rotated = {key: RecumbentDetector(region, width, height, rate, key) for key in directions}
    resolved = None if probing else orientation
    picture_samples = []
    sample_interval = max(1, (last - first + 1) // 16)
    lookup = None
    try:
        # Sequential decoding keeps source indices exact even when a shot starts on a non-keyframe.
        for index in range(first):
            if not video.grab():
                raise ValueError(f"无法读取源帧 {index}")
        with ExitStack() as detectors:
            if independent is None:
                detection_slots = 4 if dual is not None else 2 if subject is not None else 1
                solver = detectors.enter_context(detector(vision.RunningMode.VIDEO, detection_slots))
            else:
                # Each track has its own VIDEO tracker, timestamp sequence and ROI.
                private_solvers = [detectors.enter_context(detector(vision.RunningMode.VIDEO, 1)) for _ in subjects]

            def detect_person(actor, crop):
                rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                return pose_samples(private_solvers[actor].detect_for_video(image, timestamp_ms))

            crop_solver = None

            def detect_crop(crop):
                nonlocal crop_solver
                if crop_solver is None:
                    crop_solver = detectors.enter_context(detector(vision.RunningMode.IMAGE, 3))
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                return pose_samples(crop_solver.detect(image))

            recovery = None
            previous_ms = -1
            for index in range(first, last + 1):
                ok, frame = video.read()
                if not ok:
                    raise ValueError(f"无法解码源帧 {index}")
                if coded_size != (width, height):
                    frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
                if index == first:
                    reduced = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
                    gray = cv2.cvtColor(reduced, cv2.COLOR_BGR2GRAY)
                    median, upper = np.percentile(gray[9:81, 8:152], (50, 90))
                    if median < 42 and upper < 100:
                        # Keep a single transformation for the shot so the tracker
                        # sees no artificial exposure jumps. Rendering uses the source.
                        lookup = np.uint8(((np.arange(256) / 255.0) ** (1.0 / 2.2)) * 255.0)
                if (index - first) % sample_interval == 0:
                    reduced = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
                    picture_samples.append(cv2.cvtColor(reduced, cv2.COLOR_BGR2GRAY))
                timestamp_ms = max(previous_ms + 1, round((index - first) * 1000 / rate))
                previous_ms = timestamp_ms
                detection_frame = cv2.LUT(frame, lookup) if lookup is not None else frame
                candidates = []
                if independent is None and resolved not in rotated:
                    rgb = cv2.cvtColor(detection_frame, cv2.COLOR_BGR2RGB)
                    result = solver.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp_ms)
                    candidates = pose_samples(result)
                if independent is not None:
                    samples = independent.detect(detection_frame, index, detect_person)
                elif probing and resolved is None:
                    native = subject.select(candidates, detection_frame, index)
                    proposals = {key: tracker.detect(detection_frame, index, detect_crop) for key, tracker in rotated.items()}
                    resolved = choose_orientation(region, width, height, native.sample if native is not None else None, proposals)
                    if resolved in rotated:
                        samples = (proposals[resolved],)
                    else:
                        samples = (subject.finish_frame(native if resolved == "upright" else None, index),)
                        if resolved is None:
                            # A rejected proposal cannot establish the target's appearance.
                            rotated = {key: RecumbentDetector(region, width, height, rate, key) for key in rotated}
                elif resolved in rotated:
                    samples = (rotated[resolved].detect(detection_frame, index, detect_crop),)
                elif dual is not None:
                    samples = tuple(track.finish_frame(torso, index) for track, torso in
                                    zip(subjects, dual.select(candidates, detection_frame, index), strict=True))
                elif subject is None:
                    samples = (candidates[0] if candidates else None,)
                else:
                    selected = subject.select(candidates, detection_frame, index)
                    recovered = False
                    if selected is None:
                        masked = subject.suppressed_frame(detection_frame, candidates)
                        if masked is not None:
                            if recovery is None:
                                recovery = detectors.enter_context(detector(vision.RunningMode.VIDEO, 3))
                            masked_rgb = cv2.cvtColor(masked, cv2.COLOR_BGR2RGB)
                            found = recovery.detect_for_video(
                                mp.Image(image_format=mp.ImageFormat.SRGB, data=masked_rgb), timestamp_ms,
                            )
                            selected = subject.select(pose_samples(found), detection_frame, index)
                            recovered = selected is not None
                    samples = (subject.finish_frame(selected, index, recovered=recovered),)
                for track, wrist_guard, sample in zip(tracks, wrist_guards, samples, strict=True):
                    if wrist_guard is not None:
                        sample = wrist_guard.filter(detection_frame, sample, index)
                    track.append(sample)
    finally:
        video.release()
    metadata = {
        "source": source, "fps": str(rate), "source_frame_count": info["frame_count"],
        "source_size": list(coded_size), "analysis_size": [width, height],
        "sample_aspect_ratio": info["video"].get("sample_aspect_ratio", "1:1"),
        "source_range": [first, last], "source_aperture": picture_aperture(picture_samples, np),
        "model": Path(request["model"]).name,
        "detector_preprocess": "gamma_2_2" if lookup is not None else "none",
        "mediapipe_version": mp.__version__,
    }
    if pair is not None:
        metadata["pair_mode"] = pair_mode
    captures = [capture_track(metadata, samples, track, wrist_guard, request, rate)
                for samples, track, wrist_guard in zip(tracks, subjects, wrist_guards, strict=True)]
    if rotated:
        capture_result = captures[0]
        capture_result["orientation_search"] = {"requested": orientation, "selected": resolved}
        if resolved in rotated or resolved is None:
            observed = [row is not None for row in tracks[0]]
            intervals = []
            for matched, group in groupby(enumerate(observed, first), lambda item: item[1]):
                indices = [index for index, _ in group]
                intervals.append({"source_range": [indices[0], indices[-1]], "status": "matched" if matched else "lost"})
            capture_result["subject_tracking"] = {"region": list(region), "matched_frames": sum(observed),
                "lost_frames": len(observed)-sum(observed), "masked_recovery_frames": 0, "ranges": intervals}
            if resolved in rotated:
                capture_result["subject_tracking"]["landmark_review_ranges"] = rotated[resolved].report().get(
                    "landmark_review_ranges", [])
    return dict(metadata, subjects=captures) if pair is not None else captures[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    request = json.loads(args.request.read_text(encoding="utf-8"))
    args.result.write_text(json.dumps(capture(request), allow_nan=False), encoding="utf-8")
