from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from src.app import __version__
from src.app.classifier import FrozenClassifier, MODEL_IDS
from src.app.crop import mirror_bbox, square_crop
from src.app.landmark_classifier import LANDMARK_MODEL_ID, LandmarkClassifier
from src.app.fps import RollingMeter
from src.app.hand_detector import HandDetector
from src.app.smoothing import ProbabilitySmoother
from src.app.quiz import LETTERS, QuizSession, hint_for, validate_letters

PAD_MIN = 0.0
PAD_MAX = 1.5
PAD_STEP = 0.05
DEFAULT_PAD = 0.25


def resolve_flip(mode, handedness):
    if mode == "on":
        return True
    if mode == "off":
        return False
    if mode != "auto":
        raise ValueError("flip mode must be auto, on, or off")
    return getattr(handedness, "category_name", handedness) == "Left"


def _flip_label(mode, effective):
    return f"auto({'on' if effective else 'off'})" if mode == "auto" else mode


def top_k(probabilities, class_names, k=3):
    """Return the highest probability entries as JSON-friendly rows."""
    values = np.asarray(probabilities, dtype=np.float64)
    if values.ndim != 1 or values.size != len(class_names):
        raise ValueError("probabilities and class_names must be matching vectors")
    if not np.isfinite(values).all():
        raise ValueError("probabilities must be finite")
    if k < 0:
        raise ValueError("k must be non-negative")
    indexes = np.argsort(values)[::-1][:k]
    return [{"class_name": str(class_names[i]), "probability": float(values[i])} for i in indexes]


AMBIGUOUS_MARGIN = 0.20


def _label_with_runner_up(probabilities, class_names, index, margin=AMBIGUOUS_MARGIN):
    """Name the top class, plus the runner-up when it is within `margin` of it, so look-alike signs show both."""
    values = np.asarray(probabilities, dtype=np.float64)
    runner_up = int(np.argsort(values)[::-1][1])
    if values[index] - values[runner_up] < margin:
        return f"{class_names[index]} / {class_names[runner_up]}"
    return class_names[index]


def adjust_pad(pad, delta):
    """Apply a pad adjustment and clamp it to the interactive range."""
    return round(min(PAD_MAX, max(PAD_MIN, float(pad) + float(delta))), 2)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Real-time webcam inference with frozen ASL classifiers.")
    parser.add_argument("--model", required=True, choices=(*MODEL_IDS, LANDMARK_MODEL_ID))
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--source", help="Offline video or image input instead of a camera")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threshold", type=float, default=0.60)
    parser.add_argument("--smooth", type=int, default=5)
    parser.add_argument("--pad", type=float, default=DEFAULT_PAD)
    parser.add_argument("--mirror", action="store_true", help="Mirror display preview only")
    parser.add_argument("--flip-input", nargs="?", const="on", choices=("auto", "on", "off"), default="auto",
                        help="Crop flip mode (default: auto; bare flag means on)")
    parser.add_argument("--mode", choices=("free", "quiz"), default="free")
    parser.add_argument("--quiz-letters", default=",".join(LETTERS))
    parser.add_argument("--quiz-count", type=int, default=10)
    parser.add_argument("--quiz-seed", type=int)
    parser.add_argument("--quiz-time", type=float, default=8.0)
    parser.add_argument("--quiz-hold", type=float, default=0.8)
    parser.add_argument("--quiz-threshold", type=float, default=0.60)
    parser.add_argument("--quiz-difficulty", choices=("normal", "lenient"), default="normal")
    parser.add_argument("--quiz-lenient-min", type=float, default=0.30)
    parser.add_argument("--quiz-result-seconds", type=float, default=1.5)
    debug_group = parser.add_mutually_exclusive_group()
    debug_group.add_argument("--debug", dest="debug", action="store_true", help="Show the model input window")
    debug_group.add_argument("--no-debug", dest="debug", action="store_false", help="Disable the model input window")
    parser.set_defaults(debug=None)
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--max-frames", type=int)
    args = parser.parse_args(argv)
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be >= 1")
    if args.smooth < 1 or args.pad < 0 or not 0 <= args.threshold <= 1:
        parser.error("--smooth must be >= 1, --pad >= 0, and --threshold in [0,1]")
    if args.quiz_count < 1 or min(args.quiz_time, args.quiz_hold, args.quiz_result_seconds) <= 0:
        parser.error("quiz count, time, hold, and result duration must be positive")
    if not 0 <= args.quiz_threshold <= 1 or not 0 <= args.quiz_lenient_min <= 1:
        parser.error("quiz thresholds must be in [0,1]")
    if args.debug is None:
        args.debug = not args.no_display
    return args


def _open_input(args):
    if args.source:
        path = Path(args.source)
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is not None:
            return None, image
        capture = cv2.VideoCapture(str(path))
        return capture, None
    if sys.platform == "win32":
        capture = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    else:
        capture = cv2.VideoCapture(args.camera)
    return capture, None


def _summary(frames, hands, frame_durations, stages, pad=DEFAULT_PAD, flip_input=False):
    fps_values = [1.0 / duration for duration in frame_durations if duration > 0]
    return {
        "frames_processed": frames,
        "frames_with_hand": hands,
        "pad": float(pad),
        "flip_input": flip_input,
        "mean_pipeline_fps": statistics.mean(fps_values) if fps_values else 0.0,
        "median_pipeline_fps": statistics.median(fps_values) if fps_values else 0.0,
        "per_stage_ms": {name: (statistics.mean(values) if values else 0.0) for name, values in stages.items()},
    }


def _handedness_json(handedness):
    if handedness is None:
        return None
    return {"category_name": handedness.category_name, "score": float(handedness.score)}


def _quiz_log_path(session_started):
    root = Path(os.environ.get("ASL_APP_CAPTURES_DIR", Path(__file__).resolve().parents[2] / "captures"))
    return root / "quiz" / (session_started.strftime("%Y%m%d_%H%M%S") + ".jsonl")


def _append_quiz_result(log_path, row, classifier, args):
    payload = {**row, "model_id": classifier.model_id, "criterion": args.quiz_difficulty,
               "threshold": args.quiz_threshold, "hold": args.quiz_hold,
               "time_limit": args.quiz_time}
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload) + "\n")
    except OSError as exc:
        print(f"Warning: quiz log write failed: {exc}", file=sys.stderr)


def _save_snapshot(frame, crop_rgb, classifier, pad, flip_input, handedness, bbox, smoothed, raw_probabilities):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    directory = Path(__file__).resolve().parents[2] / "captures" / timestamp
    directory.mkdir(parents=True, exist_ok=False)
    if not cv2.imwrite(str(directory / "frame.jpg"), frame):
        raise OSError(f"Could not save frame to {directory / 'frame.jpg'}")
    crop_bgr = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(directory / "crop.png"), crop_bgr):
        raise OSError(f"Could not save model-input crop to {directory / 'crop.png'}")
    info = {
        "model_id": classifier.model_id,
        "pad": float(pad),
        "flip_input": bool(flip_input),
        "handedness": _handedness_json(handedness),
        "bbox": list(map(int, bbox)) if bbox is not None else None,
        "top3_smoothed": top_k(smoothed, classifier.class_names, 3) if smoothed is not None else [],
        "top3_raw": top_k(raw_probabilities, classifier.class_names, 3) if raw_probabilities is not None else [],
        "app_version": __version__,
    }
    (directory / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return directory


def main(argv=None):
    args = parse_args(argv)
    cap = None
    detector = None
    try:
        cap, still_image = _open_input(args)
        if still_image is None and (cap is None or not cap.isOpened()):
            print("Unable to open camera or input source.", file=sys.stderr)
            return 2
        classifier = LandmarkClassifier() if args.model == LANDMARK_MODEL_ID else FrozenClassifier(args.model, args.device)
        quiz = None
        question = None
        quiz_log_path = None
        result_until = None
        quiz_finished = False
        session_started = datetime.now()
        if args.mode == "quiz":
            letters = validate_letters(args.quiz_letters, classifier.class_names)
            quiz = QuizSession(letters, args.quiz_count, args.quiz_seed,
                               threshold=args.quiz_threshold, hold_seconds=args.quiz_hold,
                               time_limit=args.quiz_time, difficulty=args.quiz_difficulty,
                               lenient_min=args.quiz_lenient_min)
            question = quiz.question
            quiz_log_path = _quiz_log_path(session_started)
        detector = HandDetector()
        smoother = ProbabilitySmoother(args.smooth, args.threshold)
        meter = RollingMeter()
        frames = hands = 0
        frame_durations = []
        stages = {key: [] for key in ("capture", "detect", "crop", "classify", "draw")}
        previous_loop_start = None
        if not args.no_display:
            cv2.namedWindow("ASL webcam", cv2.WINDOW_NORMAL)
            if args.debug:
                cv2.namedWindow("Model input", cv2.WINDOW_NORMAL)
        while args.max_frames is None or frames < args.max_frames:
            loop_start = time.perf_counter()
            frame_dt = 0.0 if previous_loop_start is None else loop_start - previous_loop_start
            previous_loop_start = loop_start
            t = time.perf_counter()
            if still_image is not None:
                frame = still_image.copy()
            else:
                ok, frame = cap.read()
                if not ok:
                    break
            stages["capture"].append((time.perf_counter() - t) * 1000)
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            t = time.perf_counter()
            # Detect on the original, unmirrored camera frame; MediaPipe handedness
            # labels assume selfie mirroring, so Left here triggers crop correction.
            bbox = detector.detect(rgb)
            handedness = getattr(detector, "last_handedness", None)
            stages["detect"].append((time.perf_counter() - t) * 1000)
            status = "No hand"
            label_text = ""
            confidence_text = ""
            model_crop = None
            smoothed = None
            raw_probabilities = None
            effective_flip = resolve_flip(args.flip_input, handedness)
            if bbox is not None:
                t = time.perf_counter()
                try:
                    crop, _square_bounds = square_crop(rgb, bbox, args.pad)
                except ValueError:
                    bbox = None
                stages["crop"].append((time.perf_counter() - t) * 1000)
                if bbox is not None:
                    hands += 1
                    if effective_flip:
                        crop = np.ascontiguousarray(np.fliplr(crop))
                    model_crop = crop
                    t = time.perf_counter()
                    if args.model == LANDMARK_MODEL_ID:
                        prediction = classifier.predict_landmarks(
                            detector.last_landmarks, getattr(handedness, "category_name", None), w, h)
                    else:
                        prediction = classifier.predict(model_crop)
                    stages["classify"].append((time.perf_counter() - t) * 1000)
                    raw_probabilities = prediction.probabilities.numpy()
                    smoothed = smoother.update(raw_probabilities)
                    if args.mode == "quiz":
                        question.update(frame_dt, True,
                                         smoothed["probabilities"], classifier.class_names)
                    status = smoothed["status"]
                    if smoothed["label_visible"]:
                        label_text = _label_with_runner_up(smoothed["probabilities"], classifier.class_names, smoothed["index"])
                        confidence_text = f"{smoothed['confidence']:.1%}"
            if bbox is None:
                smoother.reset()
                if args.mode == "quiz":
                    question.update(frame_dt, False)
            if args.mode == "quiz" and question.state in ("CORRECT", "WRONG", "SKIPPED") and result_until is None:
                result_until = time.monotonic() + args.quiz_result_seconds
                row = quiz.record()
                if row is not None:
                    _append_quiz_result(quiz_log_path, row, classifier, args)
            preview = frame.copy()
            preview_bbox = bbox
            if args.mirror:
                preview = cv2.flip(preview, 1)
                if bbox is not None:
                    preview_bbox = mirror_bbox(bbox, w)
            if preview_bbox is not None:
                x1, y1, x2, y2 = preview_bbox
                cv2.rectangle(preview, (x1, y1), (x2, y2), (40, 220, 80), 2)
            handedness_text = (f"Handedness: {handedness.category_name} ({handedness.score:.2f})"
                               if handedness is not None else "Handedness: unavailable")
            t = time.perf_counter()
            fps = meter.fps or 0.0
            color = (40, 220, 80) if status == "Hand detected" else ((0, 180, 255) if status == "Uncertain" else (230, 230, 230))
            if args.mode == "free":
                cv2.putText(preview, f"Status: {status}", (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
                if label_text:
                    cv2.putText(preview, f"{label_text}  {confidence_text}", (16, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)
                cv2.putText(preview, handedness_text, (16, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            elif handedness is not None:
                cv2.putText(preview, handedness_text, (16, max(220, h - 104)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.45, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(preview, f"Model: {args.model}", (16, h - 48), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(preview, f"Pipeline FPS: {fps:.1f}", (16, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
            legend = f"f flip:{_flip_label(args.flip_input, effective_flip)}  [ ] pad:{args.pad:.2f}  d debug:{'ON' if args.debug else 'OFF'}"
            if args.mode == "free":
                legend += "  s save"
            else:
                remaining = max(0, int(args.quiz_time - question.elapsed + 0.999)) if question.state == "ASSESSING" else int(args.quiz_time + 0.999)
                cv2.putText(preview, f"Soal {quiz.index + 1}/{len(quiz.questions)}  Skor: {quiz.score}  Waktu: {remaining}s",
                            (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2, cv2.LINE_AA)
                cv2.putText(preview, f"Peragakan huruf: {question.target}", (16, 75), cv2.FONT_HERSHEY_SIMPLEX,
                            1.0, (255,255,255), 3, cv2.LINE_AA)
                cv2.ellipse(preview, (w - 55, 62), (32, 32), -90, 0, int(360 * question.progress),
                            (40,220,80), 5)
                if smoothed is not None:
                    probabilities = smoothed["probabilities"]
                    detected_index = int(np.argmax(probabilities))
                    detected = (f"Terdeteksi: {classifier.class_names[detected_index]} "
                                f"{probabilities[detected_index]:.2f}  p({question.target})="
                                f"{probabilities[classifier.class_names.index(question.target)]:.2f}")
                else:
                    detected = f"Terdeteksi: -  p({question.target})=0.00"
                cv2.putText(preview, detected, (16, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1, cv2.LINE_AA)
                if question.state == "WAITING_HAND":
                    cv2.putText(preview, "Tunjukkan tangan...", (16, 150), cv2.FONT_HERSHEY_SIMPLEX, .65, (255,255,255), 2, cv2.LINE_AA)
                elif question.state == "CORRECT":
                    cv2.putText(preview, "BENAR!", (16, 150), cv2.FONT_HERSHEY_SIMPLEX, .9, (0,220,0), 3, cv2.LINE_AA)
                elif question.state in ("WRONG", "SKIPPED"):
                    detected_as = question.most_detected or "?"
                    cv2.putText(preview, f"SALAH - terdeteksi sebagai {detected_as}", (16, 150), cv2.FONT_HERSHEY_SIMPLEX, .6, (0,0,255), 2, cv2.LINE_AA)
                    cv2.putText(preview, hint_for(question.target), (16, 180), cv2.FONT_HERSHEY_SIMPLEX, .5, (255,255,255), 1, cv2.LINE_AA)
                legend += "  space/n next  s skip  r restart  q quit"
            legend += "  q/Esc quit"
            cv2.putText(preview, legend, (16, max(118, h - 76)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            if args.mode == "quiz" and quiz_finished:
                cv2.rectangle(preview, (w // 8, h // 8), (7 * w // 8, 7 * h // 8), (25, 25, 25), -1)
                cv2.putText(preview, f"Selesai  Skor: {quiz.score}/{len(quiz.results)}", (w // 6, h // 5),
                            cv2.FONT_HERSHEY_SIMPLEX, .9, (255,255,255), 2, cv2.LINE_AA)
                failed_rows = [row for row in quiz.results if row["result"] != "correct"]
                for row_index, row in enumerate(failed_rows[:12]):
                    cv2.putText(preview, f"{row['target']} - {row.get('most_detected') or '?'}",
                                (w // 6, h // 5 + 32 + row_index * 23), cv2.FONT_HERSHEY_SIMPLEX,
                                .55, (255,255,255), 1, cv2.LINE_AA)
                cv2.putText(preview, "r ulang  q/Esc keluar", (w // 6, 4 * h // 5),
                            cv2.FONT_HERSHEY_SIMPLEX, .55, (255,255,255), 1, cv2.LINE_AA)
            stages["draw"].append((time.perf_counter() - t) * 1000)
            if not args.no_display:
                cv2.imshow("ASL webcam", preview)
                if args.debug:
                    debug_view = (cv2.resize(model_crop, (224, 224), interpolation=cv2.INTER_AREA)
                                  if model_crop is not None else np.zeros((224,224,3), dtype=np.uint8))
                    debug_view = cv2.cvtColor(debug_view, cv2.COLOR_RGB2BGR)
                    debug_rows = top_k(smoothed["probabilities"], classifier.class_names, 3) if smoothed is not None else []
                    for index, item in enumerate(debug_rows):
                        cv2.putText(debug_view, f"{item['class_name']}: {item['probability']:.1%}",
                                    (5, 18 + index * 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                                    (0, 255, 0), 1, cv2.LINE_AA)
                    cv2.putText(debug_view, f"pad={args.pad:.2f} flip={_flip_label(args.flip_input, effective_flip)}",
                                (5, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
                    cv2.putText(debug_view, handedness_text.replace("Handedness: ", ""),
                                (5, 218), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1, cv2.LINE_AA)
                    cv2.imshow("Model input", debug_view)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("f"):
                    args.flip_input = {"auto": "on", "on": "off", "off": "auto"}[args.flip_input]
                    smoother.reset()
                elif key == ord("["):
                    args.pad = adjust_pad(args.pad, -PAD_STEP)
                    smoother.reset()
                elif key == ord("]"):
                    args.pad = adjust_pad(args.pad, PAD_STEP)
                    smoother.reset()
                elif key == ord("d"):
                    args.debug = not args.debug
                    if args.debug:
                        cv2.namedWindow("Model input", cv2.WINDOW_NORMAL)
                    else:
                        cv2.destroyWindow("Model input")
                elif key == ord("s"):
                    if args.mode == "quiz":
                        if question.state not in ("CORRECT", "WRONG", "SKIPPED"):
                            question.skip()
                    elif model_crop is None:
                        print("Snapshot skipped: no model-input crop in this frame.")
                    else:
                        try:
                            path = _save_snapshot(frame, model_crop, classifier, args.pad, effective_flip,
                                                  handedness, bbox,
                                                  smoothed["probabilities"] if smoothed is not None else None,
                                                  raw_probabilities)
                            print(f"Snapshot saved: {path}")
                        except Exception as exc:
                            print(f"Warning: snapshot write failed: {exc}", file=sys.stderr)
                elif args.mode == "quiz" and key in (ord("n"), 32) and question.state in ("CORRECT", "WRONG", "SKIPPED"):
                    if quiz.advance():
                        question = quiz.question
                        smoother.reset()
                        result_until = None
                elif args.mode == "quiz" and key == ord("r"):
                    quiz.restart()
                    question = quiz.question
                    smoother.reset()
                    result_until = None
                    quiz_finished = False
            if args.mode == "quiz" and result_until is not None and time.monotonic() >= result_until:
                if quiz.advance():
                    question = quiz.question
                    smoother.reset()
                    result_until = None
                else:
                    quiz_finished = True
            frames += 1
            loop_end = time.perf_counter()
            frame_durations.append(loop_end - loop_start)
            meter.update(loop_end)
            if still_image is not None and args.max_frames is None:
                break
        if args.mode == "quiz":
            if question.state in ("CORRECT", "WRONG", "SKIPPED"):
                row = quiz.record()
                if row is not None:
                    _append_quiz_result(quiz_log_path, row, classifier, args)
            elif question.state == "ASSESSING":
                row = quiz.record("unanswered")
                if row is not None:
                    _append_quiz_result(quiz_log_path, row, classifier, args)
            result = {"questions": len(quiz.results), "score": quiz.score,
                      "results": quiz.results, "round": quiz.round, "total_rounds": quiz.round}
        else:
            result = _summary(frames, hands, frame_durations, stages, args.pad, args.flip_input)
        if args.no_display:
            print(json.dumps(result, sort_keys=True))
        return 0
    except KeyboardInterrupt:
        print("Stopped by user.", file=sys.stderr)
        return 0
    except Exception as exc:
        print(f"Webcam app error: {exc}", file=sys.stderr)
        return 1
    finally:
        if detector is not None:
            detector.close()
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
