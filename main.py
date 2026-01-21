
import os
import argparse
import cv2
import numpy as np
import re
from time import perf_counter
from tqdm import tqdm
from modules.atr_vmd import ATR_VMD
from modules.features import FeatureExtractorType
from modules.matchers import MatcherType
from modules import video_reader

# Options for feature extractor:
#    ORB, FAST_BRIEF, AKAZE, BRISK, SIFT

# Options for matcher:
#   BF, FLANN, KNN

# General settings
use_cuda = True
draw_output=True
input_is_gray = False # IR videos are often grayscale. Must be True or False. 

# Registration settings
phase_use_cached_fft = True
phase_response_threshold = 0.05
reanchor_every_n = 0  # 0 disables periodic reanchor
downscale_factor = 0.75
overlap_threshold = 0.5 
drop_detections_during_boost = True
registration_mode = "homography"  # "homography" or "translation"
# If using homography:
feature_extractor = FeatureExtractorType.FAST_BRIEF
matcher = MatcherType.KNN
knn_ratio = 0.7
ransac_reproj_threshold = 5.0
min_inliers = 105
# If using translation:
max_shift = 100.0
translation_method = "phase"

# Detection settings
detect_scale = 0.9
mog2_history = 50 # MOG2 history length, controls how much past data the model keeps.
learning_rate = 0.1 # MOG2 learning rate, controls how strongly each new frame updates the model.
mog2_var_threshold = 25.0   # MOG2 variance threshold for classifying foreground.
                            # Higher = more conservative (fewer foreground pixels)
                            # Lower = more sensitive (more noise).
reanchor_boost_frames = 3
reanchor_boost_lr = 0.8



# Recommended starting point for forward-moving camera
# history: 100–200
# learning_rate: 0.05–0.12
# varThreshold: 20–30
# Try this pair first:
#     history=150, learning_rate=0.08
# If you still get trails/ghosts → increase learning_rate to 0.1.
# If you get too much noise → increase history to 200 or raise varThreshold to 25–30.



def _list_image_files(dir_path):
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
    files = []
    for name in os.listdir(dir_path):
        if name.lower().endswith(exts):
            files.append(os.path.join(dir_path, name))

    def _natural_key(path):
        base = os.path.basename(path)
        parts = re.split(r"(\d+)", base)
        key = []
        for part in parts:
            if part.isdigit():
                key.append(int(part))
            else:
                key.append(part.lower())
        return key

    files.sort(key=_natural_key)
    return files


def _read_image(path, input_is_gray):
    flag = cv2.IMREAD_GRAYSCALE if input_is_gray else cv2.IMREAD_COLOR
    return cv2.imread(path, flag)


def build_frame_vs_mask_video(out_dir, video_base, fps=30.0):
    frames_dir = os.path.join(out_dir, f"frames_{video_base}")
    bb_dir = os.path.join(out_dir, f"bb_masks_{video_base}")
    if not os.path.isdir(frames_dir) or not os.path.isdir(bb_dir):
        print("Missing frames or bb_masks folder.")
        return

    frame_paths = _list_image_files(frames_dir)
    if not frame_paths:
        print("No frames found.")
        return

    first = cv2.imread(frame_paths[0], cv2.IMREAD_COLOR)
    if first is None:
        print("Failed to read first frame.")
        return
    h, w = first.shape[:2]
    out_path = os.path.join(out_dir, f"side_by_side_{video_base}.mp4")
    writer = cv2.VideoWriter(
        out_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (w * 2, h),
    )

    frame_map = {}
    mask_map = {}
    for path in frame_paths:
        name = os.path.basename(path)
        match = re.search(r"frame_(\d+)", name)
        if match:
            frame_map[int(match.group(1))] = path
    for path in _list_image_files(bb_dir):
        name = os.path.basename(path)
        match = re.search(r"mask_(\d+)", name)
        if match:
            mask_map[int(match.group(1))] = path

    if not frame_map or not mask_map:
        print("Missing frame or mask indices.")
        writer.release()
        return

    frame_min = min(frame_map)
    mask_min = min(mask_map)
    index_offset = mask_min - frame_min

    for idx in sorted(frame_map):
        frame_path = frame_map[idx]
        bb_path = mask_map.get(idx + index_offset, mask_map.get(idx))
        frame = cv2.imread(frame_path, cv2.IMREAD_COLOR)
        bb = cv2.imread(bb_path, cv2.IMREAD_COLOR)
        if frame is None or bb is None:
            continue
        if frame.shape[:2] != (h, w):
            frame = cv2.resize(frame, (w, h))
        if bb.shape[:2] != (h, w):
            bb = cv2.resize(bb, (w, h))
        combined = cv2.hconcat([frame, bb])
        writer.write(combined)

    writer.release()
    print(f"Wrote {out_path}")


def main(video_path, out_dir, start_frame=0, end_frame=None, fps_override=30.0):
    video_base = os.path.splitext(os.path.basename(os.path.normpath(video_path)))[0]
    out_dir = os.path.join(out_dir, f"{video_base}")
    frames_dir = os.path.join(out_dir, f"frames_{video_base}")
    mog2_dir = os.path.join(out_dir, f"mog2_masks_{video_base}")
    bb_dir = os.path.join(out_dir, f"bb_masks_{video_base}")
    os.makedirs(frames_dir, exist_ok=True)
    os.makedirs(mog2_dir, exist_ok=True)
    os.makedirs(bb_dir, exist_ok=True)
    log_path = os.path.join(out_dir, f"reanchor_log_{video_base}.txt")
    homography_log = None
    if registration_mode == "homography":
        homography_log_path = os.path.join(out_dir, f"homography_log_{video_base}.txt")
        homography_log = open(homography_log_path, "w", encoding="ascii")
        homography_log.write("frame,match_count,inlier_count,overlap_ratio,fail_reason,min_inliers\n")

    cap = None
    image_paths = None
    if os.path.isdir(video_path):
        image_paths = _list_image_files(video_path)
        if not image_paths:
            print(f"No images found in {video_path}")
            return
        total_frames = len(image_paths)
        if start_frame >= total_frames:
            print(f"start_frame {start_frame} exceeds total frames {total_frames}")
            return
        if end_frame is not None:
            end_frame = min(end_frame, total_frames - 1)
        ref = _read_image(image_paths[start_frame], input_is_gray)
        if ref is None:
            print(f"Failed to read image: {image_paths[start_frame]}")
            return
        resolved_input_is_gray = (ref.ndim == 2)
        video_reader.init_from_frame(ref, input_is_gray=input_is_gray)
        fps = fps_override
    else:
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None
        if start_frame and start_frame > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        if total_frames is not None:
            if start_frame >= total_frames:
                print(f"start_frame {start_frame} exceeds total frames {total_frames}")
                return
            if end_frame is not None:
                end_frame = min(end_frame, total_frames - 1)
        ret, ref = video_reader.init_reader(cap, input_is_gray=input_is_gray)
        if not ret:
            print("Failed to load video")
            return
        resolved_input_is_gray = video_reader.input_is_gray()
        fps = cap.get(cv2.CAP_PROP_FPS)

    tracker = ATR_VMD(
        ref,
        matcher=matcher,  # feature matcher for homography mode
        feature_extractor=feature_extractor,  # feature extractor for homography mode
        registration_mode=registration_mode,  # "homography" or "translation"
        translation_method=translation_method,  # phase correlation in translation mode
        phase_use_cached_fft=phase_use_cached_fft,  # cache reference FFT for phase correlation
        phase_response_threshold=phase_response_threshold,  # min response for translation accept
        knn_ratio=knn_ratio,  # Lowe ratio for KNN matching
        ransac_reproj_threshold=ransac_reproj_threshold,  # RANSAC reprojection threshold (px)
        min_inliers=min_inliers,  # min inliers to accept homography
        reanchor_every_n=reanchor_every_n,  # periodic reanchor interval (0 disables)
        downscale_factor=downscale_factor,  # downscale factor for registration
        detect_scale=detect_scale,  # detector downscale factor
        learning_rate=learning_rate,  # MOG2 learning rate
        mog2_history=mog2_history,  # MOG2 history length
        mog2_var_threshold=mog2_var_threshold,  # MOG2 var threshold
        overlap_threshold=overlap_threshold,  # min overlap for registration accept
        reanchor_log_path=log_path,  # reanchor debug log path
        reanchor_boost_frames=reanchor_boost_frames,  # frames to boost LR after reanchor
        reanchor_boost_lr=reanchor_boost_lr,  # LR during boost window
        drop_detections_during_boost=drop_detections_during_boost,  # drop detections in boost
        max_shift=max_shift,  # max allowed translation before reject
        use_cuda=use_cuda,  # enable C++/CUDA implementations
        enable_timing=True,  # collect timing stats
        draw_output=draw_output,  # draw overlays and save frames/masks
    )
    shape = tracker.shape_with_margin
    loop_total = 0.0
    loop_calls = 0

    vw = cv2.VideoWriter(
        os.path.join(out_dir, f"tracked_{video_base}.mp4"),
        cv2.VideoWriter_fourcc(*'mp4v'),
        fps,
        (shape[1], shape[0]),
        isColor=not resolved_input_is_gray
    )

    if end_frame is not None:
        remaining_frames = max(0, end_frame - start_frame + 1)
    elif total_frames is not None:
        remaining_frames = max(0, total_frames - start_frame)
    else:
        remaining_frames = None
    ref_event_set = set()
    ref_event_len = 0
    with tqdm(total=remaining_frames, unit="frame") as pbar:
        frame_idx = start_frame
        while True:
            if image_paths is not None:
                if end_frame is not None and frame_idx > end_frame:
                    break
                if frame_idx >= len(image_paths):
                    break
                frame = _read_image(image_paths[frame_idx], input_is_gray)
                if frame is None:
                    print(f"Failed to read image: {image_paths[frame_idx]}")
                    break
            else:
                ret, frame = video_reader.read_frame(cap)
                if not ret:
                    break
                if end_frame is not None and frame_idx > end_frame:
                    break

            loop_start = perf_counter()
            out = tracker.process_frame(frame)
            loop_total += perf_counter() - loop_start
            loop_calls += 1

            ref_events = tracker.get_reference_events()
            if ref_events is not None:
                if len(ref_events) != ref_event_len:
                    ref_event_set = set(int(ev) for ev in ref_events)
                    ref_event_len = len(ref_events)

            homography_debug = None
            if registration_mode == "homography":
                homography_debug = tracker.registrator.get_last_homography_debug()
                if homography_debug is not None and homography_log is not None:
                    homography_log.write(
                        f"{tracker.frame_count},"
                        f"{homography_debug.get('match_count', 0)},"
                        f"{homography_debug.get('inlier_count', 0)},"
                        f"{homography_debug.get('overlap_ratio', 0.0):.6f},"
                        f"{homography_debug.get('fail_reason') or 'ok'},"
                        f"{min_inliers}\n"
                    )
                    homography_log.flush()

            if draw_output:
                if ref_events is not None and tracker.frame_count in ref_event_set:
                    label = "REANCHOR"
                    if homography_debug is not None:
                        ref_reason = homography_debug.get("reference_reason")
                        if ref_reason:
                            label = f"REANCHOR {ref_reason}"
                    color = 255 if out.ndim == 2 else (0, 0, 255)
                    cv2.putText(
                        out,
                        label,
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        color,
                        2
                    )
                if registration_mode == "homography" and homography_debug is not None:
                    reason = homography_debug.get("fail_reason") or "ok"
                    matches = homography_debug.get("match_count", 0)
                    inliers = homography_debug.get("inlier_count", 0)
                    overlap = homography_debug.get("overlap_ratio", 0.0)
                    color = 255 if out.ndim == 2 else (0, 255, 255)
                    cv2.putText(
                        out,
                        f"HOMO {reason} m={matches} i={inliers} ov={overlap:.2f}",
                        (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        color,
                        2
                    )
                else:
                    shift = tracker.get_last_shift()
                    if shift is not None:
                        dx, dy = shift
                        color = 255 if out.ndim == 2 else (0, 255, 255)
                        cv2.putText(
                            out,
                            f"SHIFT dx={dx:.2f} dy={dy:.2f}",
                            (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            color,
                            2
                        )
                cv2.imwrite(os.path.join(frames_dir, f"frame_{frame_idx:06d}.jpg"), out)
                mask = tracker.get_last_mask()
                if mask is not None and mask.size:
                    cv2.imwrite(os.path.join(mog2_dir, f"mask_{frame_idx:06d}.jpg"), mask)
                    detections = tracker.get_last_detections()
                    cc_mask = tracker.get_last_cc_mask()
                    if cc_mask is not None and cc_mask.size and detections is not None:
                        if cc_mask.ndim == 2:
                            bb_mask = cv2.cvtColor(cc_mask, cv2.COLOR_GRAY2BGR)
                        else:
                            bb_mask = cc_mask.copy()
                        for x, y, w, h in detections:
                            cv2.rectangle(bb_mask, (x, y), (x + w, y + h), (0, 0, 255), 2)
                        cv2.imwrite(os.path.join(bb_dir, f"mask_{frame_idx:06d}.jpg"), bb_mask)
                try:
                    vw.write(out)
                except Exception as e:
                    print(f"Error writing frame {tracker.frame_count:06d}: {e}")
                    continue
            pbar.update(1)
            frame_idx += 1

    if draw_output:
        build_frame_vs_mask_video(out_dir, video_base, fps=fps)

    if cap is not None:
        cap.release()
    vw.release()
    if homography_log is not None:
        homography_log.close()

    ref_events = tracker.get_reference_events()
    if ref_events is not None and len(ref_events) and loop_calls:
        width = min(2000, loop_calls)
        height = 200
        graph = np.zeros((height, width, 3), dtype=np.uint8)
        span = max(1, loop_calls - 1)
        for ev in ref_events:
            frame_global = start_frame + int(ev)
            if end_frame is not None and frame_global > end_frame:
                continue
            rel = frame_global - start_frame
            if rel < 0 or rel >= loop_calls:
                continue
            x = int(round((rel / span) * (width - 1)))
            cv2.line(graph, (x, 0), (x, height - 1), (0, 0, 255), 1)
        cv2.imwrite(os.path.join(out_dir, f"reference_events_{video_base}.png"), graph)

    summary = tracker.registrator.timing_summary()
    if summary.get("enabled", True):
        print("Registrator summary (avg ms/frame):")
        if summary.get("calls", 0) == 0:
            print("  no calls recorded")
        else:
            print(f"  calls: {summary['calls']}")
            if "gray_ms_avg" in summary:
                print(f"  gray: {summary['gray_ms_avg']:.3f}")
            if "keypoints_ms_avg" in summary:
                print(f"  keypoints: {summary['keypoints_ms_avg']:.3f}")
            if "match_ms_avg" in summary:
                print(f"  match: {summary['match_ms_avg']:.3f}")
            if "homography_ms_avg" in summary:
                print(f"  homography: {summary['homography_ms_avg']:.3f}")
            if "shift_ms_avg" in summary:
                print(f"  shift: {summary['shift_ms_avg']:.3f}")
            if "warp_ms_avg" in summary:
                print(f"  warp: {summary['warp_ms_avg']:.3f}")
            if "registration" in summary:
                print(f"  registration: {summary['registration']:.3f}")
            if "re_registration_calls" in summary:
                print(f"  re-registrations: {summary['re_registration_calls']}")
            if "registration_first_try_ms_avg" in summary:
                print(f"  registration (first try): {summary['registration_first_try_ms_avg']:.3f}")
            if "registration_fallback_ms_avg" in summary:
                print(f"  registration (fallback): {summary['registration_fallback_ms_avg']:.3f}")
            if "phase_response_avg" in summary:
                print(f"  phase response avg: {summary['phase_response_avg']:.3f}")
            if "ecc_cc_avg" in summary:
                print(f"  ecc cc avg: {summary['ecc_cc_avg']:.3f}")

    det_summary = tracker.detector.timing_summary()
    if det_summary.get("enabled", True):
        print("Detector summary (avg ms/frame):")
        if det_summary.get("calls", 0) == 0:
            print("  no calls recorded")
        else:
            print(f"  calls: {det_summary['calls']}")
            print(f"  blur: {det_summary['blur_ms_avg']:.3f}")
            print(f"  gray: {det_summary['gray_ms_avg']:.3f}")
            print(f"  diff: {det_summary['diff_ms_avg']:.3f}")
            print(f"  bgsub: {det_summary['bgsub_ms_avg']:.3f}")
            print(f"  contours: {det_summary['contours_ms_avg']:.3f}")
            if "bbox_creation_ms_avg" in det_summary:
                print(f"  bbox_creation: {det_summary['bbox_creation_ms_avg']:.3f}")
            if "upload_ms_avg" in det_summary:
                print(f"  upload: {det_summary['upload_ms_avg']:.3f}")
            if "download_ms_avg" in det_summary:
                print(f"  download: {det_summary['download_ms_avg']:.3f}")
            print(f"  total: {det_summary['total_ms_avg']:.3f}")

    tracker_summary = tracker.tracker_timing_summary()
    if tracker_summary.get("enabled", True):
        print("KalmanIoUTracker summary (avg ms/frame):")
        if tracker_summary.get("calls", 0) == 0:
            print("  no calls recorded")
        else:
            print(f"  calls: {tracker_summary['calls']}")
            print(f"  update: {tracker_summary['update_ms_avg']:.3f}")

    if loop_calls:
        print(f"Loop avg (ms/frame): {(loop_total / loop_calls) * 1000.0:.3f}")

    print("Used feature extractor:", feature_extractor.name)
    print("Used matcher:", matcher.name)
    print("Done")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", default="/home/nvidia/workspace/oded/FireArrow/data/videos/06.01.2026/Shahed_02.mkv")
    parser.add_argument("--out-dir", default="/home/nvidia/workspace/oded/FireArrow/ATR-VMD/results")
    parser.add_argument("--start-frame", type=int, default=0, help="0-based inclusive start frame")
    parser.add_argument("--end-frame", type=int, default=-1, help="0-based inclusive end frame; -1 = no limit")
    parser.add_argument("--fps", type=float, default=30.0, help="FPS for image-folder input")
    args = parser.parse_args()
    end_frame = None if args.end_frame < 0 else args.end_frame
    main(
        args.data_path,
        args.out_dir,
        start_frame=args.start_frame,
        end_frame=end_frame,
        fps_override=args.fps,
    )
