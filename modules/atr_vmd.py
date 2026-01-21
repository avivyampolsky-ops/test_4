from .registrator import Registrator
from .matchers import MatcherType
from .detector import Detector, DetectorType
from .kalman import KalmanIoUTracker
import cv2
from time import perf_counter


class _TimingProxy:
    def __init__(self, impl, combined, kind):
        self._impl = impl
        self._combined = combined
        self._kind = kind

    def __getattr__(self, name):
        return getattr(self._impl, name)

    def timing_summary(self, reset=False):
        if self._combined is None:
            return self._impl.timing_summary(reset=reset)
        summary = self._combined.timing_summary(reset=reset)
        if self._kind == "registrator":
            out = {
                "enabled": summary.get("enabled", True),
                "calls": summary.get("calls", 0),
            }
            if "registration_ms_avg" in summary:
                out["registration"] = summary["registration_ms_avg"]
            return out
        if self._kind == "detector":
            out = {
                "enabled": summary.get("enabled", True),
                "calls": summary.get("calls", 0),
            }
            for key in (
                "blur_ms_avg",
                "gray_ms_avg",
                "diff_ms_avg",
                "bgsub_ms_avg",
                "contours_ms_avg",
                "bbox_creation_ms_avg",
                "upload_ms_avg",
                "download_ms_avg",
                "total_ms_avg",
            ):
                if key in summary:
                    out[key] = summary[key]
            return out
        return summary

try:
    from ._register_detect_cpp import RegisterAndDetectGPUCpp as _RegisterAndDetectGPUCpp
except Exception:
    _RegisterAndDetectGPUCpp = None
try:
    from ._register_detect_cpp import KalmanIoUTrackerCpp as _KalmanIoUTrackerCpp
except Exception:
    _KalmanIoUTrackerCpp = None

class ATR_VMD:
    def __init__(self, reference, 
                 matcher=MatcherType.BF, 
                 feature_extractor=None, 
                 registration_mode="translation",
                 translation_method="phase",
                 phase_use_cached_fft=True,
                 phase_response_threshold=0.1,
                 knn_ratio=0.75,
                 ransac_reproj_threshold=5.0,
                 min_inliers=0,
                 reanchor_every_n=0, 
                 downscale_factor=1.0,
                 detect_scale=1.0,
                 learning_rate=0.05,
                 mog2_history=400,
                 mog2_var_threshold=20.0,
                 overlap_threshold=0.8, 
                 reanchor_boost_frames=0,
                 reanchor_boost_lr=0.0,
                 drop_detections_during_boost=True,
                 reanchor_log_path="",
                 max_shift=0.0,
                 use_cuda=False,
                 enable_timing=True,
                 draw_output=False):
        
        self.draw_output = draw_output
        
        self.registrator = Registrator(
            reference,
            matcher=matcher,
            feature_extractor=feature_extractor,
            registration_mode=registration_mode,
            translation_method=translation_method,
            phase_use_cached_fft=phase_use_cached_fft,
            phase_response_threshold=phase_response_threshold,
            knn_ratio=knn_ratio,
            ransac_reproj_threshold=ransac_reproj_threshold,
            min_inliers=min_inliers,
            reanchor_every_n=reanchor_every_n,
            downscale_factor=downscale_factor,
            overlap_threshold=overlap_threshold,
            use_cuda=use_cuda,
            enable_timing=enable_timing,
        )
        self.shape_with_margin = self.registrator.get_shape()
        self.detector = Detector(
            frame_shape=self.shape_with_margin,
            detector_type=DetectorType.MOG2,
            enable_timing=enable_timing,
            detect_scale=detect_scale,
            learning_rate=learning_rate,
            mog2_history=mog2_history,
            mog2_var_threshold=mog2_var_threshold,
            reanchor_boost_frames=reanchor_boost_frames,
            reanchor_boost_lr=reanchor_boost_lr,
            drop_detections_during_boost=drop_detections_during_boost,
            use_cuda=use_cuda,
        )
        self._register_and_detect = None
        if (use_cuda
            and registration_mode == "translation"
            and _RegisterAndDetectGPUCpp is not None):
            try:
                from . import video_reader
                input_is_gray = bool(video_reader.input_is_gray())
                if _RegisterAndDetectGPUCpp.is_available():
                    self._register_and_detect = _RegisterAndDetectGPUCpp(
                        reference,
                        input_is_gray,
                        reanchor_every_n=reanchor_every_n,
                        downscale_factor=downscale_factor,
                        detect_scale=detect_scale,
                        learning_rate=learning_rate,
                        mog2_history=mog2_history,
                        mog2_var_threshold=mog2_var_threshold,
                        overlap_threshold=overlap_threshold,
                        phase_response_threshold=phase_response_threshold,
                        reanchor_boost_frames=reanchor_boost_frames,
                        reanchor_log_path=reanchor_log_path,
                        reanchor_boost_lr=reanchor_boost_lr,
                        drop_detections_during_boost=drop_detections_during_boost,
                        max_shift=max_shift,
                        phase_use_cached_fft=phase_use_cached_fft,
                        enable_timing=enable_timing,
                    )
            except Exception:
                print("ATR_VMD: C++ register+detect init failed, using Python pipeline")

        if self._register_and_detect is not None:
            self.registrator = _TimingProxy(self.registrator, self._register_and_detect, kind="registrator")
            self.detector = _TimingProxy(self.detector, self._register_and_detect, kind="detector")

        self.prev_gray = None
        self.frame_count = 0
        self._last_detections = None
        self._last_shift = (0.0, 0.0)
        self._prev_shift = None
        if _KalmanIoUTrackerCpp is not None:
            self.tracker = _KalmanIoUTrackerCpp()
        else:
            self.tracker = KalmanIoUTracker()

        self._timing_enabled = bool(enable_timing)
        self._tracker_timing = None
        if self._timing_enabled:
            self._tracker_timing = {"calls": 0, "update": 0.0}

    def reset_tracker_timing(self):
        if not self._timing_enabled:
            return
        for key in self._tracker_timing:
            self._tracker_timing[key] = 0

    def tracker_timing_summary(self, reset=False):
        if not self._timing_enabled:
            return {"enabled": False}
        calls = self._tracker_timing["calls"]
        summary = {"enabled": True, "calls": calls}
        if calls:
            summary["update_ms_avg"] = (self._tracker_timing["update"] / calls) * 1000.0
        if reset:
            self.reset_tracker_timing()
        return summary

    def register_frame(self, frame):
        return self.registrator.register_frame(frame)
    
    def detect_objects(self, frame):
        return self.detector.detect(frame)

    def get_last_mask(self):
        if self._register_and_detect is not None:
            getter = getattr(self._register_and_detect, "get_last_mask", None)
            if getter is None:
                return None
            return getter()
        getter = getattr(self.detector, "get_last_mask", None)
        if getter is None:
            return None
        return getter()

    def get_last_cc_mask(self):
        if self._register_and_detect is not None:
            getter = getattr(self._register_and_detect, "get_last_cc_mask", None)
            if getter is None:
                return None
            return getter()
        getter = getattr(self.detector, "get_last_cc_mask", None)
        if getter is None:
            return None
        return getter()

    def get_last_bb_mask(self):
        if self._register_and_detect is not None:
            getter = getattr(self._register_and_detect, "get_last_bb_mask", None)
            if getter is None:
                return None
            return getter()
        getter = getattr(self.detector, "get_last_bb_mask", None)
        if getter is None:
            return None
        return getter()

    def get_reference_events(self):
        if self._register_and_detect is not None:
            getter = getattr(self._register_and_detect, "get_reference_events", None)
            if getter is None:
                return None
            return getter()
        getter = getattr(self.registrator, "get_reference_events", None)
        if getter is None:
            return None
        return getter()

    def register_and_detect(self, frame):
        if self._register_and_detect is not None:
            detections, registered_frame = self._register_and_detect.register_and_detect(frame)
            getter = getattr(self._register_and_detect, "get_last_shift", None)
            if getter is not None:
                self._last_shift = getter()
            else:
                self._last_shift = (0.0, 0.0)
            return detections, registered_frame
        registered_frame, dx, dy = self.registrator.register_frame_with_shift(frame)
        self._last_shift = (float(dx), float(dy))
        detections = self.detect_objects(registered_frame)
        return detections, registered_frame
    
    def process_frame(self, frame):
        detections, registered_frame = self.register_and_detect(frame)
        self._last_detections = detections
        reanchored = False
        ref_events = self.get_reference_events()
        if ref_events is not None and len(ref_events):
            current_frame = self.frame_count + 1
            if int(ref_events[-1]) == current_frame:
                reanchored = True
        if reanchored:
            # Reset tracker state after reanchor to avoid carrying stale tracks.
            self.detector.on_reanchor()
            if hasattr(self.tracker, "reset"):
                self.tracker.reset()
            else:
                self.tracker = _KalmanIoUTrackerCpp() if _KalmanIoUTrackerCpp is not None else KalmanIoUTracker()
        if self._prev_shift is not None:
            dx = float(self._last_shift[0]) - float(self._prev_shift[0])
            dy = float(self._last_shift[1]) - float(self._prev_shift[1])
            if hasattr(self.tracker, "apply_shift"):
                # Compensate tracker state for registration jumps so IoU matching stays stable.
                self.tracker.apply_shift(dx, dy)
        self._prev_shift = self._last_shift
        if self._timing_enabled:
            start = perf_counter()
            tracks = self.tracker.update(detections)
            elapsed = perf_counter() - start
            self._tracker_timing["calls"] += 1
            self._tracker_timing["update"] += elapsed
        else:
            tracks = self.tracker.update(detections)
    
        self.frame_count += 1

        if self.draw_output:
            out = registered_frame.copy()
            color = 255 if out.ndim == 2 else (0, 255, 0)
            for track_id, entity in tracks.items():
                if entity.age < 3 or not entity.moving:
                    continue

                x, y, w, h = entity.bbox
                cv2.rectangle(out, (x, y), (x+w, y+h), color, 2)
                cv2.putText(
                    out,
                    f"ID {track_id} EMA:{int(entity.ema_area)}",
                    (x, y-6),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2
                )
        return out

    def get_last_detections(self):
        return self._last_detections

    def get_last_shift(self):
        return self._last_shift

    def get_registration_debug(self):
        if self._register_and_detect is not None:
            getter = getattr(self._register_and_detect, "get_last_registration_debug", None)
            if getter is None:
                return None
            return getter()
        return None
