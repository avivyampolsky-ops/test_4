
import cv2
import numpy as np
import os
from time import perf_counter

# ================= IoU =================
def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[0] + boxA[2], boxB[0] + boxB[2])
    yB = min(boxA[1] + boxA[3], boxB[1] + boxB[3])

    interW = max(0, xB - xA)
    interH = max(0, yB - yA)
    inter = interW * interH
    union = boxA[2]*boxA[3] + boxB[2]*boxB[3] - inter
    return inter / union if union > 0 else 0.0


# ================= Kalman =================
def create_kalman(cx, cy):
    kf = cv2.KalmanFilter(4, 2)
    kf.transitionMatrix = np.array([
        [1, 0, 1, 0],
        [0, 1, 0, 1],
        [0, 0, 1, 0],
        [0, 0, 0, 1]
    ], np.float32)

    kf.measurementMatrix = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0]
    ], np.float32)

    kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03
    kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1.0
    kf.errorCovPost = np.eye(4, dtype=np.float32)

    kf.statePost = np.array([[cx], [cy], [0], [0]], np.float32)
    return kf


# ================= Tracker =================
class KalmanIoUTracker:
    def __init__(self, iou_thresh=0.05, max_lost=8, min_move=2):
        self.iou_thresh = iou_thresh
        self.max_lost = max_lost
        self.min_move = min_move
        self.next_id = 0
        self.tracks = {}

    def update(self, detections):
        updated = {}
        used = set()

        # Predict step
        for trk in self.tracks.values():
            trk["kf"].predict()

        for tid, trk in self.tracks.items():
            best_iou = 0
            best_idx = -1

            for i, det in enumerate(detections):
                if i in used:
                    continue
                score = iou(trk["bbox"], det)
                if score > best_iou:
                    best_iou = score
                    best_idx = i

            if best_iou >= self.iou_thresh:
                x, y, w, h = detections[best_idx]
                cx, cy = x + w // 2, y + h // 2

                trk["kf"].correct(np.array([[cx], [cy]], np.float32))
                px, py = trk["center"]
                dist = np.hypot(cx - px, cy - py)

                updated[tid] = {
                    **trk,
                    "bbox": detections[best_idx],
                    "center": (cx, cy),
                    "age": trk["age"] + 1,
                    "lost": 0,
                    "moving": dist >= self.min_move
                }
                used.add(best_idx)
            else:
                trk["lost"] += 1
                if trk["lost"] <= self.max_lost:
                    pred = trk["kf"].statePost
                    cx, cy = int(pred[0]), int(pred[1])
                    x, y, w, h = trk["bbox"]
                    updated[tid] = {
                        **trk,
                        "bbox": (cx - w//2, cy - h//2, w, h),
                        "center": (cx, cy)
                    }

        for i, det in enumerate(detections):
            if i not in used:
                x, y, w, h = det
                cx, cy = x + w // 2, y + h // 2
                updated[self.next_id] = {
                    "bbox": det,
                    "center": (cx, cy),
                    "kf": create_kalman(cx, cy),
                    "age": 1,
                    "lost": 0,
                    "moving": False
                }
                self.next_id += 1

        self.tracks = updated
        return self.tracks


# ================= Video Processor =================
import cv2
import numpy as np
import os
from time import perf_counter

# ================= IoU =================
def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[0] + boxA[2], boxB[0] + boxB[2])
    yB = min(boxA[1] + boxA[3], boxB[1] + boxB[3])

    interW = max(0, xB - xA)
    interH = max(0, yB - yA)
    inter = interW * interH
    union = boxA[2]*boxA[3] + boxB[2]*boxB[3] - inter
    return inter / union if union > 0 else 0.0


# ================= Kalman =================
def create_kalman(cx, cy):
    kf = cv2.KalmanFilter(4, 2)

    kf.transitionMatrix = np.array([
        [1, 0, 1, 0],
        [0, 1, 0, 1],
        [0, 0, 1, 0],
        [0, 0, 0, 1]
    ], np.float32)

    kf.measurementMatrix = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0]
    ], np.float32)

    kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03
    kf.measurementNoiseCov = np.eye(2, dtype=np.float32)
    kf.errorCovPost = np.eye(4, dtype=np.float32)

    kf.statePost = np.array([[cx], [cy], [0], [0]], np.float32)
    return kf


# ================= Tracker =================
class KalmanIoUTracker:
    def __init__(
        self,
        iou_thresh=0.05,
        max_lost=8,
        min_move=2,
        ema_alpha=0.3
    ):
        self.iou_thresh = iou_thresh
        self.max_lost = max_lost
        self.min_move = min_move
        self.ema_alpha = ema_alpha

        self.next_id = 0
        self.tracks = {}

    def update(self, detections):
        updated = {}
        used = set()

        # ---------- Predict ----------
        for trk in self.tracks.values():
            trk["kf"].predict()

        # ---------- Match ----------
        for tid, trk in self.tracks.items():
            best_iou = 0
            best_idx = -1

            for i, det in enumerate(detections):
                if i in used:
                    continue

                x, y, w, h = det
                det_area = w * h
                ema_area = trk["ema_area"]

                # ---------- EMA AREA GATE ----------
                if det_area < 0.5 * ema_area or det_area > 2.0 * ema_area:
                    continue

                score = iou(trk["bbox"], det)
                if score > best_iou:
                    best_iou = score
                    best_idx = i

            if best_iou >= self.iou_thresh:
                x, y, w, h = detections[best_idx]
                cx, cy = x + w // 2, y + h // 2

                trk["kf"].correct(np.array([[cx], [cy]], np.float32))
                px, py = trk["center"]
                dist = np.hypot(cx - px, cy - py)

                area = w * h
                ema_area = (
                    self.ema_alpha * area
                    + (1 - self.ema_alpha) * trk["ema_area"]
                )

                updated[tid] = {
                    **trk,
                    "bbox": detections[best_idx],
                    "center": (cx, cy),
                    "age": trk["age"] + 1,
                    "lost": 0,
                    "moving": dist >= self.min_move,
                    "area": area,
                    "ema_area": ema_area
                }
                used.add(best_idx)

            else:
                trk["lost"] += 1
                if trk["lost"] <= self.max_lost:
                    pred = trk["kf"].statePost
                    cx, cy = int(pred[0]), int(pred[1])
                    x, y, w, h = trk["bbox"]

                    updated[tid] = {
                        **trk,
                        "bbox": (cx - w//2, cy - h//2, w, h),
                        "center": (cx, cy)
                    }

        # ---------- New tracks ----------
        for i, det in enumerate(detections):
            if i not in used:
                x, y, w, h = det
                cx, cy = x + w // 2, y + h // 2
                area = w * h

                updated[self.next_id] = {
                    "bbox": det,
                    "center": (cx, cy),
                    "kf": create_kalman(cx, cy),
                    "age": 1,
                    "lost": 0,
                    "moving": False,
                    "area": area,
                    "ema_area": float(area)
                }
                self.next_id += 1

        self.tracks = updated
        return self.tracks


# ================= Video Processor =================
class VideoRegistrationTracker:
    def __init__(self, reference):
        self.reference = reference

        self.orb = cv2.ORB_create(500)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

        self.backsub = cv2.createBackgroundSubtractorMOG2(
            history=500,
            varThreshold=20,
            detectShadows=False
        )

        self.prev_gray = None
        self.frame_count = 0
        self.tracker = KalmanIoUTracker()

    def register_frame(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_ref = cv2.cvtColor(self.reference, cv2.COLOR_BGR2GRAY)
        h, w = gray_ref.shape

        kp1, des1 = self.orb.detectAndCompute(gray, None)
        kp2, des2 = self.orb.detectAndCompute(gray_ref, None)
        if des1 is None or des2 is None or len(des1) < 4:
            return frame

        matches = self.matcher.match(des1, des2)
        matches = sorted(matches, key=lambda x: x.distance)

        pts1 = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1,1,2)
        pts2 = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1,1,2)

        H, _ = cv2.findHomography(pts1, pts2, cv2.RANSAC, 5)
        if H is None:
            return frame

        reg = cv2.warpPerspective(frame, H, (w, h))
        b = int(min(h, w) * 0.01)
        return reg[b:-b, b:-b]

    def detect(self, frame):
        blur = cv2.GaussianBlur(frame, (3, 3), 0)
        gray = cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY)

        if self.prev_gray is not None:
            diff = cv2.absdiff(self.prev_gray, gray)
            diff = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)[1]
        else:
            diff = np.zeros_like(gray)

        self.prev_gray = gray
        fg = self.backsub.apply(blur)
        mask = cv2.bitwise_or(diff, fg)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections = []
        for c in contours:
            area = cv2.contourArea(c)
            if 50 < area < 1500:
                detections.append(cv2.boundingRect(c))

        return detections, blur

    def process(self, frame):
        self.frame_count += 1

        reg = self.register_frame(frame)
        detections, filt = self.detect(reg)
        tracks = self.tracker.update(detections)

        out = filt.copy()
        for tid, trk in tracks.items():
            if trk["age"] < 3 or not trk["moving"]:
                continue

            x, y, w, h = trk["bbox"]
            cv2.rectangle(out, (x, y), (x+w, y+h), (0,255,0), 2)
            cv2.putText(
                out,
                f"ID {tid} EMA:{int(trk['ema_area'])}",
                (x, y-6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0,255,0),
                2
            )
        return out


# ================= Main =================
def main(video_path, out_dir):
    os.makedirs(out_dir + "/frames", exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    ret, ref = cap.read()
    if not ret:
        print("Failed to load video")
        return

    tracker = VideoRegistrationTracker(ref)
    loop_total = 0.0
    loop_calls = 0
    fps = cap.get(cv2.CAP_PROP_FPS)

    vw = cv2.VideoWriter(
        out_dir + "/tracked.mp4",
        cv2.VideoWriter_fourcc(*'mp4v'),
        fps,
        (ref.shape[1], ref.shape[0])
    )

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        loop_start = perf_counter()
        out = tracker.process(frame)
        loop_total += perf_counter() - loop_start
        loop_calls += 1

        cv2.imwrite(f"{out_dir}/frames/frame_{tracker.frame_count:06d}.jpg", out)
        vw.write(out)

        print(f"Frame {tracker.frame_count:06d}")

    cap.release()
    vw.release()
    if loop_calls:
        print(f"Loop avg (ms/frame): {(loop_total / loop_calls) * 1000.0:.3f}")
    print("Done")


# ================= Run =================
main(
    "/home/oded/Documents/FireArrow/data/videos/24.12.2025/2_2.mkv",
    "/home/oded/Documents/FireArrow/ATR-VMD/results_org"
)
