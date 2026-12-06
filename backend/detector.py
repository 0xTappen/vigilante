"""Webcam capture, Face Mesh inference, geometry, temporal logic and JPEG frames."""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any

import cv2
import mediapipe as mp
import numpy as np

EYES = ((33, 160, 158, 133, 153, 144), (362, 385, 387, 263, 373, 380))
EYE_CONTOURS = (
    (33, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144),
    (362, 385, 386, 387, 388, 466, 263, 374, 380, 381, 382, 398),
)
MOUTH_CONTOUR = (61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91)
INNER_MOUTH = (78, 81, 13, 312, 308, 317, 14, 87)
FINGERTIPS = (4, 8, 12, 16, 20)


def _distance(points: np.ndarray, a: int, b: int) -> float:
    return float(np.linalg.norm(points[a] - points[b]))


def calculate_ears(points: np.ndarray) -> tuple[float, float]:
    """Six-point EAR for each eye, using pixel coordinates."""
    values = []
    for p1, p2, p3, p4, p5, p6 in EYES:
        width = _distance(points, p1, p4)
        values.append((_distance(points, p2, p6) + _distance(points, p3, p5)) / (2 * width) if width > 1 else 0.0)
    return values[0], values[1]


def calculate_ear(points: np.ndarray) -> float:
    return sum(calculate_ears(points)) / 2


def calculate_mar(points: np.ndarray) -> float:
    """Mean of three vertical lip gaps divided by mouth width."""
    width = _distance(points, 61, 291)
    if width <= 1:
        return 0.0
    return sum(_distance(points, a, b) for a, b in ((13, 14), (0, 17), (82, 87))) / (3 * width)


def _draw_contours(frame: np.ndarray, points: np.ndarray, state: str) -> None:
    color = (42, 42, 255) if state == "DROWSY" else (0, 230, 255) if state == "RUBBING" else (102, 255, 0)
    for indices in (*EYE_CONTOURS, MOUTH_CONTOUR, INNER_MOUTH):
        polygon = points[list(indices)].astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(frame, [polygon], True, color, 2, cv2.LINE_AA)
        for x, y in polygon[:, 0]:
            cv2.circle(frame, (int(x), int(y)), 2, color, -1, cv2.LINE_AA)


def find_hand_near_eye(
    face_points: np.ndarray, hand_landmarks: list[Any], width: int, height: int,
    preferred: tuple[int, int, int] | None = None,
) -> tuple[tuple[int, int, int], float, float, tuple[int, int]] | None:
    """Closest fingertip inside a face-scaled ellipse around either eye."""
    best = None
    best_score = float("inf")
    preferred_match = None
    for eye_index, (outer, *_, inner, _bottom1, _bottom2) in enumerate(EYES):
        center = (face_points[outer] + face_points[inner]) / 2
        eye_width = _distance(face_points, outer, inner)
        if eye_width < 8:
            continue
        for hand_index, hand in enumerate(hand_landmarks):
            for tip_index in FINGERTIPS:
                tip = hand.landmark[tip_index]
                px, py = tip.x * width, tip.y * height
                nx = (px - center[0]) / eye_width
                ny = (py - center[1]) / eye_width
                score = (nx / 0.85) ** 2 + (ny / 0.65) ** 2
                if score <= 1 and score < best_score:
                    best_score = score
                    best = (eye_index, hand_index, tip_index), float(nx), float(ny), (int(px), int(py))
                if score <= 1 and (eye_index, hand_index, tip_index) == preferred:
                    preferred_match = (eye_index, hand_index, tip_index), float(nx), float(ny), (int(px), int(py))
    return preferred_match or best


class EyeRubTracker:
    """A near-eye finger must move back and forth, not merely touch the face."""

    def __init__(self) -> None:
        self.samples: deque[tuple[float, float, float]] = deque()
        self.target: tuple[int, int, int] | None = None
        self.last_contact: float | None = None
        self.latched = False

    def reset(self) -> None:
        self.samples.clear()
        self.target = None
        self.last_contact = None
        self.latched = False

    def update(
        self, candidate: tuple[tuple[int, int, int], float, float, tuple[int, int]] | None,
        now: float, motion_threshold: float,
    ) -> tuple[bool, bool]:
        if candidate is None:
            if self.last_contact is not None and now - self.last_contact > 0.25:
                self.reset()
            return False, False
        target, nx, ny, _ = candidate
        if target != self.target or (self.last_contact is not None and now - self.last_contact > 0.25):
            self.samples.clear()
            self.latched = False
            self.target = target
        self.last_contact = now
        self.samples.append((now, nx, ny))
        while self.samples and now - self.samples[0][0] > 1.5:
            self.samples.popleft()
        if self.latched or len(self.samples) < 3 or now - self.samples[0][0] < 0.45:
            return True, False
        samples = list(self.samples)
        steps = [
            (b[1] - a[1], b[2] - a[2])
            for a, b in zip(samples, samples[1:])
        ]
        path = sum(float(np.hypot(dx, dy)) for dx, dy in steps if np.hypot(dx, dy) >= 0.035)
        displacement = float(np.hypot(self.samples[-1][1] - self.samples[0][1], self.samples[-1][2] - self.samples[0][2]))
        x_span = max(sample[1] for sample in samples) - min(sample[1] for sample in samples)
        y_span = max(sample[2] for sample in samples) - min(sample[2] for sample in samples)
        axis = 0 if x_span >= y_span else 1
        directions = [1 if step[axis] > 0 else -1 for step in steps if abs(step[axis]) >= 0.08]
        reversals = sum(a != b for a, b in zip(directions, directions[1:]))
        if path >= motion_threshold and max(x_span, y_span) >= 0.22 and reversals >= 2 and displacement <= path * 0.70:
            self.latched = True
            return True, True
        return True, False


class DrowsinessDetector:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.condition = threading.Condition(self.lock)
        self.state = "IDLE"
        self.error: str | None = None
        self.ear_threshold = 0.26
        self.mar_threshold = 0.60
        self.alarm_duration = 1.5
        self.rub_motion_threshold = 0.55
        self.show_landmarks = True
        self.ear: float | None = None
        self.left_ear: float | None = None
        self.right_ear: float | None = None
        self.mar: float | None = None
        self.eyes_closed = False
        self.closed_duration = 0.0
        self.alert_count = 0
        self.yawn_count = 0
        self.blink_count = 0
        self.rub_count = 0
        self.rubbing_detected = False
        self.hand_near_eye = False
        self.fps = 0.0
        self.face_detected = False
        self.landmark_count = 0
        self.frame_width = 0
        self.frame_height = 0
        self._eye_closed_at: float | None = None
        self._mouth_open_at: float | None = None
        self._recent_yawns: deque[float] = deque()
        self._frequent_yawn_until = 0.0
        self._rub_tracker = EyeRubTracker()
        self._rubbing_until = 0.0
        self._last_face_points: np.ndarray | None = None
        self._last_face_at = 0.0
        self._frame: bytes | None = None
        self._frame_id = 0
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "state": self.state, "ear": self.ear, "left_ear": self.left_ear,
                "right_ear": self.right_ear, "mar": self.mar,
                "eyes_closed": self.eyes_closed, "rubbing_detected": self.rubbing_detected,
                "hand_near_eye": self.hand_near_eye,
                "closed_duration": round(self.closed_duration, 2),
                "alert_count": self.alert_count, "yawn_count": self.yawn_count,
                "blink_count": self.blink_count, "rub_count": self.rub_count,
                "fps": round(self.fps, 1),
                "show_landmarks": self.show_landmarks,
                "ear_threshold": self.ear_threshold, "mar_threshold": self.mar_threshold,
                "alarm_duration": self.alarm_duration,
                "rub_motion_threshold": self.rub_motion_threshold,
                "face_detected": self.face_detected,
                "landmark_count": self.landmark_count, "frame_width": self.frame_width,
                "frame_height": self.frame_height, "error": self.error,
            }

    def start(self) -> dict[str, Any]:
        with self.lock:
            if self.state in ("AWAKE", "DROWSY", "RUBBING") or (self._thread and self._thread.is_alive()):
                return self.snapshot()
            self.error = None
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._capture_loop, name="vigilante-camera", daemon=True)
            self._thread.start()
        return self.snapshot()

    def pause(self) -> dict[str, Any]:
        self._stop_event.set()
        with self.lock:
            self.state = "PAUSED"
            self._clear_transient()
            self._frame = None
            self.condition.notify_all()
            thread = self._thread
        if thread and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=3)
        return self.snapshot()

    def reset(self) -> dict[str, Any]:
        with self.lock:
            self.alert_count = self.yawn_count = self.blink_count = self.rub_count = 0
            self._recent_yawns.clear()
            return self.snapshot()

    def configure(self, config: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            for key, value in config.items():
                if value is not None:
                    setattr(self, key, value)
            return self.snapshot()

    def wait_for_frame(self, last_id: int, timeout: float = 2.0) -> tuple[int, bytes | None, str]:
        with self.condition:
            self.condition.wait_for(
                lambda: self._frame_id != last_id or self.state not in ("AWAKE", "DROWSY", "RUBBING") or self._stop_event.is_set(),
                timeout=timeout,
            )
            return self._frame_id, self._frame, self.state

    def _clear_transient(self) -> None:
        self.ear = self.left_ear = self.right_ear = self.mar = None
        self.eyes_closed = False
        self.rubbing_detected = False
        self.hand_near_eye = False
        self.closed_duration = 0.0
        self.fps = 0.0
        self.face_detected = False
        self.landmark_count = 0
        self._eye_closed_at = self._mouth_open_at = None
        self._frequent_yawn_until = 0.0
        self._rubbing_until = 0.0
        self._rub_tracker.reset()
        self._last_face_points = None
        self._last_face_at = 0.0

    def _update_state(self, now: float) -> None:
        sustained_yawn = self._mouth_open_at is not None and now - self._mouth_open_at >= self.alarm_duration
        drowsy = self.closed_duration >= self.alarm_duration or sustained_yawn or now < self._frequent_yawn_until
        self.rubbing_detected = now < self._rubbing_until
        next_state = "DROWSY" if drowsy else "RUBBING" if self.rubbing_detected else "AWAKE"
        if next_state in ("DROWSY", "RUBBING") and next_state != self.state:
            self.alert_count += 1
        self.state = next_state

    def _update_signals(self, left_ear: float, right_ear: float, mar: float, now: float) -> None:
        # Dua mata harus tertutup; ambang buka sedikit lebih tinggi mengurangi
        # kedip status saat EAR berfluktuasi di dekat threshold.
        if self.hand_near_eye:
            closed = False
        elif self.eyes_closed:
            closed = left_ear < self.ear_threshold + 0.02 and right_ear < self.ear_threshold + 0.02
        else:
            closed = left_ear < self.ear_threshold and right_ear < self.ear_threshold
        if closed:
            if self._eye_closed_at is None:
                self._eye_closed_at = now
            self.closed_duration = now - self._eye_closed_at
        else:
            if self._eye_closed_at is not None:
                elapsed = now - self._eye_closed_at
                if 0.07 <= elapsed < self.alarm_duration:
                    self.blink_count += 1
            self._eye_closed_at = None
            self.closed_duration = 0.0
        self.eyes_closed = closed

        if mar > self.mar_threshold:
            if self._mouth_open_at is None:
                self._mouth_open_at = now
        elif self._mouth_open_at is not None:
            if now - self._mouth_open_at >= 1.0:
                self.yawn_count += 1
                self._recent_yawns.append(now)
                while self._recent_yawns and now - self._recent_yawns[0] > 60.0:
                    self._recent_yawns.popleft()
                if len(self._recent_yawns) >= 3:
                    self._frequent_yawn_until = now + 3.0
                    self._recent_yawns.clear()
            self._mouth_open_at = None

        self._update_state(now)

    def _capture_loop(self) -> None:
        cap = None
        mesh = None
        hands = None
        try:
            # DSHOW is preferred on Windows; the default backend works elsewhere.
            cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) if __import__("sys").platform == "win32" else cv2.VideoCapture(0)
            if not cap.isOpened():
                raise RuntimeError("Webcam tidak dapat dibuka. Periksa perangkat dan izin kamera Windows.")
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)
            mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False, max_num_faces=1, refine_landmarks=True,
                min_detection_confidence=0.5, min_tracking_confidence=0.5,
            )
            hands = mp.solutions.hands.Hands(
                static_image_mode=False, max_num_hands=2, model_complexity=0,
                min_detection_confidence=0.55, min_tracking_confidence=0.55,
            )
            with self.lock:
                if self._stop_event.is_set():
                    return
                self.state = "AWAKE"
            prev_frame_at = time.monotonic()
            frame_index = 0
            while not self._stop_event.is_set():
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError("Frame webcam tidak dapat dibaca.")
                now = time.monotonic()
                frame = cv2.flip(frame, 1)
                height, width = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                result = mesh.process(rgb)
                points = None
                if result.multi_face_landmarks:
                    landmarks = result.multi_face_landmarks[0].landmark
                    points = np.array([(point.x * width, point.y * height) for point in landmarks], dtype=np.float32)
                frame_index += 1
                candidate = None
                checked_hand = frame_index % 2 == 0
                if checked_hand:
                    hand_result = hands.process(rgb)
                    reference = points if points is not None else self._last_face_points if now - self._last_face_at <= 0.7 else None
                    if reference is not None and hand_result.multi_hand_landmarks:
                        candidate = find_hand_near_eye(reference, hand_result.multi_hand_landmarks, width, height, self._rub_tracker.target)
                with self.lock:
                    if self._stop_event.is_set():
                        break
                    self.frame_width, self.frame_height = width, height
                    self.fps = 1.0 / max(now - prev_frame_at, 0.001)
                    prev_frame_at = now
                    if checked_hand:
                        contact, rub_event = self._rub_tracker.update(candidate, now, self.rub_motion_threshold)
                        self.hand_near_eye = contact
                        if rub_event:
                            self.rub_count += 1
                            self._rubbing_until = now + 1.5
                        elif contact and self._rub_tracker.latched:
                            self._rubbing_until = max(self._rubbing_until, now + 0.5)
                    if points is not None:
                        self.face_detected = True
                        self.landmark_count = len(points)
                        self._last_face_points = points
                        self._last_face_at = now
                        self.left_ear, self.right_ear = calculate_ears(points)
                        self.ear = (self.left_ear + self.right_ear) / 2
                        self.mar = calculate_mar(points)
                        self._update_signals(self.left_ear, self.right_ear, self.mar, now)
                        if self.show_landmarks:
                            _draw_contours(frame, points, self.state)
                    else:
                        self.face_detected = False
                        self.landmark_count = 0
                        self.ear = self.left_ear = self.right_ear = self.mar = None
                        self.eyes_closed = False
                        self.closed_duration = 0.0
                        self._eye_closed_at = self._mouth_open_at = None
                        if now - self._last_face_at > 0.7:
                            self._rub_tracker.reset()
                            self.hand_near_eye = False
                            self._rubbing_until = 0.0
                        self._update_state(now)
                    state = self.state
                if state == "DROWSY":
                    cv2.rectangle(frame, (0, 0), (width, 42), (42, 42, 255), -1)
                    cv2.putText(frame, "DROWSINESS DETECTED - WAKE UP!", (12, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
                elif state == "RUBBING":
                    cv2.rectangle(frame, (0, 0), (width, 42), (0, 230, 255), -1)
                    cv2.putText(frame, "EYE RUBBING DETECTED - TAKE A BREAK!", (12, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 0, 0), 2)
                if candidate is not None and self.show_landmarks:
                    cv2.circle(frame, candidate[3], 9, (255, 219, 56), 2, cv2.LINE_AA)
                ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
                if ok:
                    with self.condition:
                        self._frame = encoded.tobytes()
                        self._frame_id += 1
                        self.condition.notify_all()
        except Exception as exc:
            with self.lock:
                if not self._stop_event.is_set():
                    self.error = str(exc)
                    self.state = "IDLE"
                    self._clear_transient()
                    self.condition.notify_all()
        finally:
            if hands is not None:
                hands.close()
            if mesh is not None:
                mesh.close()
            if cap is not None:
                cap.release()
            with self.lock:
                if self._stop_event.is_set():
                    self.state = "PAUSED"
                self._frame = None
                self.condition.notify_all()
