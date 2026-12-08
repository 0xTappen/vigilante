"""Multi-person webcam detection, individual temporal state, MJPEG frames."""

from __future__ import annotations

import sys
import threading
import time
from collections import deque
from typing import Any

import cv2
import mediapipe as mp
import numpy as np

MAX_FACES = 4
EYES = ((33, 160, 158, 133, 153, 144), (362, 385, 387, 263, 373, 380))
EYE_CONTOURS = (
    (33, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144),
    (362, 385, 386, 387, 388, 466, 263, 374, 380, 381, 382, 398),
)
MOUTH_CONTOUR = (61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91)
INNER_MOUTH = (78, 81, 13, 312, 308, 317, 14, 87)
FINGERTIPS = (4, 8, 12, 16, 20)
COLORS = {"AWAKE": (102, 255, 0), "RUBBING": (0, 230, 255), "DROWSY": (42, 42, 255)}


def _distance(points: np.ndarray, a: int, b: int) -> float:
    return float(np.linalg.norm(points[a] - points[b]))


def calculate_ears(points: np.ndarray) -> tuple[float, float]:
    values = []
    for p1, p2, p3, p4, p5, p6 in EYES:
        width = _distance(points, p1, p4)
        values.append((_distance(points, p2, p6) + _distance(points, p3, p5)) / (2 * width) if width > 1 else 0.0)
    return values[0], values[1]


def calculate_ear(points: np.ndarray) -> float:
    return sum(calculate_ears(points)) / 2


def calculate_mar(points: np.ndarray) -> float:
    width = _distance(points, 61, 291)
    if width <= 1:
        return 0.0
    return sum(_distance(points, a, b) for a, b in ((13, 14), (0, 17), (82, 87))) / (3 * width)


def _face_position(points: np.ndarray) -> tuple[np.ndarray, float]:
    return points[1].copy(), _distance(points, 234, 454)


def find_hand_near_eye(
    face_points: np.ndarray, hand_landmarks: list[Any], width: int, height: int,
    preferred: tuple[int, int, int] | None = None,
) -> tuple[tuple[int, int, int], float, float, tuple[int, int]] | None:
    best = None
    best_score = float("inf")
    preferred_match = None
    for eye_index, (outer, _top1, _top2, inner, _bottom1, _bottom2) in enumerate(EYES):
        center = (face_points[outer] + face_points[inner]) / 2
        eye_width = _distance(face_points, outer, inner)
        if eye_width < 8:
            continue
        for hand_index, hand in enumerate(hand_landmarks):
            for tip_index in FINGERTIPS:
                tip = hand.landmark[tip_index]
                px, py = tip.x * width, tip.y * height
                nx, ny = (px - center[0]) / eye_width, (py - center[1]) / eye_width
                score = (nx / 0.85) ** 2 + (ny / 0.65) ** 2
                candidate = (eye_index, hand_index, tip_index), float(nx), float(ny), (int(px), int(py))
                if score <= 1 and score < best_score:
                    best_score, best = score, candidate
                if score <= 1 and candidate[0] == preferred:
                    preferred_match = candidate
    return preferred_match or best


class EyeRubTracker:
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

    def update(self, candidate: tuple | None, now: float, threshold: float) -> tuple[bool, bool]:
        if candidate is None:
            if self.last_contact is not None and now - self.last_contact > 0.25:
                self.reset()
            return False, False
        target, nx, ny, _pixel = candidate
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
        steps = [(b[1] - a[1], b[2] - a[2]) for a, b in zip(samples, samples[1:])]
        path = sum(float(np.hypot(dx, dy)) for dx, dy in steps if np.hypot(dx, dy) >= 0.035)
        displacement = float(np.hypot(samples[-1][1] - samples[0][1], samples[-1][2] - samples[0][2]))
        x_span = max(s[1] for s in samples) - min(s[1] for s in samples)
        y_span = max(s[2] for s in samples) - min(s[2] for s in samples)
        axis = 0 if x_span >= y_span else 1
        directions = [1 if step[axis] > 0 else -1 for step in steps if abs(step[axis]) >= 0.08]
        reversals = sum(a != b for a, b in zip(directions, directions[1:]))
        if path >= threshold and max(x_span, y_span) >= 0.22 and reversals >= 2 and displacement <= path * 0.70:
            self.latched = True
            return True, True
        return True, False


class PersonMonitor:
    """Independent eye, mouth, hand and counter state for one tracked face."""

    def __init__(self, person_id: int, points: np.ndarray, now: float) -> None:
        self.id = person_id
        self.center, self.face_width = _face_position(points)
        self.last_seen = now
        self.points = points
        self.visible = True
        self.state = "AWAKE"
        self.left_ear: float | None = None
        self.right_ear: float | None = None
        self.ear: float | None = None
        self.mar: float | None = None
        self.eyes_closed = False
        self.closed_duration = 0.0
        self.hand_near_eye = False
        self.rubbing_detected = False
        self.alert_count = 0
        self.blink_count = 0
        self.yawn_count = 0
        self.rub_count = 0
        self._eye_closed_at: float | None = None
        self._mouth_open_at: float | None = None
        self._recent_yawns: deque[float] = deque()
        self._frequent_yawn_until = 0.0
        self._rubbing_until = 0.0
        self.rub_tracker = EyeRubTracker()

    def mark_missing(self) -> None:
        self.visible = False
        self.ear = self.left_ear = self.right_ear = self.mar = None
        self.eyes_closed = False
        self.closed_duration = 0.0
        self.hand_near_eye = False
        self.rubbing_detected = False
        self._eye_closed_at = self._mouth_open_at = None
        self._rubbing_until = 0.0
        self.rub_tracker.reset()
        self.state = "AWAKE"

    def reset_counts(self) -> None:
        self.alert_count = self.blink_count = self.yawn_count = self.rub_count = 0
        self._recent_yawns.clear()

    def update(
        self, points: np.ndarray, now: float, settings: dict[str, float],
        hand_checked: bool, hand_candidate: tuple | None,
    ) -> None:
        self.points = points
        self.center, self.face_width = _face_position(points)
        self.last_seen = now
        self.visible = True
        if hand_checked:
            contact, rub_event = self.rub_tracker.update(hand_candidate, now, settings["rub_motion_threshold"])
            self.hand_near_eye = contact
            if rub_event:
                self.rub_count += 1
                self._rubbing_until = now + 1.5
            elif contact and self.rub_tracker.latched:
                self._rubbing_until = max(self._rubbing_until, now + 0.5)
        self.left_ear, self.right_ear = calculate_ears(points)
        self.ear = (self.left_ear + self.right_ear) / 2
        self.mar = calculate_mar(points)
        threshold = settings["ear_threshold"]
        if self.hand_near_eye:
            closed = False
        elif self.eyes_closed:
            closed = self.left_ear < threshold + 0.02 and self.right_ear < threshold + 0.02
        else:
            closed = self.left_ear < threshold and self.right_ear < threshold
        if closed:
            if self._eye_closed_at is None:
                self._eye_closed_at = now
            self.closed_duration = now - self._eye_closed_at
        else:
            if self._eye_closed_at is not None:
                elapsed = now - self._eye_closed_at
                if 0.07 <= elapsed < settings["alarm_duration"]:
                    self.blink_count += 1
            self._eye_closed_at = None
            self.closed_duration = 0.0
        self.eyes_closed = closed

        if self.mar > settings["mar_threshold"]:
            if self._mouth_open_at is None:
                self._mouth_open_at = now
        elif self._mouth_open_at is not None:
            if now - self._mouth_open_at >= 1.0:
                self.yawn_count += 1
                self._recent_yawns.append(now)
                while self._recent_yawns and now - self._recent_yawns[0] > 60:
                    self._recent_yawns.popleft()
                if len(self._recent_yawns) >= 3:
                    self._frequent_yawn_until = now + 3.0
                    self._recent_yawns.clear()
            self._mouth_open_at = None

        sustained_yawn = self._mouth_open_at is not None and now - self._mouth_open_at >= settings["alarm_duration"]
        drowsy = self.closed_duration >= settings["alarm_duration"] or sustained_yawn or now < self._frequent_yawn_until
        self.rubbing_detected = now < self._rubbing_until
        next_state = "DROWSY" if drowsy else "RUBBING" if self.rubbing_detected else "AWAKE"
        if next_state in ("DROWSY", "RUBBING") and next_state != self.state:
            self.alert_count += 1
        self.state = next_state

    def snapshot(self) -> dict[str, Any]:
        return {
            "id": self.id, "state": self.state,
            "ear": self.ear, "left_ear": self.left_ear, "right_ear": self.right_ear,
            "mar": self.mar, "eyes_closed": self.eyes_closed,
            "closed_duration": round(self.closed_duration, 2),
            "hand_near_eye": self.hand_near_eye,
            "rubbing_detected": self.rubbing_detected,
            "alert_count": self.alert_count, "blink_count": self.blink_count,
            "yawn_count": self.yawn_count, "rub_count": self.rub_count,
        }


def associate_faces(
    people: dict[int, PersonMonitor], faces: list[np.ndarray], now: float, next_id: int,
) -> tuple[dict[int, PersonMonitor], int]:
    """Greedy nearest-center assignment with a face-size gate; IDs are temporary."""
    available = {pid: person for pid, person in people.items() if now - person.last_seen <= 2.5}
    edges = []
    for face_index, points in enumerate(faces):
        center, width = _face_position(points)
        for pid, person in available.items():
            distance = float(np.linalg.norm(center - person.center))
            size_ratio = max(width, person.face_width) / max(1.0, min(width, person.face_width))
            gate = max(90.0, 1.2 * max(width, person.face_width))
            if distance <= gate and size_ratio <= 2.1:
                edges.append((distance / max(width, 1.0), face_index, pid))
    assigned: dict[int, PersonMonitor] = {}
    used_ids = set()
    for _score, face_index, pid in sorted(edges):
        if face_index not in assigned and pid not in used_ids:
            assigned[face_index] = people[pid]
            used_ids.add(pid)
    for face_index, points in enumerate(faces):
        if face_index not in assigned:
            person = PersonMonitor(next_id, points, now)
            people[next_id] = person
            assigned[face_index] = person
            next_id += 1
    return assigned, next_id


def assign_hands(
    assigned: dict[int, PersonMonitor], hands: list[Any], width: int, height: int,
) -> dict[int, tuple]:
    """Each detected hand is assigned to at most one nearest face."""
    candidates: dict[int, tuple[float, tuple]] = {}
    for hand_index, hand in enumerate(hands):
        best_person = None
        best_score = float("inf")
        best_candidate = None
        for person in assigned.values():
            preferred = person.rub_tracker.target
            preferred_local = (preferred[0], 0, preferred[2]) if preferred and preferred[1] == hand_index else None
            candidate = find_hand_near_eye(person.points, [hand], width, height, preferred_local)
            if candidate is None:
                continue
            target, nx, ny, pixel = candidate
            score = (nx / 0.85) ** 2 + (ny / 0.65) ** 2
            if score < best_score:
                best_score = score
                best_person = person.id
                best_candidate = ((target[0], hand_index, target[2]), nx, ny, pixel)
        if best_person is not None and best_candidate is not None:
            if best_person not in candidates or best_score < candidates[best_person][0]:
                candidates[best_person] = best_score, best_candidate
    return {pid: candidate for pid, (_score, candidate) in candidates.items()}


def _draw_person(frame: np.ndarray, person: PersonMonitor, candidate: tuple | None, show_landmarks: bool) -> None:
    points = person.points
    color = COLORS[person.state]
    if show_landmarks:
        for indices in (*EYE_CONTOURS, MOUTH_CONTOUR, INNER_MOUTH):
            polygon = points[list(indices)].astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(frame, [polygon], True, color, 2, cv2.LINE_AA)
            for x, y in polygon[:, 0]:
                cv2.circle(frame, (int(x), int(y)), 2, color, -1, cv2.LINE_AA)
    x1 = max(0, int(min(points[234, 0], points[454, 0]) - 15))
    x2 = min(frame.shape[1] - 1, int(max(points[234, 0], points[454, 0]) + 15))
    y1 = max(0, int(points[10, 1] - 12))
    y2 = min(frame.shape[0] - 1, int(points[152, 1] + 12))
    if x2 > x1 and y2 > y1:
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        label = f"P{person.id:02d} {person.state}"
        label_width = max(112, int(person.face_width))
        label_y = max(0, y1 - 27)
        cv2.rectangle(frame, (x1, label_y), (min(frame.shape[1] - 1, x1 + label_width), label_y + 26), color, -1)
        cv2.putText(frame, label, (x1 + 5, label_y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 2)
    if candidate is not None and show_landmarks:
        cv2.circle(frame, candidate[3], 9, (255, 219, 56), 2, cv2.LINE_AA)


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
        self.max_faces = MAX_FACES
        self.people: dict[int, PersonMonitor] = {}
        self._next_person_id = 1
        self.face_count = 0
        self.primary_person_id: int | None = None
        self.alert_count = self.blink_count = self.yawn_count = self.rub_count = 0
        self.fps = 0.0
        self.frame_width = self.frame_height = 0
        self._frame: bytes | None = None
        self._frame_id = 0
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            visible = sorted((person for person in self.people.values() if person.visible), key=lambda person: person.id)
            focus = self.people.get(self.primary_person_id) if self.primary_person_id is not None else None
            if focus is not None and not focus.visible:
                focus = None
            return {
                "state": self.state, "people": [person.snapshot() for person in visible],
                "face_count": self.face_count, "max_faces": self.max_faces,
                "primary_person_id": focus.id if focus else None,
                "ear": focus.ear if focus else None,
                "left_ear": focus.left_ear if focus else None,
                "right_ear": focus.right_ear if focus else None,
                "mar": focus.mar if focus else None,
                "eyes_closed": focus.eyes_closed if focus else False,
                "rubbing_detected": focus.rubbing_detected if focus else False,
                "hand_near_eye": focus.hand_near_eye if focus else False,
                "closed_duration": round(focus.closed_duration, 2) if focus else 0.0,
                "alert_count": self.alert_count, "blink_count": self.blink_count,
                "yawn_count": self.yawn_count, "rub_count": self.rub_count,
                "fps": round(self.fps, 1), "show_landmarks": self.show_landmarks,
                "ear_threshold": self.ear_threshold, "mar_threshold": self.mar_threshold,
                "alarm_duration": self.alarm_duration,
                "rub_motion_threshold": self.rub_motion_threshold,
                "face_detected": self.face_count > 0,
                "landmark_count": len(focus.points) if focus else 0,
                "frame_width": self.frame_width, "frame_height": self.frame_height,
                "error": self.error,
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
            self._clear_live()
            self._frame = None
            self.condition.notify_all()
            thread = self._thread
        if thread and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=3)
        return self.snapshot()

    def reset(self) -> dict[str, Any]:
        with self.lock:
            self.alert_count = self.blink_count = self.yawn_count = self.rub_count = 0
            for person in self.people.values():
                person.reset_counts()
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

    def _clear_live(self) -> None:
        self.people.clear()
        self._next_person_id = 1
        self.face_count = 0
        self.primary_person_id = None
        self.fps = 0.0

    def _settings(self) -> dict[str, float]:
        return {
            "ear_threshold": self.ear_threshold,
            "mar_threshold": self.mar_threshold,
            "alarm_duration": self.alarm_duration,
            "rub_motion_threshold": self.rub_motion_threshold,
        }

    def _process_faces(
        self, faces: list[np.ndarray], hand_landmarks: list[Any], hand_checked: bool,
        frame: np.ndarray, now: float,
    ) -> None:
        assigned, self._next_person_id = associate_faces(self.people, faces, now, self._next_person_id)
        for face_index, person in assigned.items():
            person.points = faces[face_index]
        matched_ids = {person.id for person in assigned.values()}
        for pid, person in list(self.people.items()):
            if pid not in matched_ids:
                person.mark_missing()
            if now - person.last_seen > 3.0:
                del self.people[pid]
        hands = assign_hands(assigned, hand_landmarks, frame.shape[1], frame.shape[0]) if hand_checked else {}
        settings = self._settings()
        for face_index, person in assigned.items():
            before = person.alert_count, person.blink_count, person.yawn_count, person.rub_count
            person.update(faces[face_index], now, settings, hand_checked, hands.get(person.id))
            after = person.alert_count, person.blink_count, person.yawn_count, person.rub_count
            self.alert_count += after[0] - before[0]
            self.blink_count += after[1] - before[1]
            self.yawn_count += after[2] - before[2]
            self.rub_count += after[3] - before[3]
            _draw_person(frame, person, hands.get(person.id), self.show_landmarks)
        visible = [person for person in assigned.values() if person.visible]
        self.face_count = len(visible)
        priority = {"DROWSY": 0, "RUBBING": 1, "AWAKE": 2}
        focus = min(visible, key=lambda person: (priority[person.state], -person.closed_duration, person.id)) if visible else None
        self.primary_person_id = focus.id if focus else None
        self.state = focus.state if focus else "AWAKE"
        if focus and focus.state in ("DROWSY", "RUBBING"):
            affected = [f"P{person.id:02d}" for person in visible if person.state == focus.state]
            color = COLORS[focus.state]
            text = f"{focus.state}: {', '.join(affected)} - TAKE A BREAK!"
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 42), color, -1)
            cv2.putText(frame, text, (12, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0) if focus.state == "RUBBING" else (255, 255, 255), 2)

    def _capture_loop(self) -> None:
        cap = mesh = hands = None
        try:
            cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(0)
            if not cap.isOpened():
                raise RuntimeError("Webcam tidak dapat dibuka. Periksa perangkat dan izin kamera Windows.")
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)
            mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False, max_num_faces=MAX_FACES, refine_landmarks=True,
                min_detection_confidence=0.5, min_tracking_confidence=0.5,
            )
            hands = mp.solutions.hands.Hands(
                static_image_mode=False, max_num_hands=4, model_complexity=0,
                min_detection_confidence=0.55, min_tracking_confidence=0.55,
            )
            with self.lock:
                if self._stop_event.is_set():
                    return
                self.state = "AWAKE"
            prev_frame_at = time.monotonic()
            frame_index = 0
            last_hands: list[Any] = []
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
                faces = [
                    np.array([(point.x * width, point.y * height) for point in face.landmark], dtype=np.float32)
                    for face in (result.multi_face_landmarks or [])
                ]
                frame_index += 1
                hand_checked = frame_index % 2 == 0
                if hand_checked:
                    hand_result = hands.process(rgb)
                    last_hands = list(hand_result.multi_hand_landmarks or [])
                with self.lock:
                    if self._stop_event.is_set():
                        break
                    self.frame_width, self.frame_height = width, height
                    self.fps = 1.0 / max(now - prev_frame_at, 0.001)
                    prev_frame_at = now
                    self._process_faces(faces, last_hands, hand_checked, frame, now)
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
                    self._clear_live()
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
