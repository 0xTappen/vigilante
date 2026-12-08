import unittest

import numpy as np

from detector import DrowsinessDetector, PersonMonitor, associate_faces


def synthetic_face(cx: float, cy: float, closed: bool) -> np.ndarray:
    points = np.zeros((478, 2), dtype=np.float32)
    points[1] = cx, cy
    points[234], points[454] = (cx - 50, cy), (cx + 50, cy)
    points[10], points[152] = (cx, cy - 65), (cx, cy + 65)
    gap = 2 if closed else 4
    for corners, top, bottom in (
        ((33, 133), (160, 158), (144, 153)),
        ((362, 263), (385, 387), (380, 373)),
    ):
        left = cx - 30 if corners[0] == 33 else cx + 10
        right = left + 20
        points[corners[0]], points[corners[1]] = (left, cy - 10), (right, cy - 10)
        points[top[0]], points[bottom[0]] = (left + 5, cy - 10 - gap), (left + 5, cy - 10 + gap)
        points[top[1]], points[bottom[1]] = (right - 5, cy - 10 - gap), (right - 5, cy - 10 + gap)
    points[61], points[291] = (cx - 22, cy + 25), (cx + 22, cy + 25)
    for upper, lower in ((13, 14), (0, 17), (82, 87)):
        points[upper], points[lower] = (cx, cy + 24), (cx, cy + 27)
    return points


class MultiFaceTests(unittest.TestCase):
    def test_ids_survive_face_output_reordering(self):
        people = {}
        left = synthetic_face(150, 180, False)
        right = synthetic_face(450, 180, False)
        assigned, next_id = associate_faces(people, [left, right], 1.0, 1)
        for index, person in assigned.items():
            person.update([left, right][index], 1.0, settings(), False, None)
        reordered, _ = associate_faces(people, [right, left], 1.1, next_id)
        self.assertEqual(reordered[0].id, 2)
        self.assertEqual(reordered[1].id, 1)

    def test_id_survives_brief_detection_gap(self):
        people = {}
        face = synthetic_face(150, 180, False)
        assigned, next_id = associate_faces(people, [face], 1.0, 1)
        assigned[0].update(face, 1.0, settings(), False, None)
        shifted = synthetic_face(170, 185, False)
        assigned, _ = associate_faces(people, [shifted], 2.8, next_id)
        self.assertEqual(assigned[0].id, 1)

    def test_closure_is_separate_for_each_person(self):
        detector = DrowsinessDetector()
        detector.state = "AWAKE"
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        left = synthetic_face(150, 180, True)
        right = synthetic_face(450, 180, False)
        for tick in range(8):
            detector._process_faces([left, right], [], False, frame, 10.0 + tick * 0.2)
        detector._process_faces([right, left], [], False, frame, 11.6)
        snapshot = detector.snapshot()
        self.assertEqual(snapshot["face_count"], 2)
        self.assertEqual(snapshot["primary_person_id"], 1)
        self.assertEqual(snapshot["state"], "DROWSY")
        self.assertEqual(snapshot["people"][0]["state"], "DROWSY")
        self.assertEqual(snapshot["people"][1]["state"], "AWAKE")
        self.assertEqual(snapshot["alert_count"], 1)

    def test_missing_person_does_not_hold_global_alarm(self):
        detector = DrowsinessDetector()
        detector.state = "AWAKE"
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        left = synthetic_face(150, 180, True)
        right = synthetic_face(450, 180, False)
        for tick in range(9):
            detector._process_faces([left, right], [], False, frame, 10.0 + tick * 0.2)
        detector._process_faces([right], [], False, frame, 11.7)
        self.assertEqual(detector.snapshot()["state"], "AWAKE")
        self.assertEqual(detector.snapshot()["face_count"], 1)


def settings():
    return {"ear_threshold": 0.26, "mar_threshold": 0.60, "alarm_duration": 1.5, "rub_motion_threshold": 0.55}


if __name__ == "__main__":
    unittest.main()
