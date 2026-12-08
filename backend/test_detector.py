import unittest

from detector import EyeRubTracker, PersonMonitor
from test_multiface import settings, synthetic_face


class EyeClosureTests(unittest.TestCase):
    def test_one_closed_eye_does_not_trigger(self):
        points = synthetic_face(150, 180, True)
        open_points = synthetic_face(150, 180, False)
        for index in (362, 385, 387, 263, 373, 380):
            points[index] = open_points[index]
        person = PersonMonitor(1, points, 10.0)
        person.update(points, 10.0, settings(), False, None)
        person.update(points, 12.0, settings(), False, None)
        self.assertFalse(person.eyes_closed)
        self.assertEqual(person.state, "AWAKE")

    def test_both_eyes_sustained_trigger_and_recover(self):
        closed = synthetic_face(150, 180, True)
        person = PersonMonitor(1, closed, 10.0)
        person.update(closed, 10.0, settings(), False, None)
        person.update(closed, 11.6, settings(), False, None)
        self.assertEqual(person.state, "DROWSY")
        self.assertEqual(person.alert_count, 1)
        person.update(synthetic_face(150, 180, False), 11.7, settings(), False, None)
        self.assertEqual(person.state, "AWAKE")

    def test_hand_near_eye_suppresses_occlusion_false_alarm(self):
        closed = synthetic_face(150, 180, True)
        person = PersonMonitor(1, closed, 10.0)
        person.hand_near_eye = True
        person.update(closed, 10.0, settings(), False, None)
        person.update(closed, 12.0, settings(), False, None)
        self.assertEqual(person.state, "AWAKE")
        self.assertEqual(person.closed_duration, 0.0)


class EyeRubTests(unittest.TestCase):
    @staticmethod
    def candidate(x):
        return (0, 0, 8), x, 0.0, (100, 100)

    def test_still_finger_is_not_rubbing(self):
        tracker = EyeRubTracker()
        events = [tracker.update(self.candidate(0.1), n * 0.2, 0.55)[1] for n in range(7)]
        self.assertFalse(any(events))

    def test_small_landmark_jitter_is_not_rubbing(self):
        tracker = EyeRubTracker()
        jitter = (0.02, -0.03, 0.04, -0.02, 0.03, -0.04, 0.02, -0.01, 0.03)
        events = [tracker.update(self.candidate(x), n * 0.15, 0.55)[1] for n, x in enumerate(jitter)]
        self.assertFalse(any(events))

    def test_one_way_motion_is_not_rubbing(self):
        tracker = EyeRubTracker()
        events = [tracker.update(self.candidate(x), n * 0.2, 0.55)[1] for n, x in enumerate((0.0, 0.15, 0.3, 0.45, 0.6))]
        self.assertFalse(any(events))

    def test_back_and_forth_motion_counts_once(self):
        tracker = EyeRubTracker()
        events = [tracker.update(self.candidate(x), n * 0.2, 0.55)[1] for n, x in enumerate((0.0, 0.3, 0.0, -0.3, 0.0, 0.3))]
        self.assertEqual(sum(events), 1)
        tracker.update(None, 2.0, 0.55)
        self.assertFalse(tracker.latched)


if __name__ == "__main__":
    unittest.main()
