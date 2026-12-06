import unittest

from detector import DrowsinessDetector, EyeRubTracker


class EyeClosureTests(unittest.TestCase):
    def test_one_closed_eye_does_not_trigger(self):
        detector = DrowsinessDetector()
        detector.state = "AWAKE"
        detector._update_signals(0.18, 0.31, 0.1, 10.0)
        detector._update_signals(0.18, 0.31, 0.1, 12.0)
        self.assertFalse(detector.eyes_closed)
        self.assertEqual(detector.state, "AWAKE")

    def test_both_eyes_sustained_trigger_and_recover(self):
        detector = DrowsinessDetector()
        detector.state = "AWAKE"
        detector._update_signals(0.18, 0.20, 0.1, 10.0)
        detector._update_signals(0.18, 0.20, 0.1, 11.6)
        self.assertEqual(detector.state, "DROWSY")
        self.assertEqual(detector.alert_count, 1)
        detector._update_signals(0.31, 0.32, 0.1, 11.7)
        self.assertEqual(detector.state, "AWAKE")

    def test_hand_near_eye_suppresses_occlusion_false_alarm(self):
        detector = DrowsinessDetector()
        detector.state = "AWAKE"
        detector.hand_near_eye = True
        detector._update_signals(0.10, 0.11, 0.1, 10.0)
        detector._update_signals(0.10, 0.11, 0.1, 12.0)
        self.assertEqual(detector.state, "AWAKE")
        self.assertEqual(detector.closed_duration, 0.0)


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
