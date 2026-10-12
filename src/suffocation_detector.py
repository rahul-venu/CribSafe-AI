import time

import numpy as np


class SuffocationDetector:
    def __init__(self, persistence_seconds: float = 3.5):
        self.persistence = persistence_seconds
        self.obstruction_start: float | None = None
        self.last_alert_time = 0.0
        self.cooldown = 10.0

    def check_face_obstruction(
        self, keypoints: np.ndarray | None
    ) -> tuple[bool, str | None]:
        now = time.time()
        if keypoints is None:
            self.obstruction_start = None
            return False, None

        # indices: 0: nose, 1: left_eye, 2: right_eye, 5: left_shoulder, 6: right_shoulder
        facial_confs = keypoints[[0, 1, 2], 2]
        shoulder_confs = keypoints[[5, 6], 2]

        mean_face_conf = float(np.mean(facial_confs))
        mean_shoulder_conf = float(np.mean(shoulder_confs))

        # condition: body/torso is clearly visible, but face is occluded by blanket or mattress
        is_face_covered = (mean_shoulder_conf > 0.45) and (mean_face_conf < 0.20)

        if is_face_covered:
            if self.obstruction_start is None:
                self.obstruction_start = now
            elif (now - self.obstruction_start) >= self.persistence:
                if (now - self.last_alert_time) >= self.cooldown:
                    self.last_alert_time = now
                    return (
                        True,
                        "CRITICAL: Infant face obstructed! Possible suffocation hazard.",
                    )
        else:
            self.obstruction_start = None

        return False, None
