import math
import time

import numpy as np


class ImpactDetector:
    def __init__(self, cradle_polygon: list[tuple[int, int]]):
        self.polygon = cradle_polygon
        self.last_head_pos: tuple[float, float] | None = None
        self.last_time: float = time.time()

        # velocity threshold in pixels per second
        self.impact_velocity_threshold = 420.0
        self.rail_proximity_margin = 35.0
        self.cooldown_period = 3.0
        self.last_impact_time = 0.0

    def _point_to_segment_distance(
        self, pt: tuple[float, float], p1: tuple[int, int], p2: tuple[int, int]
    ) -> float:
        # compute minimum euclidean distance from a point to a finite line segment
        px, py = pt
        x1, y1 = p1
        x2, y2 = p2
        dx, dy = x2 - x1, y2 - y1

        if dx == 0 and dy == 0:
            return math.hypot(px - x1, py - y1)

        t = max(
            0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / float(dx * dx + dy * dy))
        )
        proj_x = x1 + t * dx
        proj_y = y1 + t * dy
        return math.hypot(px - proj_x, py - proj_y)

    def _min_distance_to_rails(self, pt: tuple[float, float]) -> float:
        n = len(self.polygon)
        min_dist = float("inf")
        for i in range(n):
            p1 = self.polygon[i]
            p2 = self.polygon[(i + 1) % n]
            dist = self._point_to_segment_distance(pt, p1, p2)
            if dist < min_dist:
                min_dist = dist
        return min_dist

    def check_impact(self, keypoints: np.ndarray | None) -> tuple[bool, str | None]:
        now = time.time()
        dt = now - self.last_time
        self.last_time = now

        if keypoints is None or dt <= 0.0 or dt > 0.5:
            self.last_head_pos = None
            return False, None

        # extract nose/head keypoint (index 0)
        nose_conf = keypoints[0, 2]
        if nose_conf < 0.35:
            return False, None

        current_head = (float(keypoints[0, 0]), float(keypoints[0, 1]))

        if self.last_head_pos is not None:
            dx = current_head[0] - self.last_head_pos[0]
            dy = current_head[1] - self.last_head_pos[1]
            displacement = math.hypot(dx, dy)
            velocity = displacement / dt

            # check distance to nearest crib edge rail
            dist_to_rail = self._min_distance_to_rails(current_head)

            # trigger if high velocity occurs in immediate proximity to the crib boundary
            if (
                velocity > self.impact_velocity_threshold
                and dist_to_rail <= self.rail_proximity_margin
            ):
                if (now - self.last_impact_time) >= self.cooldown_period:
                    self.last_impact_time = now
                    self.last_head_pos = current_head
                    return (
                        True,
                        "WARNING: Rapid infant impact detected against cradle rail!",
                    )

        self.last_head_pos = current_head
        return False, None
