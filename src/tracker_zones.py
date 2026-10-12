import math

import cv2
import numpy as np


class ZoneTracker:
    def __init__(self, cradle_polygon: list[tuple[int, int]]):
        self.cradle_contour = np.array(cradle_polygon, dtype=np.int32).reshape(
            (-1, 1, 2)
        )

    @staticmethod
    def get_centroid(box: tuple[int, int, int, int]) -> tuple[int, int]:
        x1, y1, x2, y2 = box
        return int((x1 + x2) / 2), int((y1 + y2) / 2)

    def is_inside_crib(self, point: tuple[int, int]) -> bool:
        dist = cv2.pointPolygonTest(
            self.cradle_contour, (float(point[0]), float(point[1])), measureDist=False
        )
        return dist >= 0

    @staticmethod
    def calculate_distance(pt1: tuple[int, int], pt2: tuple[int, int]) -> float:
        return math.hypot(pt2[0] - pt1[0], pt2[1] - pt1[1])

    def check_hazard_proximity(
        self,
        baby_box: tuple[int, int, int, int],
        hazard_box: tuple[int, int, int, int],
        scale_factor: float = 0.85,
    ) -> tuple[bool, float]:
        bx1, by1, bx2, by2 = baby_box
        baby_width = bx2 - bx1
        baby_height = by2 - by1

        # scale danger threshold by bounding box diagonal to adapt to camera distance
        box_diagonal = math.hypot(baby_width, baby_height)
        adaptive_threshold_px = max(90.0, box_diagonal * scale_factor)

        baby_center = self.get_centroid(baby_box)
        hazard_center = self.get_centroid(hazard_box)
        dist = self.calculate_distance(baby_center, hazard_center)

        return dist <= adaptive_threshold_px, dist
