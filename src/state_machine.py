import time
from enum import Enum

import numpy as np

from src.config import TimingConfig


class BabyStatus(Enum):
    UNKNOWN = "UNKNOWN"
    NOT_DETECTED = "NOT_DETECTED"
    ASLEEP = "ASLEEP"
    AWAKE = "AWAKE"
    CRYING = "CRYING"
    FACE_OBSTRUCTED = "FACE_OBSTRUCTED"
    EDGE_IMPACT = "EDGE_IMPACT"
    CAREGIVER_PRESENT = "CAREGIVER_PRESENT"
    STRANGER_ALERT = "STRANGER_ALERT"
    OUT_OF_CRIB = "OUT_OF_CRIB"
    HAZARD_ALERT = "HAZARD_ALERT"


class TemporalStateMachine:
    def __init__(self, timing: TimingConfig):
        self.timing = timing
        self.current_status = BabyStatus.UNKNOWN

        self.last_keypoints: np.ndarray | None = None
        self.last_movement_time: float = time.time()
        self.outside_crib_start: float | None = None
        self.none_detected_start: float | None = None
        self.crying_start: float | None = None

    def update(
        self,
        baby_box: tuple[int, int, int, int] | None,
        keypoints: np.ndarray | None,
        is_inside_crib: bool,
        has_hazard: bool,
        is_crying: bool = False,
        is_caregiver: bool = False,
        is_stranger: bool = False,
        is_impact: bool = False,
        is_face_obstructed: bool = False,
        impact_msg: str | None = None,
        obstruct_msg: str | None = None,
        person_name: str = "",
    ) -> tuple[BabyStatus, str | None]:
        now = time.time()
        alert_msg = None

        # priority 1: sharp hazard or fire detected
        if has_hazard:
            self.current_status = BabyStatus.HAZARD_ALERT
            return self.current_status, "CRITICAL: Hazard object detected near infant!"

        # priority 2: cradle rail impact / hitting
        if is_impact and impact_msg:
            self.current_status = BabyStatus.EDGE_IMPACT
            return self.current_status, impact_msg

        # priority 3: face obstruction / suffocation risk
        if is_face_obstructed and obstruct_msg:
            self.current_status = BabyStatus.FACE_OBSTRUCTED
            return self.current_status, obstruct_msg

        # priority 4: unauthorized stranger approaching cradle
        if is_stranger:
            self.current_status = BabyStatus.STRANGER_ALERT
            return (
                self.current_status,
                "SECURITY ALERT: Unrecognized person near cradle!",
            )

        # priority 5: verified caregiver present
        if is_caregiver:
            self.current_status = BabyStatus.CAREGIVER_PRESENT
            self.outside_crib_start = None
            self.none_detected_start = None
            return self.current_status, None

        # priority 6: missing infant from frame
        if baby_box is None:
            self.outside_crib_start = None
            self.last_keypoints = None
            self.crying_start = None
            if self.none_detected_start is None:
                self.none_detected_start = now
            elif (now - self.none_detected_start) >= 0.8:
                if self.current_status != BabyStatus.NOT_DETECTED:
                    alert_msg = "WARNING: Infant not detected in cradle area!"
                self.current_status = BabyStatus.NOT_DETECTED
            return self.current_status, alert_msg

        self.none_detected_start = None

        # priority 7: infant outside safe cradle boundary
        if not is_inside_crib:
            if self.outside_crib_start is None:
                self.outside_crib_start = now
            elif (now - self.outside_crib_start) >= self.timing.fall_alert_persistence:
                self.current_status = BabyStatus.OUT_OF_CRIB
                return (
                    self.current_status,
                    "WARNING: Infant is outside safe cradle boundary!",
                )
            return self.current_status, None
        else:
            self.outside_crib_start = None

        # priority 8: crying acoustic alert
        if is_crying:
            if self.crying_start is None:
                self.crying_start = now
            elif (now - self.crying_start) >= 1.0:
                if self.current_status != BabyStatus.CRYING:
                    alert_msg = "ALERT: Infant is crying!"
                self.current_status = BabyStatus.CRYING
                return self.current_status, alert_msg
        else:
            self.crying_start = None

        # priority 9: sleep vs wake motion tracking
        if keypoints is not None:
            upper_body_indices = [0, 1, 2, 5, 6]
            current_upper = keypoints[upper_body_indices, :2]

            if self.last_keypoints is not None:
                displacement = float(
                    np.mean(np.linalg.norm(current_upper - self.last_keypoints, axis=1))
                )

                if displacement > 6.0:
                    self.last_movement_time = now
                    if self.current_status not in (BabyStatus.AWAKE, BabyStatus.CRYING):
                        if self.current_status == BabyStatus.ASLEEP:
                            alert_msg = "INFO: Infant woke up."
                        self.current_status = BabyStatus.AWAKE
                else:
                    if (
                        now - self.last_movement_time
                    ) >= self.timing.sleep_inactivity_duration:
                        self.current_status = BabyStatus.ASLEEP
            else:
                if self.current_status in (BabyStatus.NOT_DETECTED, BabyStatus.UNKNOWN):
                    self.current_status = BabyStatus.AWAKE

            self.last_keypoints = current_upper

        return self.current_status, alert_msg
