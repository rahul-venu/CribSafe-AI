import time

import cv2
import numpy as np

from src.audio_monitor import AudioMonitor
from src.camera import ThreadedCamera
from src.config import load_config
from src.detector import FrameDetections, InferenceEngine, PersonDetection
from src.face_engine import FaceEngine
from src.notifier import AlertDispatcher
from src.state_machine import BabyStatus, TemporalStateMachine
from src.tracker_zones import ZoneTracker


def draw_hud(
    frame: np.ndarray,
    cradle_polygon: list[tuple[int, int]],
    infant: PersonDetection | None,
    adults: list[tuple[PersonDetection, str]],
    hazards: list,
    status: BabyStatus,
    fps: float,
    is_safe: bool,
    is_crying: bool,
    rms: float,
) -> np.ndarray:
    annotated = frame.copy()

    # draw crib polygon: green if safe, red if alert
    zone_color = (0, 255, 0) if is_safe else (0, 0, 255)
    pts = np.array(cradle_polygon, np.int32).reshape((-1, 1, 2))
    cv2.polylines(annotated, [pts], isClosed=True, color=zone_color, thickness=2)

    # draw infant in cyan box
    if infant is not None:
        ix1, iy1, ix2, iy2 = infant.box
        cv2.rectangle(annotated, (ix1, iy1), (ix2, iy2), (255, 200, 0), 2)
        cv2.putText(
            annotated,
            "INFANT",
            (ix1, iy1 - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 200, 0),
            1,
        )

        # draw infant centroid
        cx, cy = int((ix1 + ix2) / 2), int((iy1 + iy2) / 2)
        cv2.circle(annotated, (cx, cy), 5, (255, 255, 0), -1)

        if infant.keypoints is not None:
            for kp in infant.keypoints:
                x, y, conf = kp
                if conf > 0.4:
                    cv2.circle(annotated, (int(x), int(y)), 3, (0, 255, 255), -1)

    # draw approaching adults (green for caregiver, red for stranger)
    for adult, identity in adults:
        ax1, ay1, ax2, ay2 = adult.box
        color = (0, 255, 128) if identity != "Stranger" else (0, 0, 255)
        cv2.rectangle(annotated, (ax1, ay1), (ax2, ay2), color, 2)
        cv2.putText(
            annotated,
            f"ADULT: {identity}",
            (ax1, ay1 - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
        )

    # draw hazards in red
    for hazard in hazards:
        hx1, hy1, hx2, hy2 = hazard.box
        cv2.rectangle(annotated, (hx1, hy1), (hx2, hy2), (0, 0, 255), 2)
        cv2.putText(
            annotated,
            f"{hazard.label} ({hazard.confidence:.2f})",
            (hx1, hy1 - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            1,
        )

    # top banner
    cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 40), (20, 20, 20), -1)
    status_colors = {
        BabyStatus.UNKNOWN: (100, 100, 100),
        BabyStatus.ASLEEP: (0, 255, 0),
        BabyStatus.AWAKE: (0, 200, 255),
        BabyStatus.CAREGIVER_PRESENT: (0, 255, 128),
        BabyStatus.NOT_DETECTED: (160, 160, 160),
        BabyStatus.CRYING: (0, 140, 255),
        BabyStatus.STRANGER_ALERT: (0, 0, 255),
        BabyStatus.OUT_OF_CRIB: (0, 0, 255),
        BabyStatus.HAZARD_ALERT: (0, 0, 255),
    }
    banner_color = status_colors.get(status, (255, 255, 255))
    mic_label = f"CRY DETECTED ({rms:.3f})" if is_crying else f"QUIET ({rms:.3f})"
    hud_text = f"STATE: {status.value} | FPS: {fps:.1f} | MIC: {mic_label}"
    cv2.putText(
        annotated, hud_text, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, banner_color, 2
    )

    return annotated


def run():
    config = load_config()

    cam = ThreadedCamera(config.source).start()
    audio = AudioMonitor().start()
    detector = InferenceEngine(config.models)
    face_engine = FaceEngine(
        config.faces.known_dir, config.faces.match_threshold, config.models.device
    )
    tracker = ZoneTracker(config.cradle_zone)
    state_machine = TemporalStateMachine(config.timing)
    notifier = AlertDispatcher(config.alerts)

    print("[SYSTEM READY] Disambiguation pipeline active.")
    prev_time = time.time()
    frame_counter = 0

    try:
        while True:
            grabbed, frame = cam.read()
            if not grabbed or frame is None:
                continue

            frame_counter += 1
            current_time = time.time()
            fps = (
                1.0 / (current_time - prev_time)
                if (current_time - prev_time) > 0
                else 0.0
            )
            prev_time = current_time

            detections = detector.infer(frame)
            crying_now, live_rms = audio.get_status()

            # separate persons into infant (inside crib) vs adults (outside crib)
            infant_candidate: PersonDetection | None = None
            adult_candidates: list[tuple[PersonDetection, str]] = []

            for person in detections.persons:
                centroid = tracker.get_centroid(person.box)
                is_in_crib = tracker.is_inside_crib(centroid)

                if is_in_crib and infant_candidate is None:
                    # primary person inside cradle zone is assigned as infant
                    infant_candidate = person
                else:
                    # person outside crib is treated as approaching adult
                    if frame_counter % 12 == 0:
                        bx1, by1, bx2, by2 = person.box
                        h, w, _ = frame.shape
                        crop = frame[
                            max(0, by1) : min(h, by2), max(0, bx1) : min(w, bx2)
                        ]
                        face_engine.request_identify(crop)

                    _, _, identity = face_engine.get_latest_status()
                    adult_candidates.append((person, identity))

            # extract flags for state machine
            is_caregiver = any(
                ident != "Stranger" and ident != "Unverified"
                for _, ident in adult_candidates
            )
            is_stranger = any(ident == "Stranger" for _, ident in adult_candidates)
            adult_name = adult_candidates[0][1] if adult_candidates else "None"

            # check hazard proximity against infant
            hazard_detected = False
            if infant_candidate is not None:
                for hazard in detections.hazards:
                    in_danger, _ = tracker.check_hazard_proximity(
                        infant_candidate.box, hazard.box
                    )
                    if in_danger:
                        hazard_detected = True
                        break

            # update state machine
            baby_box = infant_candidate.box if infant_candidate else None
            baby_kpts = infant_candidate.keypoints if infant_candidate else None
            is_inside = infant_candidate is not None

            current_status, alert_msg = state_machine.update(
                baby_box=baby_box,
                keypoints=baby_kpts,
                is_inside_crib=is_inside,
                has_hazard=hazard_detected,
                is_crying=crying_now,
                is_caregiver=is_caregiver,
                is_stranger=is_stranger,
                person_name=adult_name,
            )

            output_frame = draw_hud(
                frame=frame,
                cradle_polygon=config.cradle_zone,
                infant=infant_candidate,
                adults=adult_candidates,
                hazards=detections.hazards,
                status=current_status,
                fps=fps,
                is_safe=is_inside and not hazard_detected,
                is_crying=crying_now,
                rms=live_rms,
            )

            if alert_msg is not None:
                notifier.send_alert(
                    alert_key=current_status.value,
                    message=alert_msg,
                    frame=output_frame,
                )

            cv2.imshow("CribSafe AI - Feed", output_frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cam.stop()
        audio.stop()
        cv2.destroyAllWindows()
        print("[SYSTEM SHUTDOWN] Terminated cleanly.")


if __name__ == "__main__":
    run()
