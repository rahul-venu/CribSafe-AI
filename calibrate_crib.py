from pathlib import Path

import cv2
import numpy as np
import yaml

from src.camera import ThreadedCamera
from src.config import load_config

# clicked corner points stored as [x, y]
clicked_points: list[list[int]] = []


def mouse_callback(event: int, x: int, y: int, flags: int, param: None):
    # record left mouse button clicks up to 4 corner coordinates
    if event == cv2.EVENT_LBUTTONDOWN:  # noqa: SIM102
        if len(clicked_points) < 4:
            clicked_points.append([int(x), int(y)])
            print(f"[POINT ADDED] Corner {len(clicked_points)}: ({x}, {y})")


def save_coordinates_to_config(
    points: list[list[int]], config_path: str = "configs/config.yaml"
):
    target_path = Path(config_path)
    if not target_path.exists():
        raise FileNotFoundError(f"Config file not found at: {config_path}")

    # load raw yaml content
    with open(target_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    # replace cradle polygon coordinates
    data["cradle_zone"] = points

    # write back updated yaml while preserving key order
    with open(target_path, "w", encoding="utf-8") as f:
        yaml.dump(data, f, sort_keys=False)

    print(f"\n[SAVED] Updated {config_path} with new cradle zone:")
    for i, pt in enumerate(points, 1):
        print(f"  Corner {i}: {pt}")


def run_calibration():
    config = load_config()
    cam = ThreadedCamera(config.source).start()

    window_name = "CribSafe AI - Zone Calibrator"
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_callback)

    print("[CALIBRATOR READY]")
    print(
        " -> Click 4 points in order: Top-Left, Top-Right, Bottom-Right, Bottom-Left."
    )
    print(" -> Press 'r' to Reset points.")
    print(" -> Press 's' to Save coordinates to config.yaml.")
    print(" -> Press 'q' to Cancel and Exit.")

    try:
        while True:
            grabbed, frame = cam.read()
            if not grabbed or frame is None:
                continue

            display_frame = frame.copy()

            # draw points and connecting lines as corners are selected
            for i, pt in enumerate(clicked_points):
                cv2.circle(display_frame, (pt[0], pt[1]), 6, (0, 255, 255), -1)
                cv2.putText(
                    display_frame,
                    f"P{i + 1}",
                    (pt[0] + 8, pt[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 255),
                    1,
                )

            # draw connecting polygon once 2 or more points exist
            if len(clicked_points) >= 2:
                poly_pts = np.array(clicked_points, dtype=np.int32).reshape((-1, 1, 2))
                is_closed = len(clicked_points) == 4
                poly_color = (0, 255, 0) if is_closed else (0, 165, 255)
                cv2.polylines(
                    display_frame,
                    [poly_pts],
                    isClosed=is_closed,
                    color=poly_color,
                    thickness=2,
                )

            # top instruction hud banner
            cv2.rectangle(
                display_frame, (0, 0), (display_frame.shape[1], 40), (20, 20, 20), -1
            )
            status_msg = (
                f"Points: {len(clicked_points)}/4 | [r] Reset | [s] Save | [q] Exit"
            )
            cv2.putText(
                display_frame,
                status_msg,
                (12, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
            )

            cv2.imshow(window_name, display_frame)

            key = cv2.waitKey(1) & 0xFF

            # reset points
            if key == ord("r"):
                clicked_points.clear()
                print("[RESET] All points cleared. Click again.")

            # save and exit if 4 points are set
            elif key == ord("s"):
                if len(clicked_points) == 4:
                    save_coordinates_to_config(clicked_points)
                    break
                else:
                    print(
                        f"[ERROR] Must select exactly 4 points. Currently have {len(clicked_points)}."
                    )

            # exit without saving
            elif key in (ord("q"), 27):
                print("[CANCELLED] Exited without saving.")
                break

    finally:
        cam.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run_calibration()
