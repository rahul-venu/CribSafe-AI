from dataclasses import dataclass

import numpy as np
import torch
from ultralytics import YOLO

from src.config import ModelConfig


@dataclass
class Detection:
    box: tuple[int, int, int, int]
    confidence: float
    class_id: int
    label: str


@dataclass
class PersonDetection:
    box: tuple[int, int, int, int]
    keypoints: np.ndarray | None
    confidence: float


@dataclass
class FrameDetections:
    persons: list[PersonDetection]
    hazards: list[Detection]


class InferenceEngine:
    def __init__(self, config: ModelConfig):
        self.device = config.device if torch.cuda.is_available() else "cpu"
        self.conf = config.confidence_threshold

        # load yolo11s pose model
        self.pose_model = YOLO(config.pose_weights).to(self.device)
        self.hazard_model = YOLO(config.hazard_weights).to(self.device)

        self.active_hazard_labels = {
            "smoke",
            "small-fire",
            "big-fire",
            "candle",
            "lighter",
            "bat lua",
            "knife",
            "scissors",
        }

        self.hazard_class_ids: set[int] = {
            cls_id
            for cls_id, name in self.hazard_model.names.items()
            if name.lower() in self.active_hazard_labels
        }

    def infer(self, frame: np.ndarray) -> FrameDetections:
        # 1. extract all people and keypoints
        pose_res = self.pose_model(
            frame, conf=self.conf, verbose=False, device=self.device
        )[0]

        detected_persons: list[PersonDetection] = []
        if len(pose_res.boxes) > 0:
            for i, b in enumerate(pose_res.boxes):
                coords = b.xyxy[0].cpu().numpy().astype(int)
                conf = float(b.conf[0].item())
                kpts = None
                if pose_res.keypoints is not None and len(pose_res.keypoints.data) > i:
                    kpts = pose_res.keypoints.data[i].cpu().numpy()

                detected_persons.append(
                    PersonDetection(
                        box=(coords[0], coords[1], coords[2], coords[3]),
                        keypoints=kpts,
                        confidence=conf,
                    )
                )

        # 2. extract hazards and log detections to terminal
        hazard_res = self.hazard_model(
            frame, conf=self.conf, verbose=False, device=self.device
        )[0]
        detected_hazards: list[Detection] = []

        if len(hazard_res.boxes) > 0:
            for b in hazard_res.boxes:
                cls_id = int(b.cls[0].item())
                if cls_id in self.hazard_class_ids:
                    raw_label = self.hazard_model.names.get(
                        cls_id, f"obj_{cls_id}"
                    ).lower()
                    display_label = "lighter" if raw_label == "bat lua" else raw_label
                    conf = float(b.conf[0].item())
                    coords = b.xyxy[0].cpu().numpy().astype(int)

                    detected_hazards.append(
                        Detection(
                            box=(coords[0], coords[1], coords[2], coords[3]),
                            confidence=conf,
                            class_id=cls_id,
                            label=display_label,
                        )
                    )

                    # terminal feedback for active hazard tracking
                    print(
                        f"[HAZARD DETECTED] {display_label.upper()} | Conf: {conf:.2f}"
                    )

        return FrameDetections(persons=detected_persons, hazards=detected_hazards)
