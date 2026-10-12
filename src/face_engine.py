import threading
from pathlib import Path

import cv2
import numpy as np
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1
from PIL import Image


class FaceEngine:
    def __init__(
        self,
        known_dir: str = "known_faces",
        match_threshold: float = 0.55,
        device: str = "cuda:0",
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.threshold = match_threshold
        self.known_dir = Path(known_dir)

        # aligner and embedding network
        self.mtcnn = MTCNN(keep_all=False, select_largest=True, device=self.device)
        self.resnet = InceptionResnetV1(pretrained="vggface2").eval().to(self.device)

        # stores list of embeddings per person identity: {"Parent": [emb_front, emb_side, ...]}
        self.enrolled_profiles: dict[str, list[torch.Tensor]] = {}
        self._enroll_known_faces()

        self.is_busy = False
        self.latest_identity = "Unknown"
        self.latest_is_caregiver = False
        self.latest_is_stranger = False
        self.lock = threading.Lock()

    def _enroll_known_faces(self):
        self.known_dir.mkdir(parents=True, exist_ok=True)
        valid_exts = {".jpg", ".jpeg", ".png"}
        image_paths = [
            p for p in self.known_dir.iterdir() if p.suffix.lower() in valid_exts
        ]

        print(f"[FACE ENGINE] Enrolling caregivers from {self.known_dir}...")
        for img_path in image_paths:
            # extract base identity before underscore: parent_front.jpg -> Parent
            raw_name = img_path.stem.split("_")[0]
            identity = raw_name.capitalize()

            bgr = cv2.imread(str(img_path))
            if bgr is None:
                continue

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)

            face_tensor = self.mtcnn(pil_img)
            if face_tensor is not None:
                face_tensor = face_tensor.unsqueeze(0).to(self.device)
                with torch.no_grad():
                    embedding = self.resnet(face_tensor)

                if identity not in self.enrolled_profiles:
                    self.enrolled_profiles[identity] = []
                self.enrolled_profiles[identity].append(embedding)
                print(f" -> Enrolled {identity} angle from: {img_path.name}")

        for name, embs in self.enrolled_profiles.items():
            print(f"[FACE ENGINE] {name}: {len(embs)} reference angle(s) loaded.")

    def request_identify(self, frame_crop: np.ndarray):
        with self.lock:
            if self.is_busy or frame_crop.size == 0 or not self.enrolled_profiles:
                return
            self.is_busy = True

        crop_copy = frame_crop.copy()
        threading.Thread(
            target=self._async_worker, args=(crop_copy,), daemon=True
        ).start()

    def _async_worker(self, crop: np.ndarray):
        try:
            # add 20% margin to prevent tight facial cropping at steep angles
            h, w, _ = crop.shape
            pad_y, pad_x = int(h * 0.15), int(w * 0.15)
            padded = cv2.copyMakeBorder(
                crop, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_REPLICATE
            )

            rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)

            face_tensor = self.mtcnn(pil_img)
            if face_tensor is None:
                with self.lock:
                    self.latest_identity = "Unverified"
                    self.latest_is_caregiver = False
                    self.latest_is_stranger = False
                    self.is_busy = False
                return

            face_tensor = face_tensor.unsqueeze(0).to(self.device)
            with torch.no_grad():
                target_emb = self.resnet(face_tensor)

            best_identity = "Stranger"
            highest_sim = 0.0

            # evaluate against all enrolled angle embeddings for all caregivers
            for identity, angle_embs in self.enrolled_profiles.items():
                for enrolled_emb in angle_embs:
                    sim = torch.nn.functional.cosine_similarity(
                        target_emb, enrolled_emb
                    ).item()
                    if sim > highest_sim:
                        highest_sim = sim
                        if sim >= self.threshold:
                            best_identity = identity

            with self.lock:
                if highest_sim >= self.threshold:
                    self.latest_identity = best_identity
                    self.latest_is_caregiver = True
                    self.latest_is_stranger = False
                else:
                    self.latest_identity = "Stranger"
                    self.latest_is_caregiver = False
                    self.latest_is_stranger = True
        finally:
            with self.lock:
                self.is_busy = False

    def reset_status(self):
        with self.lock:
            self.latest_identity = "INFANT"
            self.latest_is_caregiver = False
            self.latest_is_stranger = False

    def get_latest_status(self) -> tuple[bool, bool, str]:
        with self.lock:
            return (
                self.latest_is_caregiver,
                self.latest_is_stranger,
                self.latest_identity,
            )
