import threading
import time

import cv2
import numpy as np
import requests

from src.config import AlertConfig


class AlertDispatcher:
    def __init__(self, config: AlertConfig):
        self.enabled = config.telegram_enabled
        self.bot_token = config.bot_token
        self.chat_id = config.chat_id

        self.cooldown_seconds = 12.0
        self.last_sent: dict[str, float] = {}

    def send_alert(self, alert_key: str, message: str, frame: np.ndarray | None = None):
        now = time.time()
        last_dispatch = self.last_sent.get(alert_key, 0.0)

        # drop alert if within cooldown interval
        if (now - last_dispatch) < self.cooldown_seconds:
            return

        self.last_sent[alert_key] = now
        print(f"\n[ALERT DISPATCHED] -> {message}")

        if self.enabled and self.bot_token and self.chat_id:
            # copy frame to avoid race conditions with next frame write
            frame_copy = frame.copy() if frame is not None else None
            # spawn background thread so network io never freezes video pipeline
            worker = threading.Thread(
                target=self._dispatch_worker, args=(message, frame_copy), daemon=True
            )
            worker.start()

    def _dispatch_worker(self, message: str, frame: np.ndarray | None):
        if frame is not None:
            endpoint = f"https://api.telegram.org/bot{self.bot_token}/sendPhoto"
            success, buffer = cv2.imencode(
                ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85]
            )
            if success:
                files = {
                    "photo": ("alert_snapshot.jpg", buffer.tobytes(), "image/jpeg")
                }
                data = {
                    "chat_id": self.chat_id,
                    "caption": f"🚨 *[CribSafe AI]*\n{message}",
                    "parse_mode": "Markdown",
                }
                try:
                    requests.post(endpoint, data=data, files=files, timeout=6.0)
                    return
                except Exception as e:
                    print(f"[TELEGRAM ERROR] Photo upload failed: {e}")

        # fallback to plain text if photo fails or none supplied
        endpoint = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
        payload = {
            "chat_id": self.chat_id,
            "text": f"🚨 *[CribSafe AI]*\n{message}",
            "parse_mode": "Markdown",
        }
        try:
            requests.post(endpoint, data=payload, timeout=4.0)
        except Exception as e:
            print(f"[TELEGRAM ERROR] Text alert failed: {e}")
