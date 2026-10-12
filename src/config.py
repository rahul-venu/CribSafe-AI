from dataclasses import dataclass
import os
from pathlib import Path
from dotenv import load_dotenv
import yaml

# load .env file into environment if present
load_dotenv()


@dataclass(frozen=True)
class ModelConfig:
    pose_weights: str
    hazard_weights: str
    confidence_threshold: float
    device: str


@dataclass(frozen=True)
class TimingConfig:
    sleep_inactivity_duration: float
    wake_movement_duration: float
    edge_proximity_cooldown: float
    fall_alert_persistence: float


@dataclass(frozen=True)
class FaceConfig:
    known_dir: str
    match_threshold: float


@dataclass(frozen=True)
class AlertConfig:
    telegram_enabled: bool
    bot_token: str
    chat_id: str


@dataclass(frozen=True)
class AppConfig:
    source: str | int
    models: ModelConfig
    cradle_zone: list[tuple[int, int]]
    timing: TimingConfig
    faces: FaceConfig
    alerts: AlertConfig


def load_config(config_path: str = "configs/config.yaml") -> AppConfig:
    target_path = Path(config_path)
    if not target_path.exists():
        raise FileNotFoundError(f"Missing configuration at {config_path}")

    with open(target_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    # env variables override yaml to prevent leaking credentials
    alerts_raw = raw.get("alerts", {})
    env_token = os.getenv("TELEGRAM_BOT_TOKEN") or alerts_raw.get("bot_token", "")
    env_chat = os.getenv("TELEGRAM_CHAT_ID") or alerts_raw.get("chat_id", "")
    env_enabled_str = os.getenv("TELEGRAM_ENABLED")
    env_enabled = (
        (env_enabled_str.lower() == "true")
        if env_enabled_str
        else alerts_raw.get("telegram_enabled", False)
    )

    alert_conf = AlertConfig(
        telegram_enabled=env_enabled, bot_token=env_token, chat_id=env_chat
    )

    face_raw = raw.get("faces", {})
    face_conf = FaceConfig(
        known_dir=face_raw.get("known_dir", "known_faces"),
        match_threshold=face_raw.get("match_threshold", 0.55),
    )

    return AppConfig(
        source=raw["source"],
        models=ModelConfig(**raw["models"]),
        cradle_zone=[(pt[0], pt[1]) for pt in raw["cradle_zone"]],
        timing=TimingConfig(**raw["timing"]),
        faces=face_conf,
        alerts=alert_conf,
    )
