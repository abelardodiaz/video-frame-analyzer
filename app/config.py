"""Application settings with pydantic-settings."""

from pathlib import Path
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    gemini_api_key: str = ""
    anthropic_api_key: str = ""
    api_900_key: str = ""
    scene_threshold: float = 0.2
    frame_batch_size: int = 8
    frame_scale_width: int = 768
    frame_max_count: int = 20
    output_dir: Path = Path("output")

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
    }


settings = Settings()
