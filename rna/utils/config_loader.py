from pathlib import Path
import json
import os
import yaml
from rna.logger import GLOBAL_LOGGER as log
from rna.exception.custom_exception import ResearchAnalystException

def _project_root() -> Path:
    """Determine the absolute path of the project root directory."""
    return Path(__file__).resolve().parents[1]

def load_config(config_path: str | None = None) -> dict:
    """
    Load YAML configuration from a consistent project-level location.

    Priority:
        1. Explicit `config_path` argument (if provided)
        2. CONFIG_PATH environment variable
        3. Default path: <project_root>/config/configuration.yaml

    Args:
        config_path (str | None): Optional explicit config file path.

    Returns:
        dict: Parsed configuration dictionary.

    Raises:
        ResearchAnalystException: If config file missing or invalid.
    """
    try:
        env_path = os.getenv("CONFIG_PATH")

        if config_path is None:
            config_path = env_path or str(_project_root() / "config" / "configuration.yaml")

        path = Path(config_path)
        if not path.is_absolute():
            path = _project_root() / path

        if not path.exists():
            log.error("Configuration file not found", path=str(path))
            raise FileNotFoundError(f"Config file not found: {path}")

        with open(path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}

        top_keys = list(config.keys()) if isinstance(config, dict) else []
        log.info("Configuration loaded successfully", path=str(path), keys=top_keys)

        return config

    except Exception as e:
        log.error("Error loading configuration", error=str(e))
        raise ResearchAnalystException("Failed to load configuration file", e)
