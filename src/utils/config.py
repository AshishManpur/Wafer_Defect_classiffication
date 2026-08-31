
import yaml
from pathlib import Path

def load_config(config_path: str):
    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path.resolve()}")

    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    return cfg
