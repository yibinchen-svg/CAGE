"""Configuration loading for the project."""

from pathlib import Path

from yacs.config import CfgNode

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "defaults.yml"


def load_config(path=None):
    """Return the project configuration as a yacs ``CfgNode``.

    ``path`` overrides the default ``configs/defaults.yml``; it is mostly useful
    for experiments that need their own data roots.
    """
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with open(config_path, "r") as handle:
        return CfgNode.load_cfg(handle)
