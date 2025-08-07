"""
This module contains loading functions for configuration.
"""

import tomllib
from typing import Any

from zoterorag.schemas.configs import (
    AppConfig,
    MongoDBConfig,
    OllamaConfig,
    RAGConfig,
    ZoteroSettings,
)


def load_config(path: str) -> dict[str, Any]:
    """
    Load the configuration from the TOML file.

    Args:
        path: Path to the TOML configuration file

    Returns:
        Dictionary containing all configuration objects
    """
    with open(path, "rb") as f:
        config = tomllib.load(f)

    configs = {}
    for section, data in config.items():
        match section:
            case "zotero":
                configs["zotero"] = ZoteroSettings(**data)
            case "rag":
                configs["rag"] = RAGConfig(**data)
            case "mongodb":
                configs["mongodb"] = MongoDBConfig(**data)
            case "ollama":
                configs["ollama"] = OllamaConfig(**data)
            case "app":
                configs["app"] = AppConfig(**data)
            case _:
                raise ValueError(f"Unknown configuration section: {section}")

    return configs
