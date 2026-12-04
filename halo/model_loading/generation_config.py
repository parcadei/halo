"""Read generation settings without loading model implementations."""

import os

from transformers import GenerationConfig


def find_generation_config(model_name_or_path: str, *, revision: str | None = None) -> GenerationConfig | None:
    """Read the checkpoint's generation settings. Raise on an unreadable local file rather than losing its stops."""
    try:
        return GenerationConfig.from_pretrained(model_name_or_path, revision=revision)
    except OSError:
        if os.path.isfile(os.path.join(model_name_or_path, "generation_config.json")):
            raise
        return None
