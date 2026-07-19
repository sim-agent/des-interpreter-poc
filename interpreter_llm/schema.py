"""Schema and runtime settings."""

from __future__ import annotations

import os
from typing import Any, Dict, Type

from pydantic import BaseModel, ConfigDict, Field


FIXED_RANDOM_SEED = 42


class DESConfig(BaseModel):
    """Validated call-centre DES configuration."""

    model_config = ConfigDict(extra="forbid") # this means agent is not allowed to invent new parameters.

    n_operators: int = Field(default=13, ge=1, le=100, description="Number of call operator staff on duty.")
    n_nurses: int = Field(default=10, ge=1, le=50, description="Number of nurse staff on duty.")
    mean_iat: float = Field(default=0.6, ge=0.1, le=10.0, description="Mean inter-arrival time in minutes.")
    call_low: float = Field(default=5.0, ge=1.0, le=30.0, description="Low bound for call duration in minutes.")
    call_mode: float = Field(default=7.0, ge=1.0, le=30.0, description="Mode for triangular call duration distribution in minutes.")
    call_high: float = Field(default=10.0, ge=1.0, le=30.0, description="High bound for call duration in minutes.")
    callback_prob: float = Field(default=0.4, ge=0.0, le=1.0, description="Probability that a nurse callback is required.")
    nurse_consult_low: float = Field(default=10.0, ge=5.0, le=60.0, description="Low bound for nurse consult duration in minutes.")
    nurse_consult_high: float = Field(default=20.0, ge=5.0, le=60.0, description="High bound for nurse consult duration in minutes.")
    random_seed: int = Field(default=FIXED_RANDOM_SEED, ge=0, le=999999, description="Random seed for reproducibility.")
    run_length: int = Field(default=1000, ge=100, le=86400, description="Simulation run length in minutes.")


def des_schema_from_model(model: Type[BaseModel] = DESConfig) -> Dict[str, Dict[str, Any]]:
    """Build the legacy schema dictionary from the Pydantic model metadata."""

    properties = model.model_json_schema()["properties"]
    out: Dict[str, Dict[str, Any]] = {}
    for name, prop in properties.items():
        out[name] = {
            "type": "int" if prop.get("type") == "integer" else "float",
            "default": prop["default"],
            "minimum": prop["minimum"],
            "maximum": prop["maximum"],
            "description": prop.get("description", ""),
        }
    return out


DES_SCHEMA = des_schema_from_model() # This creates schema dictionary from the new Pydantic model.

MAX_TURNS = 8 # This limits how many back-and-forth turns the agent can do in one session.

MAX_CLARIFICATION_TURNS = 2

DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "qwen3-coder:480b")

def env_model_list(name: str, default: list[str]) -> list[str]:
    """Read a comma-separated model list from the .env file, otherwise the defaults from EVAL_MODELS """

    value = os.getenv(name, "")
    models = [x.strip() for x in value.split(",") if x.strip()]
    return models or default


EVAL_MODELS = env_model_list(
    "EVAL_MODELS",
    [
        "qwen3-coder:480b",
        "nemotron-3-ultra", # 550 billion parameter
        "devstral-2:123b",
    ],
)
