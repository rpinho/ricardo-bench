"""SOCCER-BENCH v1 deterministic 3D physics AI soccer arena."""

from .physics import (
    Ball,
    MatchConfig,
    MatchEngine,
    MatchResult,
    Player,
    TeamTelemetry,
    make_config,
)
from .sandbox import SandboxError, SandboxViolation, SandboxedController, validate_controller_source

__all__ = [
    "Ball",
    "MatchConfig",
    "MatchEngine",
    "MatchResult",
    "Player",
    "TeamTelemetry",
    "make_config",
    "SandboxError",
    "SandboxViolation",
    "SandboxedController",
    "validate_controller_source",
]
