"""Portable training defaults for the two short VISOR demos."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TrainConfig:
    hidden: int = 32
    batch_size: int = 32
    epochs: int = 50
    learning_rate: float = 0.003
    patience: int = 10
    seed: int = 42
