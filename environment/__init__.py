"""MOSAIC — single integrated research package.

Modelling of Sequential Adaptive Interaction and Control: population
simulation, POMDP environment, PPO family, causal/belief controllers,
benchmark and experiment runners. There is no separate legacy package.
"""
from environment.environment import MosaicEnv
from environment.benchmark import SCENARIOS
from environment.types import ScenarioConfig

__all__ = ["MosaicEnv", "SCENARIOS", "ScenarioConfig"]
