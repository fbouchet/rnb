"""
RnB Framework for LLM Agents - Core Library

A Python implementation of the Rational and Behavioral (RnB) framework
for creating LLM agents with consistent, controllable, and explainable
personality-driven behavior.

Quick Start:
    from rnb import RnBAgent
    
    # Create agent with personality from adjectives
    agent = RnBAgent.create(
        agent_id="tutor_001",
        adjectives=["organized", "friendly", "thorough"]
    )
    
    # Generate personality-consistent response
    response = agent.respond("Explain how recursion works")
    
    # Update dynamic state
    agent.update_mood(energy=-0.1)

For custom configuration:
    from rnb import RnBAgent, RnBConfig
    
    config = RnBConfig.from_yaml("config/rnb_config.yaml")
    agent = RnBAgent.create("my_agent", adjectives=["creative"], config=config)

Reference:
    - Bouchet & Sansonnet (2009-2013), RnB Framework papers, LIMSI-CNRS
    - Project: https://github.com/fbouchet/rnb
"""

__version__ = "0.1.0"

# Core facade - main entry point for most users
from .agent import RnBAgent
from .config import RnBConfig

# Re-export commonly used types for convenience
from .personality import Trait, MoodDimension, AffectDimension

__all__ = [
    # Version
    "__version__",
    # Core facade
    "RnBAgent",
    "RnBConfig",
    # Common types
    "Trait",
    "MoodDimension",
    "AffectDimension",
]