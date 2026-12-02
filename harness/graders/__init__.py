"""Deterministic grading. These modules never invoke the model under evaluation."""

from harness.graders.checkpoints import grade

__all__ = ["grade"]
