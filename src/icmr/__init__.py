"""I-CMR starter package."""

from typing import Any

__all__ = ["ICMRModel"]


def __getattr__(name: str) -> Any:
	if name == "ICMRModel":
		from .model import ICMRModel

		return ICMRModel
	raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
