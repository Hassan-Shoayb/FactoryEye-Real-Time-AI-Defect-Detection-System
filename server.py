"""Compatibility entry point for deployments that start ``server:app``."""

from api.main import app

__all__ = ["app"]
