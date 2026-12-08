"""Vercel serverless entrypoint for the InferFlow gateway."""
from inferflow.gateway.app import app

__all__ = ["app"]
