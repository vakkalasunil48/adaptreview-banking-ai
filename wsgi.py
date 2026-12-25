"""Production WSGI entry point for Gunicorn (Linux cloud) and Waitress (Windows)."""

from app import app, engine

engine.initialize()
