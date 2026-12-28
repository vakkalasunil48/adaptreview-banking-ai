"""Production WSGI entry point for Gunicorn (Linux cloud) and Waitress (Windows)."""

import os

# Keep OpenBLAS/malloc memory footprint small inside 512 MB cloud containers
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("MALLOC_ARENA_MAX", "2")

from app import app, engine

engine.initialize()
