"""Lightweight stdlib-only helpers shared across Bellbird build and export tooling.

Modules in this package MUST remain free of third-party dependencies so
`scripts/build-apk.py`, `scripts/bbpack.py`, `scripts/gen_soc_arches_header.py`,
and `scripts/release_catalog.py` stay runnable with Python 3.11+ stdlib alone.
"""
