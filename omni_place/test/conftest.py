"""Moveit_wrapper/test/conftest.py."""

import multiprocessing

multiprocessing.set_start_method('spawn', force=True)
