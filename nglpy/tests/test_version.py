"""Tests that nglpy reports the version of its installed distribution."""

from importlib.metadata import version

import nglpy


def test_version_matches_installed_metadata():
    assert nglpy.__version__ == version("nglpy")
