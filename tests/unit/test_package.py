"""Smoke tests: the package installs, and every subpackage imports."""

import importlib
from importlib.metadata import version

import pytest

import mlscratch

SUBPACKAGES = [
    "classification",
    "clustering",
    "decomposition",
    "linear_models",
    "neural_networks",
    "optimisation",
]


def test_version_matches_package_metadata() -> None:
    assert mlscratch.__version__ == version("mlscratch")


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackage_imports_and_is_documented(name: str) -> None:
    module = importlib.import_module(f"mlscratch.{name}")
    assert module.__doc__
