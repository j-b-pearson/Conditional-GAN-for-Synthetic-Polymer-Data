"""Trivial smoke test: the package imports and exposes its version.

Confirms the editable install and package tree are wired up correctly. Replaced in
substance by the real unit tests as the model/loss code lands.
"""

import cgan_polymer


def test_package_imports_and_has_version() -> None:
    """The top-level package imports and exposes a version string."""
    assert isinstance(cgan_polymer.__version__, str)
    assert cgan_polymer.__version__
