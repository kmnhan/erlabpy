from __future__ import annotations

import typing

import numpy as np
import pytest
import xarray as xr

import erlab.interactive.imagetool.manager._widgets as manager_widgets

if typing.TYPE_CHECKING:
    import pathlib


@pytest.fixture
def isolated_workspace_notary(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path):
    """Use an independent set of signatures for each workspace test."""
    from erlab.interactive._code_trust import _application
    from erlab.interactive._code_trust._notary import CodeTrustNotary

    notary = CodeTrustNotary(tmp_path / "trust")
    monkeypatch.setattr(_application, "_application_code_trust_notary", lambda: notary)


@pytest.fixture
def unsigned_console_workspace(
    isolated_workspace_notary, tmp_path: pathlib.Path
) -> pathlib.Path:
    """Another test can sign the same console expression in a different file."""
    from tests.interactive.imagetool.manager.workspace._support import (
        _released_workspace,
    )

    return _released_workspace(tmp_path, "v3.30.1-console")


@pytest.fixture(scope="module")
def test_data() -> xr.DataArray:
    return xr.DataArray(
        np.arange(25).reshape((5, 5)),
        dims=["alpha", "eV"],
        coords={"alpha": np.arange(5), "eV": np.arange(5)},
    )


@pytest.fixture(autouse=True)
def isolated_recent_workspace_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> pathlib.Path:
    settings_path = tmp_path / "recent-workspaces.ini"
    monkeypatch.setenv(
        manager_widgets._MANAGER_SETTINGS_PATH_ENV_VAR,
        str(settings_path),
    )
    monkeypatch.setenv("ERLAB_EXTENSION_CATALOG", str(tmp_path / "extensions"))
    return settings_path
