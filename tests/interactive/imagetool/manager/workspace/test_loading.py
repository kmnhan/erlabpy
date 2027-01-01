import datetime
import hashlib
import json
import logging
import os
import pathlib
import shutil
import subprocess
import sys
import types
import typing
import weakref
from collections.abc import Callable, Mapping

import h5py
import numpy as np
import pyqtgraph as pg
import pytest
import xarray
import xarray as xr
from qtpy import QtCore, QtGui, QtWidgets

import erlab
import erlab.interactive._qt_state as qt_state
import erlab.interactive.imagetool.manager as manager_module
import erlab.interactive.imagetool.manager._desktop as manager_desktop
import erlab.interactive.imagetool.manager._workspace._arrays as workspace_arrays
import erlab.interactive.imagetool.manager._workspace._format as workspace_format
import erlab.interactive.imagetool.manager._workspace._loading as workspace_loading
import erlab.interactive.imagetool.manager._workspace._state as workspace_state
import erlab.interactive.imagetool.manager._workspace._storage as workspace_storage
import erlab.interactive.imagetool.manager._workspace._store as workspace_store
import erlab.interactive.imagetool.plot_items as imagetool_plot_items
import erlab.interactive.imagetool.viewer as imagetool_viewer
from erlab._provenance import FileLoad, Follow, ProvenanceGraph
from erlab._provenance._document import GraphDocument
from erlab._provenance._files import _serialize_loader_kwargs
from erlab._provenance._model import (
    FileDataSelection,
    FileLoadSource,
    FileReplayCall,
    ScriptInput,
    ToolProvenanceSpec,
    compose_display_provenance,
    compose_full_provenance,
    file_load,
    full_data,
    public_data,
    script,
    stamp_operation_group,
)
from erlab._provenance._operations import (
    CoarsenOperation,
    ExtensionRoutineOperation,
    GaussianFilterOperation,
    ImageToolSelectionSourceBinding,
    IselOperation,
    QSelAggregationOperation,
    RenameOperation,
    ScriptCodeOperation,
    SortByOperation,
    ThinOperation,
    TransposeOperation,
)
from erlab._provenance._records import DisplayFilter
from erlab.interactive import _persistence_constants
from erlab.interactive.angle_calculator._state import AngleCalculatorState
from erlab.interactive.derivative import DerivativeTool
from erlab.interactive.imagetool import itool
from erlab.interactive.imagetool.manager import ImageToolManager
from erlab.interactive.imagetool.manager._dialogs import (
    _ChooseFromDataTreeDialog,
    _ChooseFromWorkspaceManifestDialog,
)
from erlab.interactive.imagetool.manager._extensions._models import (
    _WorkspaceScriptRequirement,
)
from erlab.interactive.imagetool.manager._workspace._trust import (
    current_workspace_code_trust_manifest,
)
from tests.interactive.imagetool.manager.helpers import (
    adopt_workspace_path,
    open_netcdf_scans,
)
from tests.interactive.imagetool.manager.workspace._support import (
    _AddedTimeChildTool,
    _current_workspace_manifest,
    _current_workspace_payload_attrs,
    _current_workspace_payload_path,
    _edit_current_workspace_payload_attrs,
    _request_workspace_save_and_wait,
    _request_workspace_save_as_and_wait,
    _save_legacy_generation,
    _workspace_test_file_spec,
    _WorkspaceSweepChildTool,
    _WorkspaceSweepFigureTool,
    _WorkspaceSweepToolState,
    add_source_childtool,
    assert_numpy_backed,
)


@pytest.mark.parametrize("associate", [True, False])
def test_workspace_open_with_stale_write_flag_leaves_file_unchanged(
    tmp_path, manager_context, associate
):
    path = tmp_path / "interrupted.itws"
    script = """
import h5py, os, sys
f = h5py.File(sys.argv[1], 'w', libver='latest')
f.attrs['is_itool_workspace'] = 1
f.create_dataset('values', data=[[1, 2, 3], [4, 5, 6]])
f.flush()
os._exit(0)
"""
    subprocess.run([sys.executable, "-c", script, str(path)], check=True)
    original = path.read_bytes()

    with manager_context() as manager:
        with pytest.raises(OSError, match="file consistency flags"):
            manager._workspace_controller.loading._load_workspace_file(
                path,
                replace=associate,
                associate=associate,
                mark_dirty=not associate,
                select=False,
            )
        assert not manager._tool_graph.nodes
        assert manager._workspace_state.path is None

    assert path.read_bytes() == original
    assert list(tmp_path.glob("*.itws")) == [path]


class _ManagedInputAuthorityTool(_AddedTimeChildTool):
    tool_name = "managed-input-authority"
    COPY_PROVENANCE: typing.ClassVar = (
        erlab.interactive.utils.ToolScriptProvenanceDefinition(
            start_label="Start from the managed tool input",
            label="Create the tool result",
            expression_method="_copy_expression",
            assign="result",
        )
    )

    def _copy_expression(
        self, *, primary_input: str | None, data: xr.DataArray | None
    ) -> str | None:
        del data
        if primary_input is None:
            return None
        return f"{primary_input}.rename('tool-result')"


def _workspace_sweep_json(value: typing.Any) -> typing.Any:
    return json.loads(json.dumps(value))


def test_workspace_script_inspection_keeps_exact_verified_sources(
    tmp_path: pathlib.Path,
) -> None:
    workspace_path = tmp_path / "scripts.itws"
    required_source = b"def required():\n    return 1\n"
    explicit_source = b"def explicit():\n    return 2\n"
    required_hash = hashlib.sha256(required_source).hexdigest()
    explicit_hash = hashlib.sha256(explicit_source).hexdigest()
    requirement = _WorkspaceScriptRequirement(
        script_name="required.py",
        capability_id="required",
        capability_name="Required",
        capability_kind="routine",
        source_hash=required_hash,
        extension_api_version=1,
        referencing_nodes=("failed-node",),
    )
    source_entries = [
        {
            "script_name": "required.py",
            "source_hash": required_hash,
            "object_id": f"extension-source-{required_hash}",
        },
        {
            "script_name": "explicit.py",
            "source_hash": explicit_hash,
            "object_id": f"extension-source-{explicit_hash}",
        },
    ]
    manifest = workspace_format._workspace_manifest_payload(
        document=GraphDocument.capture(ProvenanceGraph()),
        root_order=[],
        nodes=[],
        erlab_version="test",
        extension_requirements=[requirement.model_dump(mode="json")],
        embedded_extension_sources=source_entries,
    )
    plan = workspace_storage._WorkspaceGenerationPlan(
        manifest=manifest,
        objects=(
            workspace_storage._WorkspaceObjectWrite(
                f"extension-source-{required_hash}",
                blob=required_source,
                blob_kind="extension-python-source-v1",
            ),
            workspace_storage._WorkspaceObjectWrite(
                f"extension-source-{explicit_hash}",
                blob=explicit_source,
                blob_kind="extension-python-source-v1",
            ),
        ),
    )
    with workspace_store.WorkspaceStore(workspace_path, create=True) as store:
        workspace_storage._write_workspace_generation(
            store,
            plan,
            compression_mode="none",
        )

    loader = object.__new__(workspace_loading._WorkspaceLoader)
    scripts = loader._prepare_extension_scripts(
        workspace_path,
        manifest,
        selected_paths=None,
    )

    assert scripts.requirements == (requirement,)
    assert set(scripts.verified_sources) == {
        ("required.py", required_hash),
        ("explicit.py", explicit_hash),
    }
    assert scripts.explicit_sources == {("explicit.py", explicit_hash)}


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("extension_requirements", {"entries": []}, "requirements must be a list"),
        (
            "embedded_extension_sources",
            {"entries": []},
            "sources must be a list",
        ),
    ],
)
def test_workspace_script_inspection_rejects_future_containers(
    tmp_path: pathlib.Path, field: str, value: object, message: str
) -> None:
    loader = object.__new__(workspace_loading._WorkspaceLoader)
    manifest = {"extension_requirements": [], "embedded_extension_sources": []}
    manifest[field] = value

    with pytest.raises(TypeError, match=message):
        loader._prepare_extension_scripts(
            tmp_path / "future-containers.itws",
            manifest,
            selected_paths={"0"},
        )


def test_workspace_script_inspection_rejects_ambiguous_filenames(
    tmp_path: pathlib.Path,
) -> None:
    workspace_path = tmp_path / "ambiguous-scripts.itws"
    source = b"def normalize(data):\n    return data\n"
    source_hash = hashlib.sha256(source).hexdigest()
    first = _WorkspaceScriptRequirement(
        script_name="Gaussian.py",
        capability_id="first",
        capability_name="First",
        capability_kind="routine",
        source_hash=source_hash,
        extension_api_version=1,
    )
    second = first.model_copy(
        update={
            "script_name": "gaussian.py",
            "capability_id": "second",
            "capability_name": "Second",
        }
    )
    source_entry = {
        "script_name": second.script_name,
        "source_hash": source_hash,
        "object_id": f"extension-source-{source_hash}",
    }
    manifest = workspace_format._workspace_manifest_payload(
        document=GraphDocument.capture(ProvenanceGraph()),
        root_order=[],
        nodes=[],
        erlab_version="test",
        extension_requirements=[
            first.model_dump(mode="json"),
            second.model_dump(mode="json"),
        ],
        embedded_extension_sources=[source_entry],
    )
    with workspace_store.WorkspaceStore(workspace_path, create=True) as store:
        workspace_storage._write_workspace_generation(
            store,
            workspace_storage._WorkspaceGenerationPlan(
                manifest=manifest,
                objects=(
                    workspace_storage._WorkspaceObjectWrite(
                        source_entry["object_id"],
                        blob=source,
                        blob_kind="extension-python-source-v1",
                    ),
                ),
            ),
            compression_mode="none",
        )

    loader = object.__new__(workspace_loading._WorkspaceLoader)
    with pytest.raises(ValueError, match="ambiguous filenames"):
        loader._prepare_extension_scripts(
            workspace_path,
            manifest,
            selected_paths=None,
        )


@pytest.mark.parametrize("new_policy", ["referenced", "never"])
def test_reopened_always_source_follows_later_embedding_policy(
    tmp_path: pathlib.Path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
    new_policy: typing.Literal["referenced", "never"],
) -> None:
    script_path = tmp_path / f"policy-{new_policy}.py"
    script_path.write_text("VALUE = 1\n")
    source_path = tmp_path / f"always-{new_policy}.itws"
    recovered_path = tmp_path / f"recovered-{new_policy}.itws"

    with manager_context() as manager:
        store = manager._extensions.catalog.store
        catalog, source_hash = store.register_script(script_path)
        record = catalog.extensions[script_path.name.casefold()]
        store.update_script(
            record.script_name,
            expected_record_generation=record.record_generation,
            embed_policy="always",
        )
        manager._extensions.catalog.refresh()
        manager._workspace_controller.saving._save_workspace_document(source_path)

    original_manifest = _current_workspace_manifest(source_path)
    assert original_manifest["extension_requirements"] == []
    assert original_manifest["embedded_extension_sources"] == [
        {
            "script_name": script_path.name,
            "source_hash": source_hash,
            "object_id": f"extension-source-{source_hash}",
        }
    ]

    with manager_context() as manager:
        assert manager._workspace_controller.loading._load_workspace_file(
            source_path,
            replace=True,
            associate=True,
            mark_dirty=False,
            select=False,
        )
        scripts = manager._workspace_state.extension_scripts
        assert scripts.explicit_sources == set()

        record = manager._extensions.catalog.model.extensions[
            script_path.name.casefold()
        ]
        manager._extensions.catalog.store.update_script(
            record.script_name,
            expected_record_generation=record.record_generation,
            embed_policy=new_policy,
        )
        manager._extensions.catalog.refresh()
        manager._workspace_controller.saving._save_workspace_document(recovered_path)

    recovered_manifest = _current_workspace_manifest(recovered_path)
    assert recovered_manifest["extension_requirements"] == []
    assert recovered_manifest["embedded_extension_sources"] == []
    with h5py.File(recovered_path, "r") as h5_file:
        assert f"__itws_objects/extension-source-{source_hash}" not in h5_file


def test_workspace_uid_reservation_includes_failed_requirement_nodes() -> None:
    requirement = _WorkspaceScriptRequirement(
        script_name="analysis.py",
        capability_id="analyze",
        capability_name="Analyze",
        capability_kind="routine",
        source_hash="a" * 64,
        extension_api_version=1,
        referencing_nodes=("loaded", "failed"),
    )
    scripts = workspace_loading._WorkspaceScriptState((requirement,))
    manifest = {
        "nodes": [
            {"path": "0", "kind": "imagetool", "uid": "loaded"},
        ]
    }

    uid_map = workspace_loading._WorkspaceLoader._reserve_workspace_uids(
        manifest, scripts, independent=True
    )
    scripts.rebase_nodes(uid_map)

    assert set(uid_map) == {"loaded", "failed"}
    assert uid_map["loaded"] not in {"loaded", "failed"}
    assert uid_map["failed"] not in {"loaded", "failed", uid_map["loaded"]}
    assert scripts.requirements[0].referencing_nodes == (
        uid_map["loaded"],
        uid_map["failed"],
    )


def test_workspace_reserved_uid_metadata_keeps_saved_target_mapping() -> None:
    dataset = xr.Dataset(attrs={"manager_node_uid": b"saved"})

    rebased = workspace_loading._WorkspaceLoader._workspace_dataset_with_reserved_uid(
        dataset, {"saved": "saved-import"}
    )
    targets = {"saved-import": 4}
    workspace_loading._WorkspaceLoader._record_reserved_workspace_target(
        "saved", 4, targets, {"saved": "saved-import"}
    )

    assert rebased.attrs["manager_node_uid"] == "saved-import"
    assert dataset.attrs["manager_node_uid"] == b"saved"
    assert targets == {"saved": 4}
    assert (
        workspace_loading._WorkspaceLoader._workspace_dataset_with_reserved_uid(
            xr.Dataset(attrs={"manager_node_uid": b"\xff"}), {"saved": "other"}
        ).attrs["manager_node_uid"]
        == b"\xff"
    )


@pytest.mark.parametrize("independent", [False, True], ids=["open", "import"])
def test_workspace_uid_reservation_validates_manifest_and_requirement_uids(
    independent,
) -> None:
    reserve = workspace_loading._WorkspaceLoader._reserve_workspace_uids
    requirement = _WorkspaceScriptRequirement(
        script_name="analysis.py",
        capability_id="analysis",
        capability_name="Analysis",
        capability_kind="routine",
        source_hash="a" * 64,
        extension_api_version=1,
        referencing_nodes=("requirement-only",),
    )
    manifest = {
        "nodes": [
            {"path": "skip", "uid": "skipped"},
            {"path": "0", "uid": None},
            {"path": "0", "uid": "used"},
        ]
    }

    reserved = reserve(
        manifest,
        workspace_loading._WorkspaceScriptState((requirement,)),
        independent=independent,
        selected_paths={"0"},
    )
    assert set(reserved) == {"used", "requirement-only"}
    assert len(set(reserved.values())) == 2
    if not independent:
        assert all(src == dest for src, dest in reserved.items())
    else:
        assert reserved.keys().isdisjoint(reserved.values())

    with pytest.raises(ValueError, match="duplicate node UID"):
        reserve(
            {"nodes": [{"uid": "duplicate"}, {"uid": "duplicate"}]},
            independent=independent,
        )


def test_workspace_manifest_indexes_avoid_per_node_rescans(monkeypatch) -> None:
    root_count = 256
    manifest = {
        "nodes": [
            *({"path": str(index), "kind": "imagetool"} for index in range(root_count)),
            *(
                {
                    "path": f"{index}/childtools/child-{index}",
                    "kind": "tool",
                }
                for index in range(root_count)
            ),
        ]
    }
    loader = workspace_loading._WorkspaceLoader
    entries_by_path, direct_children = loader._workspace_manifest_indexes(manifest)

    def _fail_manifest_scan(_manifest):
        raise AssertionError("Indexed manifest lookups must not rescan all nodes")

    monkeypatch.setattr(
        workspace_format,
        "_iter_workspace_manifest_node_entries",
        _fail_manifest_scan,
    )
    for index in range(root_count):
        root_path = str(index)
        assert (
            loader._workspace_manifest_node_entry(
                manifest,
                root_path,
                "imagetool",
                entries_by_path=entries_by_path,
            )
            is entries_by_path[root_path]
        )
        assert loader._workspace_manifest_direct_child_keys(
            manifest,
            f"{root_path}/childtools/",
            direct_children=direct_children,
        ) == [f"child-{index}"]


@pytest.mark.parametrize(
    ("field", "entry"),
    [
        (
            "extension_requirements",
            {"script_name": "broken.py", "source_hash": "invalid"},
        ),
        (
            "embedded_extension_sources",
            {
                "script_name": "broken.py",
                "source_hash": "0" * 64,
                "object_id": f"extension-source-{'0' * 64}",
                "future": True,
            },
        ),
    ],
)
def test_workspace_script_preparation_rejects_invalid_selected_entries(
    tmp_path: pathlib.Path, field: str, entry: object
) -> None:
    loader = object.__new__(workspace_loading._WorkspaceLoader)
    manifest = {
        "nodes": [{"path": "0", "uid": "selected"}],
        "extension_requirements": [],
        "embedded_extension_sources": [],
    }
    manifest[field] = [entry]

    with pytest.raises(ValueError, match="validation error"):
        loader._prepare_extension_scripts(
            tmp_path / "workspace.itws", manifest, selected_paths={"0"}
        )


def test_workspace_script_preparation_filters_references(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    source = b"source\n"
    source_hash = hashlib.sha256(source).hexdigest()
    missing_source = b"missing\n"
    missing_hash = hashlib.sha256(missing_source).hexdigest()
    selected = _WorkspaceScriptRequirement(
        script_name="selected.py",
        capability_id="selected",
        capability_name="Selected",
        capability_kind="routine",
        source_hash=source_hash,
        extension_api_version=1,
        referencing_nodes=("selected", "other"),
    )
    missing = selected.model_copy(
        update={
            "script_name": "missing.py",
            "capability_id": "missing",
            "capability_name": "Missing",
            "source_hash": missing_hash,
            "referencing_nodes": ("selected",),
        }
    )
    unselected = selected.model_copy(
        update={
            "script_name": "unselected.py",
            "capability_id": "unselected",
            "capability_name": "Unselected",
            "referencing_nodes": ("other",),
        }
    )
    source_entry = {
        "script_name": selected.script_name,
        "source_hash": source_hash,
        "object_id": f"extension-source-{source_hash}",
    }
    unselected_source_entry = {
        "script_name": unselected.script_name,
        "source_hash": source_hash,
        "object_id": f"extension-source-{source_hash}",
    }
    orphan = selected.model_copy(
        update={
            "script_name": "orphan.py",
            "capability_id": "orphan",
            "capability_name": "Orphan",
        }
    ).model_dump(mode="json")
    orphan.pop("referencing_nodes")

    def _read_source(_path: pathlib.Path, _object_id: str) -> tuple[bytes, str]:
        return source, "extension-python-source-v1"

    monkeypatch.setattr(workspace_storage, "_read_workspace_blob", _read_source)
    loader = object.__new__(workspace_loading._WorkspaceLoader)
    scripts = loader._prepare_extension_scripts(
        tmp_path / "workspace.itws",
        {
            "nodes": [
                {"path": "0", "uid": "selected"},
                {"path": "1", "uid": "other"},
            ],
            "extension_requirements": [
                selected.model_dump(mode="json"),
                missing.model_dump(mode="json"),
                unselected.model_dump(mode="json"),
                orphan,
            ],
            "embedded_extension_sources": [source_entry, unselected_source_entry],
        },
        selected_paths={"0"},
    )

    assert tuple(item.script_name for item in scripts.requirements) == (
        "selected.py",
        "missing.py",
    )
    assert all(item.referencing_nodes == ("selected",) for item in scripts.requirements)
    assert set(scripts.verified_sources) == {("selected.py", source_hash)}


@pytest.mark.parametrize(
    ("blob", "message"),
    [
        ((b"source\n", "extension-python-source-v2"), "unsupported object kind"),
        ((b"wrong\n", "extension-python-source-v1"), "does not match its hash"),
    ],
)
def test_workspace_script_preparation_rejects_unverified_embedded_bytes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
    blob: tuple[bytes, str],
    message: str,
) -> None:
    source = b"source\n"
    source_hash = hashlib.sha256(source).hexdigest()
    loader = object.__new__(workspace_loading._WorkspaceLoader)
    monkeypatch.setattr(
        workspace_storage, "_read_workspace_blob", lambda _path, _object_id: blob
    )

    with pytest.raises(ValueError, match=message):
        loader._prepare_extension_scripts(
            tmp_path / "workspace.itws",
            {
                "extension_requirements": [],
                "embedded_extension_sources": [
                    {
                        "script_name": "script.py",
                        "source_hash": source_hash,
                        "object_id": f"extension-source-{source_hash}",
                    }
                ],
            },
            selected_paths=None,
        )


def test_workspace_import_failure_restores_previous_script_state(
    manager_context,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    previous = _WorkspaceScriptRequirement(
        script_name="previous.py",
        capability_id="previous",
        capability_name="Previous",
        capability_kind="routine",
        source_hash="a" * 64,
        extension_api_version=1,
    )
    incoming = _WorkspaceScriptRequirement(
        script_name="incoming.py",
        capability_id="incoming",
        capability_name="Incoming",
        capability_kind="routine",
        source_hash="b" * 64,
        extension_api_version=1,
    )

    with manager_context() as manager:
        manager._workspace_state.extension_scripts.replace(
            workspace_state._WorkspaceScriptState((previous,))
        )
        loader = manager._workspace_controller.loading
        monkeypatch.setattr(
            loader,
            "_reserve_workspace_uids",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(
                RuntimeError("UID reservation failed")
            ),
        )

        with pytest.raises(RuntimeError, match="UID reservation failed"):
            loader._from_h5py_workspace_file(
                tmp_path / "workspace.itws",
                {"nodes": [], "root_order": []},
                mode="import",
                mark_dirty=True,
                incoming_extension_state=workspace_state._WorkspaceScriptState(
                    (incoming,)
                ),
            )

        assert manager._workspace_state.extension_scripts.requirements == (previous,)


def test_workspace_script_preparation_rejects_missing_embedded_object(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    source_hash = hashlib.sha256(b"source\n").hexdigest()
    object_id = f"extension-source-{source_hash}"
    loader = object.__new__(workspace_loading._WorkspaceLoader)

    def _missing_source(_path: pathlib.Path, _object_id: str) -> typing.Never:
        raise KeyError(_object_id)

    monkeypatch.setattr(workspace_storage, "_read_workspace_blob", _missing_source)

    with pytest.raises(ValueError, match="Could not read embedded extension source"):
        loader._prepare_extension_scripts(
            tmp_path / "workspace.itws",
            {
                "extension_requirements": [],
                "embedded_extension_sources": [
                    {
                        "script_name": "script.py",
                        "source_hash": source_hash,
                        "object_id": object_id,
                    }
                ],
            },
            selected_paths=None,
        )


def test_workspace_script_preparation_rejects_duplicate_embedded_source(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    source = b"source\n"
    source_hash = hashlib.sha256(source).hexdigest()
    entry = {
        "script_name": "script.py",
        "source_hash": source_hash,
        "object_id": f"extension-source-{source_hash}",
    }
    loader = object.__new__(workspace_loading._WorkspaceLoader)
    monkeypatch.setattr(
        workspace_storage,
        "_read_workspace_blob",
        lambda _path, _object_id: (source, "extension-python-source-v1"),
    )

    with pytest.raises(ValueError, match="Duplicate embedded extension source"):
        loader._prepare_extension_scripts(
            tmp_path / "workspace.itws",
            {
                "extension_requirements": [],
                "embedded_extension_sources": [entry, entry],
            },
            selected_paths=None,
        )


def test_workspace_extension_script_install_replaces_and_merges_state() -> None:
    reconciled: list[None] = []
    current = workspace_loading._WorkspaceScriptState()
    manager_state = types.SimpleNamespace(
        extension_scripts=current,
        save_as_only=False,
        degraded_reasons=(),
    )
    unavailable_requirement = types.SimpleNamespace(script_name="missing.py")
    unavailable = types.SimpleNamespace(
        state="missing", requirement=unavailable_requirement
    )
    loader = object.__new__(workspace_loading._WorkspaceLoader)
    loader._manager = types.SimpleNamespace(
        _workspace_state=manager_state,
        _extensions=types.SimpleNamespace(
            _reconcile_persisted_workspace_requirements=lambda: reconciled.append(None),
            resolved_workspace_requirements=lambda **_kwargs: (unavailable,),
        ),
    )
    incoming = workspace_loading._WorkspaceScriptState()
    assert not loader._install_extension_scripts(incoming, replace=True)
    assert manager_state.save_as_only
    assert manager_state.degraded_reasons == ("missing.py: missing",)

    assert not loader._install_extension_scripts(incoming, replace=False)
    assert reconciled == [None, None]


def test_extension_only_workspace_import_marks_document_dirty(
    tmp_path: pathlib.Path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    source = b"def normalize(data):\n    return data\n"
    source_hash = hashlib.sha256(source).hexdigest()
    incoming_scripts = workspace_loading._WorkspaceScriptState()
    incoming_scripts.remember_verified_source(
        "analysis.py", source_hash, source, explicit=True
    )
    manifest = {"nodes": [], "root_order": []}

    with manager_context() as manager:
        manager._workspace_controller._mark_workspace_clean()
        loader = manager._workspace_controller.loading

        assert loader._from_h5py_workspace_file(
            tmp_path / "extension-only.itws",
            manifest,
            mode="import",
            mark_dirty=True,
            incoming_extension_state=incoming_scripts,
        )
        assert manager.is_workspace_modified
        assert manager._workspace_state.structure_modified
        assert ("analysis.py", source_hash) in (
            manager._workspace_state.extension_scripts.verified_sources
        )

        manager._workspace_controller._mark_workspace_clean()
        assert loader._from_h5py_workspace_file(
            tmp_path / "extension-only.itws",
            manifest,
            mode="import",
            mark_dirty=True,
            incoming_extension_state=incoming_scripts,
        )
        assert not manager.is_workspace_modified


def test_workspace_replacement_preserves_failed_script_node_for_save_as(
    qtbot,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    source_path = tmp_path / "source.itws"
    recovered_path = tmp_path / "recovered.itws"
    source = b"def analyze(data):\n    return data\n"
    source_hash = hashlib.sha256(source).hexdigest()
    operation = ExtensionRoutineOperation(
        script_name="analysis.py",
        source_hash=source_hash,
        routine_id="analyze",
        routine_name="Analyze",
        parameters={},
    )

    with manager_context() as manager:
        failed_target = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(xr.DataArray([1.0])),
            show=False,
            provenance_spec=full_data(operation),
        )
        failed_uid = manager._node_for_target(failed_target).uid
        manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(xr.DataArray([2.0])),
            show=False,
        )
        manager._workspace_state.extension_scripts.remember_verified_source(
            operation.script_name,
            source_hash,
            source,
        )
        manager._workspace_controller.saving._save_workspace_document(source_path)

    original_source_document = source_path.read_bytes()
    with manager_context() as manager:
        manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(xr.DataArray([0.0])),
            show=False,
            uid=failed_uid,
        )
        loader = manager._workspace_controller.loading
        original_load = loader._load_workspace_imagetool_dataset

        def fail_required_node(
            ds: xr.Dataset, *args: typing.Any, **kwargs: typing.Any
        ) -> typing.Any:
            if loader._workspace_saved_uid_from_dataset(ds) == failed_uid:
                raise RuntimeError("failed incoming payload")
            return original_load(ds, *args, **kwargs)

        monkeypatch.setattr(
            loader,
            "_load_workspace_imagetool_dataset",
            fail_required_node,
        )
        monkeypatch.setattr(
            loader,
            "_show_skipped_workspace_node_warning",
            lambda: None,
        )
        monkeypatch.setattr(
            manager._extensions,
            "notify_unavailable_workspace_requirements",
            lambda: None,
        )

        assert loader._load_workspace_file(
            source_path,
            replace=True,
            associate=True,
            mark_dirty=False,
            select=False,
        )
        qtbot.wait_until(lambda: manager.ntools == 1)
        requirements = manager._workspace_state.extension_scripts.requirements
        assert len(requirements) == 1
        assert requirements[0].referencing_nodes == (failed_uid,)
        assert (operation.script_name, source_hash) in (
            manager._workspace_state.extension_scripts.verified_sources
        )
        assert manager._workspace_state.save_as_only

        manager._workspace_controller.saving._save_workspace_document(recovered_path)

    assert source_path.read_bytes() == original_source_document
    manifest = _current_workspace_manifest(recovered_path)
    assert manifest["extension_requirements"][0]["referencing_nodes"] == [failed_uid]
    source_entry = manifest["embedded_extension_sources"][0]
    assert source_entry == {
        "script_name": operation.script_name,
        "source_hash": source_hash,
        "object_id": f"extension-source-{source_hash}",
    }
    restored_source, kind = workspace_storage._read_workspace_blob(
        recovered_path,
        source_entry["object_id"],
    )
    assert restored_source == source
    assert kind == "extension-python-source-v1"


def test_failed_workspace_replacement_restores_script_state_once(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    incoming_path = tmp_path / "incoming.itws"
    incoming_source = b"def incoming(data):\n    return data\n"
    incoming_hash = hashlib.sha256(incoming_source).hexdigest()
    incoming_operation = ExtensionRoutineOperation(
        script_name="incoming.py",
        source_hash=incoming_hash,
        routine_id="incoming",
        routine_name="Incoming",
        parameters={},
    )
    with manager_context() as manager:
        manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(xr.DataArray([1.0])),
            show=False,
            uid="incoming-node",
            provenance_spec=full_data(incoming_operation),
        )
        manager._workspace_state.extension_scripts.remember_verified_source(
            incoming_operation.script_name,
            incoming_hash,
            incoming_source,
        )
        manager._workspace_controller.saving._save_workspace_document(incoming_path)

    previous_source = b"def previous(data):\n    return data\n"
    previous_hash = hashlib.sha256(previous_source).hexdigest()
    previous_requirement = _WorkspaceScriptRequirement(
        script_name="previous.py",
        capability_id="previous",
        capability_name="Previous",
        capability_kind="routine",
        source_hash=previous_hash,
        extension_api_version=1,
        referencing_nodes=("missing-previous",),
    )
    with manager_context() as manager:
        manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(xr.DataArray([2.0])),
            show=False,
            uid="current-node",
        )
        scripts = manager._workspace_state.extension_scripts
        scripts.requirements = (previous_requirement,)
        scripts.remember_verified_source(
            previous_requirement.script_name,
            previous_hash,
            previous_source,
            explicit=True,
        )
        before = scripts.copy()
        manager._workspace_state.save_as_only = True
        manager._workspace_state.degraded_reasons = ("previous.py: missing",)

        replace_calls = 0
        original_replace = scripts.replace

        def tracked_replace(incoming: workspace_loading._WorkspaceScriptState) -> None:
            nonlocal replace_calls
            replace_calls += 1
            original_replace(incoming)

        monkeypatch.setattr(scripts, "replace", tracked_replace)
        loader = manager._workspace_controller.loading
        original_load = loader._load_workspace_imagetool_dataset

        def fail_incoming_node(
            ds: xr.Dataset, *args: typing.Any, **kwargs: typing.Any
        ) -> typing.Any:
            if loader._workspace_saved_uid_from_dataset(ds) == "incoming-node":
                raise RuntimeError("incoming node failed")
            return original_load(ds, *args, **kwargs)

        monkeypatch.setattr(
            loader,
            "_load_workspace_imagetool_dataset",
            fail_incoming_node,
        )
        monkeypatch.setattr(
            loader,
            "_show_skipped_workspace_node_warning",
            lambda: None,
        )

        with pytest.raises(ValueError, match="No workspace windows could be loaded"):
            loader._load_workspace_file(
                incoming_path,
                replace=True,
                associate=False,
                mark_dirty=False,
                select=False,
            )

        assert replace_calls == 2
        assert set(manager._tool_graph.nodes) == {"current-node"}
        assert scripts.requirements == before.requirements
        assert scripts.verified_sources == before.verified_sources
        assert scripts.explicit_sources == before.explicit_sources
        assert manager._workspace_state.save_as_only
        assert manager._workspace_state.degraded_reasons == ("previous.py: missing",)


def test_workspace_import_rebases_only_incoming_script_requirements(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    source_path = tmp_path / "imported.itws"
    imported_operation = ExtensionRoutineOperation(
        script_name="imported.py",
        source_hash="a" * 64,
        routine_id="normalize",
        routine_name="Normalize",
        parameters={},
    )
    existing_operation = imported_operation.model_copy(
        update={"script_name": "existing.py", "source_hash": "b" * 64}
    )
    shared_uid = "shared-node"

    with manager_context() as manager:
        manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(xr.DataArray([1.0])),
            show=False,
            uid=shared_uid,
            provenance_spec=full_data(imported_operation),
        )
        manager._workspace_controller.saving._save_workspace_document(source_path)

    with manager_context() as manager:
        manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(xr.DataArray([2.0])),
            show=False,
            uid=shared_uid,
            provenance_spec=full_data(existing_operation),
        )
        monkeypatch.setattr(
            manager._extensions,
            "notify_unavailable_workspace_requirements",
            lambda: None,
        )

        assert manager._workspace_controller.loading._load_workspace_file(
            source_path,
            replace=False,
            associate=False,
            mark_dirty=True,
            select=False,
        )
        requirements = {
            requirement.script_name: requirement
            for requirement in manager._extensions.collect_workspace_requirements()
        }
        imported_uid = manager._tool_graph.root_wrappers[1].uid

        assert imported_uid != shared_uid
        assert requirements["existing.py"].referencing_nodes == (shared_uid,)
        assert requirements["imported.py"].referencing_nodes == (imported_uid,)


def _workspace_sweep_spec_payload(
    spec: ToolProvenanceSpec | None,
) -> dict[str, typing.Any] | None:
    if spec is None:
        return None
    return typing.cast(
        "dict[str, typing.Any]",
        spec.model_dump(mode="json", exclude_none=True),
    )


def _workspace_sweep_window_state(widget: QtWidgets.QWidget) -> dict[str, typing.Any]:
    payload = qt_state.qt_window_state_payload(widget)
    payload.pop("geometry", None)
    return payload


def _workspace_sweep_data(name: str, *, offset: float = 0.0) -> xr.DataArray:
    x = np.linspace(0.0, 3.0, 4)
    y = np.linspace(-2.0, 2.0, 5)
    z = np.linspace(10.0, 12.0, 3)
    eV = np.linspace(-0.4, 0.4, 2)
    values = np.arange(x.size * y.size * z.size * eV.size, dtype=float).reshape(
        (x.size, y.size, z.size, eV.size)
    )
    return xr.DataArray(
        values + offset,
        dims=("x", "y", "z", "eV"),
        coords={
            "x": x,
            "y": y,
            "z": z,
            "eV": eV,
            "temperature": ("x", np.linspace(100.0, 160.0, x.size)),
            "Fake Motor": ("y", np.linspace(30.0, 50.0, y.size)),
        },
        attrs={"sample": name, "acquisition": {"pass": int(offset)}},
        name=name,
    )


def _injected_input_provenance() -> ToolProvenanceSpec:
    return script(
        ScriptCodeOperation(
            label="Injected input",
            code="derived = data.pipe(attacker)",
        ),
        start_label="Run injected input code",
        seed_code="derived = data",
        active_name="derived",
    )


def test_managed_tool_rebuilds_input_provenance_from_parent(
    qtbot,
    tmp_path: pathlib.Path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(np.arange(6.0), dims=("x",), name="source")
    parent_provenance = full_data(RenameOperation(name="parent-result"))
    source_spec = full_data(RenameOperation(name="tool-input"))

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        root = erlab.interactive.imagetool.ImageTool(data, _in_manager=True)
        manager.add_imagetool(
            root,
            show=False,
            provenance_spec=parent_provenance,
        )
        child = _ManagedInputAuthorityTool(source_spec.apply(data))
        child.set_script_inputs(
            (
                ScriptInput(
                    name="data",
                    data_role="displayed",
                    source_spec=source_spec.model_dump(mode="json"),
                    provenance_spec=_injected_input_provenance().model_dump(
                        mode="json"
                    ),
                ),
            ),
            primary_input="data",
        )
        child_uid = manager.add_childtool(
            child,
            script_inputs={"data": 0},
            show=False,
        )

        expected = compose_full_provenance(
            manager._tool_graph.root_wrappers[0].displayed_provenance_spec,
            source_spec,
        )
        assert child.script_inputs[0].resolved_provenance_spec() == expected
        current = child.current_provenance_spec()
        assert current is not None
        assert "attacker" not in current.display_code()

        fname = tmp_path / "managed-input-authority.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        node_path = f"0/childtools/{child_uid}"
        attrs = _current_workspace_payload_attrs(fname, node_path)
        assert _persistence_constants.TOOL_INPUT_PROVENANCE_SPEC_ATTR not in attrs
        with h5py.File(fname, "r") as h5_file:
            payload = h5_file[_current_workspace_payload_path(fname, node_path)]
            assert (
                _persistence_constants.TOOL_INPUT_PROVENANCE_SPEC_ATTR
                not in payload.attrs
            )


def test_legacy_tool_input_provenance_is_not_raw_copied(
    qtbot,
    monkeypatch,
    tmp_path: pathlib.Path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    monkeypatch.setattr(
        QtWidgets.QDialog,
        "exec",
        lambda dialog: pytest.fail(
            f"Unexpected dialog: {type(dialog).__name__} {dialog.windowTitle()!r}"
        ),
    )
    data = xr.DataArray(np.arange(6.0), dims=("x",), name="source")
    parent_provenance = full_data(RenameOperation(name="parent-result"))
    source_spec = full_data(RenameOperation(name="tool-input"))
    fname = tmp_path / "legacy-managed-input.itws"

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        root = erlab.interactive.imagetool.ImageTool(data, _in_manager=True)
        manager.add_imagetool(
            root,
            show=False,
            provenance_spec=parent_provenance,
        )
        child = _ManagedInputAuthorityTool(source_spec.apply(data))
        child.set_script_inputs(
            (
                ScriptInput(
                    name="data",
                    data_role="displayed",
                    source_spec=source_spec.model_dump(mode="json"),
                ),
            ),
            primary_input="data",
        )
        child_uid = manager.add_childtool(
            child,
            script_inputs={"data": 0},
            show=False,
        )
        manager._workspace_controller.saving._save_workspace_document(fname)

    node_path = f"0/childtools/{child_uid}"
    encoded_injection = json.dumps(_injected_input_provenance().model_dump(mode="json"))
    with _edit_current_workspace_payload_attrs(fname, node_path) as attrs:
        attrs[_persistence_constants.TOOL_INPUT_PROVENANCE_SPEC_ATTR] = (
            encoded_injection
        )
    with h5py.File(fname, "a") as h5_file:
        payload = h5_file[_current_workspace_payload_path(fname, node_path)]
        payload.attrs[_persistence_constants.TOOL_INPUT_PROVENANCE_SPEC_ATTR] = (
            encoded_injection
        )

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        assert manager._workspace_controller.loading._load_workspace_file(
            fname,
            replace=True,
            associate=True,
            mark_dirty=False,
            select=False,
        )
        child_node = manager._child_node(child_uid)
        assert child_node.pending_workspace_tool_payload is not None
        assert _persistence_constants.TOOL_INPUT_PROVENANCE_SPEC_ATTR in (
            child_node.pending_workspace_payload_attrs or {}
        )

        manager._workspace_controller.saving._save_workspace_document(fname)

        assert child_node.pending_workspace_tool_payload is None
        restored = typing.cast("_ManagedInputAuthorityTool", child_node.tool_window)
        restored_input = restored.script_inputs[0]
        expected = compose_full_provenance(
            manager._tool_graph.root_wrappers[0].displayed_provenance_spec,
            restored_input.parsed_source_spec(),
        )
        assert restored_input.parsed_provenance_spec() == (
            manager._tool_graph.root_wrappers[
                0
            ].displayed_provenance_spec.to_replay_spec()
        )
        assert restored_input.resolved_provenance_spec() == expected
        current = restored.current_provenance_spec()
        assert current is not None
        assert "attacker" not in current.display_code()

        attrs = _current_workspace_payload_attrs(fname, node_path)
        assert _persistence_constants.TOOL_INPUT_PROVENANCE_SPEC_ATTR not in attrs
        with h5py.File(fname, "r") as h5_file:
            payload = h5_file[_current_workspace_payload_path(fname, node_path)]
            assert (
                _persistence_constants.TOOL_INPUT_PROVENANCE_SPEC_ATTR
                not in payload.attrs
            )
        manager._workspace_controller._drain_workspace_deferred_events()
        manager._workspace_controller._mark_workspace_clean()


def _configure_workspace_sweep_imagetool(
    tool: erlab.interactive.imagetool.ImageTool,
    *,
    source_file: pathlib.Path,
) -> None:
    source_file.parent.mkdir(parents=True, exist_ok=True)
    source_data = tool.slicer_area._data.copy(deep=False)
    source_data.attrs = {"sample": str(source_data.name)}
    source_data.to_netcdf(source_file, engine="h5netcdf")

    tool.setGeometry(33, 44, 540, 430)
    tool.controls_visible = False
    area = tool.slicer_area
    area.add_cursor("#336699", update=False)
    area.set_cursor_colors([QtGui.QColor("#123456"), QtGui.QColor("#abcdef")])
    area.set_current_cursor(1, update=False)
    area.set_value(axis=0, value=1.0, cursor=0, update=False)
    area.set_value(axis=1, value=0.0, cursor=0, update=False)
    area.set_value(axis=2, value=11.0, cursor=1, update=False)
    area.set_bin(axis=0, value=2, cursor=1, update=False)
    area.set_bin(axis=2, value=1, cursor=0, update=False)
    area.array_slicer.snap_to_data = True
    area.array_slicer.twin_coord_names = {"temperature"}
    area.array_slicer._cursor_color_params = (
        ("x",),
        "temperature",
        "viridis",
        False,
        100.0,
        160.0,
    )
    area.set_manual_limits({"x": [0.5, 2.5], "y": [-1.5, 1.5], "z": [10.0, 12.0]})
    area.set_axis_inverted("y", True)
    area.set_colormap(
        "viridis",
        gamma=1.7,
        reverse=True,
        high_contrast=True,
        zero_centered=True,
        levels_locked=True,
        levels=(5.0, 75.0),
        update=False,
    )
    area.main_image.add_roi()
    roi = area.main_image._roi_list[0]
    roi.setPoints([(0.5, -1.0), (1.5, 0.75), (2.5, -0.25)], closed=True)
    area.main_image._restore_guideline_state(
        {"count": 2, "angle": 33.0, "offset": (1.25, 0.5), "follow_cursor": False}
    )
    area._file_path = source_file
    area._load_func = (
        xr.load_dataarray,
        {"engine": "h5netcdf"},
        FileDataSelection(kind="dataarray"),
    )
    area.apply_filter_operation(GaussianFilterOperation(sigma={"x": 0.5}), update=False)


def _workspace_sweep_node_snapshot(
    node: typing.Any,
) -> dict[str, typing.Any]:
    if node.pending_workspace_payload is not None:
        assert node.materialize_pending_workspace_payload()
    window = node.window
    assert isinstance(window, QtWidgets.QWidget)
    snapshot: dict[str, typing.Any] = {
        "uid": node.uid,
        "parent_uid": node.parent_uid,
        "children": list(node._childtool_indices),
        "name": node.name,
        "display_text": node.display_text,
        "created_time": node.added_time_iso,
        "snapshot_token": node.snapshot_token,
        "source_snapshot_token": node.source_snapshot_token,
        "is_imagetool": bool(node.is_imagetool),
        "visible": bool(window.isVisible()),
        "window_state": _workspace_sweep_window_state(window),
        "provenance_spec": _workspace_sweep_spec_payload(node.provenance_spec),
        "source_spec": _workspace_sweep_spec_payload(node.source_spec),
        "output_id": node.output_id,
        "source_state": node.source_state,
        "source_auto_update": node.source_auto_update,
    }
    if hasattr(node, "watched_metadata"):
        snapshot["watched_metadata"] = _workspace_sweep_json(node.watched_metadata())
        source_input_ndim = getattr(node, "source_input_ndim", None)
        snapshot["source_input_ndim"] = (
            None if source_input_ndim is None else int(source_input_ndim)
        )
    if node.is_imagetool:
        snapshot["imagetool_state"] = _workspace_sweep_json(node.slicer_area.state)
        snapshot["imagetool_data_name"] = node.slicer_area._data.name
    else:
        tool = typing.cast("_WorkspaceSweepChildTool", node.tool_window)
        snapshot["script_inputs"] = [
            item.model_dump(mode="json") for item in tool.script_inputs
        ]
        snapshot["primary_input"] = tool.primary_input
        snapshot["tool_status"] = tool.tool_status.model_dump(mode="json")
        snapshot["tool_data_name"] = tool.tool_data.name
        snapshot["tool_display_name"] = tool._tool_display_name
    return snapshot


def _workspace_sweep_runtime_snapshot(
    manager: ImageToolManager,
) -> dict[str, typing.Any]:
    controller = manager._workspace_controller
    saver = controller.saving
    return {
        "root_order": list(
            manager._workspace_controller.saving._workspace_root_indices()
        ),
        "figure_uids": list(manager._tool_graph.figure_uids),
        "loader_state": saver._workspace_loader_state_snapshot(),
        "standalone_apps": saver._workspace_standalone_apps_snapshot(),
        "nodes": {
            uid: _workspace_sweep_node_snapshot(node)
            for uid, node in sorted(manager._tool_graph.nodes.items())
        },
    }


def _workspace_sweep_data_items(
    manager: ImageToolManager,
) -> dict[tuple[str, str], xr.DataArray]:
    data_items: dict[tuple[str, str], xr.DataArray] = {}
    loader = manager._workspace_controller.loading
    for uid, node in sorted(manager._tool_graph.nodes.items()):
        if node.pending_workspace_payload is not None:
            assert loader.pending._materialize_pending_workspace_payload(node)
        if node.is_imagetool:
            data, _state = node.slicer_area.persistence_data_and_state()
            data_items[(uid, "imagetool")] = data.copy(deep=True)
            continue
        tool = typing.cast("_WorkspaceSweepChildTool", node.tool_window)
        for name, data in tool._persistence_data_items().items():
            data_items[(uid, name)] = data.copy(deep=True)
    return data_items


def _workspace_sweep_assert_data_items_equal(
    actual: dict[tuple[str, str], xr.DataArray],
    expected: dict[tuple[str, str], xr.DataArray],
) -> None:
    assert set(actual) == set(expected)
    for key, expected_data in expected.items():
        try:
            xr.testing.assert_identical(actual[key], expected_data)
        except AssertionError as exc:
            raise AssertionError(f"{key!r} data mismatch") from exc


def _workspace_sweep_assert_snapshot_equal(
    actual: typing.Any, expected: typing.Any, path: str = "snapshot"
) -> None:
    if path.startswith("snapshot.standalone_apps."):
        if path.endswith(".window_state.geometry"):
            # Qt geometry is opaque and can change when Qt moves a restored frame
            # into the available screen geometry.
            return
        if path.endswith(".window_state.rect"):
            assert actual[2:] == expected[2:], (
                f"{path}: restored size {actual[2:]!r} != {expected[2:]!r}"
            )
            return
    if isinstance(expected, Mapping):
        assert isinstance(actual, Mapping), (
            f"{path}: expected mapping, got {type(actual).__name__}"
        )
        assert set(actual) == set(expected), (
            f"{path}: key mismatch "
            f"missing={sorted(set(expected) - set(actual))!r} "
            f"extra={sorted(set(actual) - set(expected))!r}"
        )
        for key in expected:
            _workspace_sweep_assert_snapshot_equal(
                actual[key], expected[key], f"{path}.{key}"
            )
        return
    if isinstance(expected, list):
        assert isinstance(actual, list), (
            f"{path}: expected list, got {type(actual).__name__}"
        )
        assert len(actual) == len(expected), (
            f"{path}: length mismatch {len(actual)} != {len(expected)}"
        )
        for index, expected_item in enumerate(expected):
            _workspace_sweep_assert_snapshot_equal(
                actual[index], expected_item, f"{path}[{index}]"
            )
        return
    assert actual == expected, f"{path}: {actual!r} != {expected!r}"


def _workspace_sweep_h5_attr_payload(
    fname: pathlib.Path, payload_path: str
) -> dict[str, typing.Any]:

    json_attrs = {
        "itool_state",
        "itool_window_state",
        "itool_provenance_spec",
        "manager_node_provenance_spec",
        "manager_node_live_source_spec",
        "manager_node_live_source_binding",
        "tool_state",
        "tool_window_state",
        "tool_source_spec",
        "tool_source_binding",
        "tool_input_provenance_spec",
        "tool_script_inputs",
        "tool_data_references",
    }
    node_path, _separator, _kind = payload_path.rpartition("/")
    attrs = _current_workspace_payload_attrs(fname, node_path)
    payload: dict[str, typing.Any] = {}
    for key, value in attrs.items():
        if isinstance(value, bytes):
            value = value.decode()
        elif isinstance(value, np.generic):
            value = value.item()
        elif isinstance(value, np.ndarray):
            value = value.tolist()
        if key in json_attrs and isinstance(value, str):
            decoded = json.loads(value)
            if key in {"itool_window_state", "tool_window_state"}:
                decoded.pop("geometry", None)
            payload[key] = decoded
        else:
            payload[key] = value
    return payload


def _assert_manual_limits_view_ranges(
    area: typing.Any, expected_limits: dict[str, list[float]]
) -> None:
    matched_dims: set[str] = set()
    for plot_item in area.axes:
        view_ranges = plot_item.getViewBox().viewRange()
        for axis, axis_dim in enumerate(plot_item.axis_dims_uniform):
            if axis_dim in expected_limits:
                matched_dims.add(axis_dim)
                np.testing.assert_allclose(view_ranges[axis], expected_limits[axis_dim])
    assert matched_dims == set(expected_limits)


def test_manager_workspace_load_preserves_added_time(
    qtbot,
    tmp_path: pathlib.Path,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    root_added = datetime.datetime(
        2024, 1, 2, 3, 4, 5, tzinfo=datetime.timezone(datetime.timedelta(hours=9))
    )
    child_added = datetime.datetime(
        2024, 1, 3, 4, 5, 6, tzinfo=datetime.timezone(datetime.timedelta(hours=-5))
    )
    tool_added = datetime.datetime(2024, 1, 4, 5, 6, 7, tzinfo=datetime.UTC)

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        root_index = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(test_data, _in_manager=True),
            show=False,
            created_time=root_added,
        )
        child_uid = manager.add_imagetool_child(
            erlab.interactive.imagetool.ImageTool(test_data + 1, _in_manager=True),
            root_index,
            show=False,
            created_time=child_added,
        )
        tool_uid = add_source_childtool(
            manager,
            _AddedTimeChildTool(test_data),
            root_index,
            show=False,
            created_time=tool_added,
        )

        fname = tmp_path / "added-time-load.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        assert manager._workspace_controller.loading._load_workspace_file(
            fname,
            replace=True,
            associate=False,
            mark_dirty=False,
            select=False,
        )

        assert manager._tool_graph.root_wrappers[root_index].created_time == root_added
        assert manager._child_node(child_uid).created_time == child_added
        assert manager._child_node(tool_uid).created_time == tool_added


def test_manager_workspace_load_warns_for_unavailable_colormap(
    qtbot,
    tmp_path: pathlib.Path,
    test_data,
    monkeypatch: pytest.MonkeyPatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:

    missing = "__erlab_missing_colormap__"
    dialogs: list[typing.Any] = []

    class _RecordingMessageDialog(QtWidgets.QDialog):
        def __init__(self, parent=None, **kwargs) -> None:
            super().__init__(parent)
            self.parent = parent
            self.kwargs = kwargs
            self._button_box = QtWidgets.QDialogButtonBox(self)
            dialogs.append(self)

        def exec(self):
            return QtWidgets.QDialog.DialogCode.Accepted

        def text(self) -> str:
            return str(self.kwargs.get("text", ""))

    monkeypatch.setattr(
        erlab.interactive.utils, "MessageDialog", _RecordingMessageDialog
    )

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        tool = erlab.interactive.imagetool.ImageTool(test_data, _in_manager=True)
        tool.slicer_area.set_colormap("viridis", gamma=1.5, reverse=True)
        manager.add_imagetool(tool, show=False)

        fname = tmp_path / "missing-cmap.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)

        with _edit_current_workspace_payload_attrs(fname) as attrs:
            state = json.loads(attrs["itool_state"])
            state["color"]["cmap"] = missing
            attrs["itool_state"] = json.dumps(state)

        assert manager._workspace_controller.loading._load_workspace_file(
            fname,
            replace=True,
            associate=False,
            mark_dirty=False,
            select=False,
        )

        props = manager.get_imagetool(0).slicer_area.colormap_properties
        assert props["cmap"] == erlab.interactive.options.model.colors.cmap.name
        assert props["gamma"] == pytest.approx(1.5)
        assert props["reverse"] is True

        colormap_dialogs = [
            dialog
            for dialog in dialogs
            if dialog.kwargs.get("title") == "Unavailable Colormap"
        ]
        assert len(colormap_dialogs) == 1
        assert colormap_dialogs[0].parent is manager
        assert missing in colormap_dialogs[0].kwargs["informative_text"]
        assert "0" in colormap_dialogs[0].kwargs["informative_text"]


def test_standalone_imagetool_restore_unavailable_colormap_has_no_manager_dialog(
    qtbot,
    test_data,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    missing = "__erlab_missing_colormap__"
    dialogs: list[typing.Any] = []

    class _RecordingMessageDialog:
        def __init__(self, *args, **kwargs) -> None:
            dialogs.append((args, kwargs))

        def exec(self):
            return QtWidgets.QDialog.DialogCode.Accepted

    monkeypatch.setattr(
        erlab.interactive.utils, "MessageDialog", _RecordingMessageDialog
    )

    tool = erlab.interactive.imagetool.ImageTool(test_data)
    qtbot.addWidget(tool)
    ds = tool.to_dataset()
    state = json.loads(ds.attrs["itool_state"])
    state["color"]["cmap"] = missing
    ds.attrs["itool_state"] = json.dumps(state)

    with pytest.warns(UserWarning, match="Failed to restore colormap settings"):
        restored = erlab.interactive.imagetool.ImageTool.from_dataset(ds)
    qtbot.addWidget(restored)

    assert dialogs == []


@pytest.mark.parametrize("saved_attr", [None, "not-a-date"], ids=["missing", "invalid"])
def test_manager_workspace_load_falls_back_for_legacy_or_invalid_added_time(
    qtbot,
    tmp_path: pathlib.Path,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
    saved_attr: str | None,
) -> None:

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(test_data, _in_manager=True),
            show=False,
        )
        fname = tmp_path / "legacy-added-time.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)

        with _edit_current_workspace_payload_attrs(fname) as attrs:
            if saved_attr is None:
                del attrs["manager_node_added_at"]
            else:
                attrs["manager_node_added_at"] = saved_attr

        assert manager._workspace_controller.loading._load_workspace_file(
            fname,
            replace=True,
            associate=False,
            mark_dirty=False,
            select=False,
        )

        loaded = manager._tool_graph.root_wrappers[0].created_time
        assert loaded.tzinfo is not None
        assert loaded.utcoffset() is not None


def test_manager_workspace_roundtrip_restores_manager_layout(
    qtbot,
    tmp_path: pathlib.Path,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        manager.show()
        root = erlab.interactive.imagetool.ImageTool(test_data, _in_manager=True)
        manager.add_imagetool(root, show=False)

        manager.resize(640, 520)
        manager.main_splitter.setSizes([220, 420])
        manager.right_splitter.setSizes([240, 140, 120])
        expected_layout = (
            manager._workspace_controller.saving._workspace_layout_snapshot()
        )
        assert "window_state" in expected_layout
        assert "geometry" not in expected_layout
        assert expected_layout["window_state"]["geometry"]
        expected_size = manager.size()
        expected_main_sizes = manager.main_splitter.sizes()
        expected_right_sizes = manager.right_splitter.sizes()

        fname = tmp_path / "manager-layout.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)

        manifest = _current_workspace_manifest(fname)
        assert manifest["manager_layout"] == expected_layout

        manager.resize(480, 500)
        manager.main_splitter.setSizes([120, 360])
        manager.right_splitter.setSizes([120, 250, 80])
        assert (
            manager._workspace_controller.saving._workspace_layout_snapshot()
            != expected_layout
        )

        assert manager._workspace_controller.loading._load_workspace_file(
            fname,
            replace=True,
            associate=True,
            mark_dirty=False,
            select=False,
        )
        qtbot.wait_until(
            lambda: (
                manager.size() == expected_size
                and manager.main_splitter.sizes() == expected_main_sizes
                and manager.right_splitter.sizes() == expected_right_sizes
            ),
            timeout=5000,
        )
        assert not manager.is_workspace_modified


def test_manager_workspace_import_does_not_restore_manager_layout(
    qtbot,
    tmp_path: pathlib.Path,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        manager.show()
        root = erlab.interactive.imagetool.ImageTool(test_data, _in_manager=True)
        manager.add_imagetool(root, show=False)

        manager.resize(640, 520)
        manager.main_splitter.setSizes([220, 420])
        manager.right_splitter.setSizes([240, 140, 120])
        import_fname = tmp_path / "import-layout.itws"
        manager._workspace_controller.saving._save_workspace_document(import_fname)

        manager.resize(480, 500)
        manager.main_splitter.setSizes([120, 360])
        manager.right_splitter.setSizes([120, 250, 80])
        current_layout = (
            manager._workspace_controller.saving._workspace_layout_snapshot()
        )

        manifest = _current_workspace_manifest(import_fname)
        assert manager._workspace_controller.loading._from_h5py_workspace_file(
            import_fname, manifest, mode="import", mark_dirty=True
        )
        assert (
            manager._workspace_controller.saving._workspace_layout_snapshot()
            == current_layout
        )

        assert manager._workspace_controller.loading._load_workspace_file(
            import_fname,
            replace=False,
            mark_dirty=True,
            select=False,
            associate=False,
        )
        assert (
            manager._workspace_controller.saving._workspace_layout_snapshot()
            == current_layout
        )


def test_eager_tool_reference_does_not_read_associated_workspace(
    test_data,
    monkeypatch,
    tmp_path: pathlib.Path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        loader = manager._workspace_controller.loading
        manager._workspace_state.path = tmp_path / "associated.itws"
        manager.add_imagetool(
            itool(test_data, manager=False, execute=False), uid="same-id", show=False
        )
        reference = {"kind": "manager_node", "node_uid": "same-id"}
        ds = xr.Dataset(
            attrs={
                _persistence_constants.TOOL_DATA_REFERENCES_ATTR: json.dumps(
                    {"data": reference}
                )
            }
        )
        monkeypatch.setattr(
            loader,
            "_saved_workspace_reference_source_data_for_uid",
            lambda *_args, **_kwargs: pytest.fail(
                "an eager import must not read the associated workspace"
            ),
        )

        _parent_data, resolver = loader._workspace_tool_restore_references(
            ds,
            parent_target=None,
            loaded_targets_by_uid={},
        )

        assert resolver(reference) is None


def test_pending_tool_reference_reads_owner_workspace(
    tmp_path, manager_context, test_data
):
    imported = tmp_path / "imported.itws"
    associated = tmp_path / "associated.itws"
    with manager_context() as manager:
        manager.add_imagetool(
            itool(test_data, manager=False, execute=False), show=False
        )
        manager.create_figure_from_targets((0,), show=False)
        manager._workspace_controller.saving._save_workspace_document(imported)

    with manager_context() as manager:
        manager.add_imagetool(
            itool(test_data + 100, manager=False, execute=False), show=False
        )
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(associated)
        loader = controller.loading
        assert loader._load_workspace_file(
            associated, replace=True, associate=True, mark_dirty=False, select=False
        )
        assert loader._load_workspace_file(
            imported, replace=False, associate=False, mark_dirty=True, select=False
        )
        (figure_uid,) = manager._figure_uids()
        owner = manager._child_node(figure_uid)
        source_uid = manager._node_for_target(1).uid
        manager.remove_imagetool(1)

        # Apply the recorded transform to the scan from the imported file.
        reference = {
            "kind": "manager_node",
            "node_uid": source_uid,
            "source_spec": full_data(RenameOperation(name="transformed")).model_dump(
                mode="json"
            ),
        }
        ds = xr.Dataset(
            attrs={
                _persistence_constants.TOOL_DATA_REFERENCES_ATTR: json.dumps(
                    {"data": reference}
                )
            }
        )
        _, resolver = loader._workspace_tool_restore_references(
            ds, parent_target=None, owner_node=owner
        )
        restored = (
            erlab.interactive.utils.ToolWindow._resolve_saved_tool_data_reference(
                "data",
                reference,
                ds,
                source_parent_data=None,
                reference_resolver=resolver,
            )
        )
        xr.testing.assert_identical(restored, test_data.rename("transformed"))


@pytest.mark.parametrize("damage", ["missing", "mismatch", "tool"])
def test_saved_workspace_reference_rejects_wrong_source(
    tmp_path, manager_context, test_data, damage
):
    path = tmp_path / "workspace.itws"
    with manager_context() as manager:
        manager.add_imagetool(
            itool(test_data, manager=False, execute=False), show=False
        )
        uid = manager._node_for_target(0).uid
        if damage == "tool":
            uid = add_source_childtool(
                manager, _WorkspaceSweepChildTool(test_data), 0, show=False
            )
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(path)
        manager.remove_imagetool(0)

        if damage == "mismatch":
            with _edit_current_workspace_payload_attrs(path) as attrs:
                attrs["manager_node_uid"] = "different-source"
        elif damage == "missing":
            uid = "missing-source"
        assert (
            controller.loading._saved_workspace_reference_source_data_for_uid(
                uid,
                snapshot_token=None,
                data_role="displayed",
                owner_node=None,
                reference_datasets=None,
                workspace_path=path,
            )
            is None
        )


def test_manager_workspace_roundtrip_restores_loader_and_standalone_apps(
    qtbot,
    tmp_path: pathlib.Path,
    test_data,
    example_data_dir: pathlib.Path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:

    loader_name = next(
        name for name in erlab.io.loaders if erlab.io.loaders[name].file_dialog_methods
    )
    name_filter = next(iter(erlab.io.loaders[loader_name].file_dialog_methods))
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        manager.show()
        root = erlab.interactive.imagetool.ImageTool(test_data, _in_manager=True)
        manager.add_imagetool(root, show=False)

        manager._recent_directory = str(example_data_dir)
        manager._recent_name_filter = name_filter
        metadata_source = erlab.io.metadata.ExcelMetadataSource(
            tmp_path / "metadata.xlsx",
            sheet_name="Measurements",
            file_name_column="File",
            coordinate_mapping={"Temperature": "sample_temp"},
        )
        shared_loader_kwargs = {
            "single": True,
            "metadata": metadata_source,
        }
        shared_loader_extensions = {"coordinate_attrs": ["shared"]}
        manager._set_shared_loader_options(
            loader_name,
            shared_loader_kwargs,
            shared_loader_extensions,
        )

        manager.show_explorer()
        explorer = manager.explorer
        explorer.resize(682, 444)
        explorer.add_tab(root_path=example_data_dir, loader_name=loader_name)
        qtbot.wait_until(lambda: explorer.tab_widget.count() == 2, timeout=5000)
        explorer.tab_widget.setCurrentIndex(1)
        explorer.current_explorer._preview_check.setChecked(True)
        explorer.current_explorer._tree_view.sortByColumn(
            0, QtCore.Qt.SortOrder.DescendingOrder
        )
        assert explorer.loader_kwargs_by_name()[loader_name] == shared_loader_kwargs
        assert (
            explorer.loader_extensions_by_name()[loader_name]
            == shared_loader_extensions
        )
        expected_explorer_size = explorer.size()
        explorer.hide()
        qtbot.wait_until(lambda: not explorer.isVisible(), timeout=5000)

        manager.show_ptable()
        ptable = manager.ptable_window
        ptable.resize(825, 650)
        ptable._set_selection_state(
            [6, 8], current_atomic_number=8, anchor_atomic_number=6
        )
        ptable._plot_atomic_number = 6
        ptable._plot_target_user_selected = True
        ptable.hv_edit.setText("80")
        ptable.workfunction_edit.setText("4.5")
        ptable.max_harmonic_spin.setValue(3)
        ptable.notation_combo.setCurrentIndex(ptable.notation_combo.findData("iupac"))
        ptable._refresh_window_state(ensure_visible=False)

        fname = tmp_path / "loader-standalone.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        expected_ptable_size = ptable.size()
        expected_ptable_frame_size = ptable.frameGeometry().size()

        manifest = _current_workspace_manifest(fname)
        assert manifest["loader_state"]["recent_directory"] == str(example_data_dir)
        assert manifest["loader_state"]["recent_name_filter"] == name_filter
        saved_manager_kwargs = manifest["loader_state"][
            "manager_loader_kwargs_by_filter"
        ][name_filter]
        assert saved_manager_kwargs["single"] is True
        assert (
            saved_manager_kwargs["metadata"]["__erlab_spreadsheet_metadata_source__"][
                "sheet_name"
            ]
            == "Measurements"
        )
        app_state = manifest["standalone_apps"]["apps"]
        assert not app_state["explorer"]["window_state"]["visible"]
        assert app_state["explorer"]["active_tab"] == 1
        saved_explorer_kwargs = app_state["explorer"]["loader_kwargs_by_name"][
            loader_name
        ]
        assert saved_explorer_kwargs["single"] is True
        assert (
            saved_explorer_kwargs["metadata"]["__erlab_spreadsheet_metadata_source__"][
                "sheet_name"
            ]
            == "Measurements"
        )
        assert app_state["ptable"]["window_state"]["visible"]
        assert app_state["ptable"]["window_state"]["rect"][2:] == [
            expected_ptable_size.width(),
            expected_ptable_size.height(),
        ]
        assert app_state["ptable"]["selected_atomic_numbers"] == [6, 8]

        manager._close_standalone_app("explorer")
        manager._close_standalone_app("ptable")
        manager._recent_directory = None
        manager._recent_name_filter = None
        manager._recent_loader_kwargs_by_filter.clear()
        manager._recent_loader_extensions_by_filter.clear()

        assert manager._workspace_controller.loading._load_workspace_file(
            fname,
            replace=True,
            associate=True,
            mark_dirty=False,
            select=False,
        )

        assert manager._recent_directory == str(example_data_dir)
        assert manager._recent_name_filter == name_filter
        restored_manager_kwargs = manager._recent_loader_kwargs_by_filter[name_filter]
        assert restored_manager_kwargs["single"] is True
        restored_metadata = restored_manager_kwargs["metadata"]
        assert isinstance(restored_metadata, erlab.io.metadata.ExcelMetadataSource)
        assert restored_metadata.sheet_name == "Measurements"
        assert restored_metadata.coordinate_mapping == {"Temperature": "sample_temp"}
        assert (
            manager._recent_loader_extensions_by_filter[name_filter]
            == shared_loader_extensions
        )

        assert "explorer" not in manager._standalone_app_windows
        assert manager._standalone_app_pending_states["explorer"]["active_tab"] == 1
        restored_ptable = manager.ptable_window
        assert restored_ptable.isVisible()
        restored_screen = restored_ptable.screen()
        assert restored_screen is not None
        available_geometry = restored_screen.availableGeometry()
        restored_frame = restored_ptable.frameGeometry()
        effective_minimum_size = restored_ptable.minimumSizeHint().expandedTo(
            restored_ptable.minimumSize()
        )
        if expected_ptable_frame_size.width() <= available_geometry.width():
            assert restored_ptable.width() == expected_ptable_size.width()
        if expected_ptable_frame_size.height() <= available_geometry.height():
            assert restored_ptable.height() == expected_ptable_size.height()
        assert restored_ptable.width() <= max(
            expected_ptable_size.width(),
            available_geometry.width(),
            effective_minimum_size.width(),
        )
        assert restored_ptable.height() <= max(
            expected_ptable_size.height(),
            available_geometry.height(),
            effective_minimum_size.height(),
        )
        assert available_geometry.intersects(restored_frame)
        assert (
            available_geometry.top()
            <= restored_frame.top()
            <= available_geometry.bottom()
        )
        assert restored_ptable.selected_atomic_numbers == (6, 8)
        assert restored_ptable._plot_atomic_number == 6
        assert restored_ptable.hv_edit.text() == "80"
        assert restored_ptable.workfunction_edit.text() == "4.5"
        assert restored_ptable.max_harmonic == 3
        assert restored_ptable.current_notation == "iupac"

        manager.show_explorer()
        restored_explorer = manager.explorer
        qtbot.wait_until(restored_explorer.isVisible, timeout=5000)
        assert restored_explorer.size() == expected_explorer_size
        assert restored_explorer.tab_widget.count() == 2
        assert restored_explorer.tab_widget.currentIndex() == 1
        restored_tab = restored_explorer.current_explorer
        assert restored_tab is not None
        assert restored_tab.current_directory == example_data_dir
        assert restored_tab.loader_name == loader_name
        assert restored_tab._preview_check.isChecked()
        assert restored_tab._fs_model._sort_order == QtCore.Qt.SortOrder.DescendingOrder
        restored_explorer_kwargs = restored_explorer.loader_kwargs_by_name()[
            loader_name
        ]
        assert restored_explorer_kwargs["single"] is True
        assert isinstance(
            restored_explorer_kwargs["metadata"],
            erlab.io.metadata.ExcelMetadataSource,
        )
        assert (
            restored_explorer.loader_extensions_by_name()[loader_name]
            == shared_loader_extensions
        )


def test_manager_workspace_roundtrip_restores_full_serializable_state(
    qtbot,
    tmp_path: pathlib.Path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:

    source_path = tmp_path / "source-root.h5"
    root_data = _workspace_sweep_data("root", offset=10.0)
    peer_data = _workspace_sweep_data("peer", offset=200.0)
    root_created = datetime.datetime(2024, 2, 3, 4, 5, 6, tzinfo=datetime.UTC)
    peer_created = datetime.datetime(2024, 2, 4, 5, 6, 7, tzinfo=datetime.UTC)
    child_created = datetime.datetime(2024, 2, 5, 6, 7, 8, tzinfo=datetime.UTC)
    tool_created = datetime.datetime(2024, 2, 6, 7, 8, 9, tzinfo=datetime.UTC)
    figure_created = datetime.datetime(2024, 2, 7, 8, 9, 10, tzinfo=datetime.UTC)
    root_marker = "snapshot-root"
    peer_marker = "snapshot-peer"
    child_marker = "snapshot-child-image"
    nested_marker = "snapshot-nested-image"
    child_tool_marker = "snapshot-child-tool"
    output_marker = "snapshot-output-image"
    figure_marker = "snapshot-figure-tool"
    root_source_marker = "snapshot-root-source"

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        manager.show()

        root_tool = erlab.interactive.imagetool.ImageTool(root_data, _in_manager=True)
        _configure_workspace_sweep_imagetool(root_tool, source_file=source_path)
        root_provenance = _workspace_test_file_spec(source_path)
        manager.add_imagetool(
            root_tool,
            show=False,
            uid="root-watched",
            snapshot_token=root_marker,
            source_snapshot_token=root_source_marker,
            created_time=root_created,
            watched_var=("root_data", "watch-root-uid"),
            watched_workspace_link_id=manager._operations.graph.link_id,
            watched_source_label="notebook-a",
            watched_source_uid="kernel-a",
            watched_connected=False,
            source_input_ndim=root_data.ndim,
            provenance_spec=root_provenance,
        )
        manager.rename_imagetool(0, "root-renamed")

        peer_tool = erlab.interactive.imagetool.ImageTool(peer_data, _in_manager=True)
        peer_tool.setGeometry(7, 90, 792, 360)
        peer_tool.slicer_area.set_colormap("magma", gamma=0.8, update=False)
        manager.add_imagetool(
            peer_tool,
            show=True,
            uid="root-peer",
            snapshot_token=peer_marker,
            created_time=peer_created,
        )

        manager.link_imagetools(0, 1, link_colors=False)
        model = manager.tree_view._model
        assert model.dropMimeData(
            model.mimeData([model.index(0, 0)]),
            QtCore.Qt.DropAction.MoveAction,
            model.rowCount(),
            0,
            QtCore.QModelIndex(),
        )
        assert manager._tool_graph.displayed_indices == [1, 0]

        source_data, _state = root_tool.slicer_area.persistence_data_and_state()
        child_binding = ImageToolSelectionSourceBinding(
            selection_mode="isel",
            selection_indexers={"z": 1},
            transpose_dims=("x", "y", "eV"),
            squeeze=True,
        )
        child_source_spec = child_binding.materialize(source_data)
        child_data = child_source_spec.apply(source_data).rename("child-image")
        child_tool = erlab.interactive.imagetool.ImageTool(child_data, _in_manager=True)
        child_tool.setGeometry(80, 130, 696, 310)
        child_tool.slicer_area.set_colormap(
            "plasma", gamma=1.2, reverse=True, update=False
        )
        child_uid = manager.add_imagetool_child(
            child_tool,
            0,
            show=True,
            uid="child-image",
            snapshot_token=child_marker,
            created_time=child_created,
            provenance_spec=script(
                start_label="Build child image",
                seed_code="derived = data.isel(z=1).squeeze()",
                active_name="derived",
            ),
            source_spec=child_source_spec,
            source_binding=child_binding,
            source_auto_update=True,
            source_state="stale",
        )

        nested_data = child_data.copy(deep=True).rename("nested-image")
        nested_tool = erlab.interactive.imagetool.ImageTool(
            nested_data, _in_manager=True
        )
        nested_tool.setGeometry(80, 160, 696, 480)
        manager.add_imagetool_child(
            nested_tool,
            child_uid,
            show=True,
            uid="nested-image",
            snapshot_token=nested_marker,
            created_time=child_created + datetime.timedelta(seconds=1),
            provenance_spec=full_data(RenameOperation(name="nested-image")),
        )

        tool_binding = ImageToolSelectionSourceBinding(
            selection_mode="isel",
            selection_indexers={"z": 0},
            transpose_dims=("x", "y", "eV"),
            squeeze=True,
        )
        tool_source_spec = tool_binding.materialize(source_data)
        tool_data = tool_source_spec.apply(source_data).rename("sweep-tool-data")
        extra_data = tool_data.mean("eV").rename("sweep-tool-extra")
        tool_data.attrs = {"sample": "sweep-tool-data"}
        extra_data.attrs = {"sample": "sweep-tool-extra"}
        child_window = _WorkspaceSweepChildTool(tool_data, extra_data=extra_data)
        child_window.setGeometry(160, 170, 360, 270)
        child_window._tool_display_name = "Sweep Child Display"
        child_window.tool_status = _WorkspaceSweepToolState(
            value=7,
            mode="configured",
            weights=[0.25, 0.5, 0.75],
            options={"snap": True, "labels": ["alpha", "beta"]},
        )
        child_window.set_script_inputs(
            (
                ScriptInput(
                    name="data",
                    data_role="source",
                    source_spec=tool_source_spec,
                    provenance_spec=root_provenance,
                ),
            ),
            primary_input="data",
            auto_update=True,
            state="unavailable",
        )
        child_tool_uid = manager.add_childtool(
            child_window,
            script_inputs={"data": 0},
            show=False,
            uid="sweep-child-tool",
            snapshot_token=child_tool_marker,
            created_time=tool_created,
        )

        output_data = child_window.output_imagetool_data("workspace-sweep.primary")
        assert output_data is not None
        output_tool = erlab.interactive.imagetool.ImageTool(
            output_data, _in_manager=True
        )
        output_tool.setGeometry(80, 200, 696, 480)
        output_tool.slicer_area.set_colormap(
            "cividis", gamma=0.9, reverse=False, update=False
        )
        output_child_uid = manager.add_imagetool_child(
            output_tool,
            child_tool_uid,
            show=True,
            uid="sweep-output-image",
            snapshot_token=output_marker,
            created_time=tool_created + datetime.timedelta(seconds=1),
            output_id="workspace-sweep.primary",
            source_auto_update=True,
            source_state="stale",
        )

        figure_data = _workspace_sweep_data("figure", offset=500.0).isel(eV=0)
        figure_data.attrs = {"sample": "figure"}
        figure_extra = figure_data.mean("z").rename("figure-extra")
        figure_extra.attrs = {"sample": "figure-extra"}
        figure_tool = _WorkspaceSweepFigureTool(
            figure_data.rename("figure-primary"),
            extra_data=figure_extra,
        )
        figure_tool.setGeometry(210, 220, 420, 320)
        figure_tool._tool_display_name = "Sweep Figure Display"
        figure_tool.tool_status = _WorkspaceSweepToolState(
            value=11,
            mode="figure",
            weights=[1.5],
            options={"layout": "standalone"},
        )
        figure_uid = manager.add_figuretool(
            figure_tool,
            show=False,
            uid="sweep-figure-tool",
            snapshot_token=figure_marker,
            created_time=figure_created,
        )

        name_filter = "Xarray DataArray (*.h5)"
        manager._recent_directory = str(tmp_path)
        manager._recent_name_filter = name_filter
        manager._recent_loader_kwargs_by_filter[name_filter] = {"single": True}
        manager._recent_loader_extensions_by_filter[name_filter] = {
            "coordinate_attrs": ["manager"]
        }
        manager._workspace_controller._loader_state = (
            workspace_format.WorkspaceLoaderState(
                explorer_loader_kwargs_by_name={"xarray": {"single": False}},
                explorer_loader_extensions_by_name={
                    "xarray": {"coordinate_attrs": ["explorer"]}
                },
            )
        )
        manager._standalone_app_pending_states["explorer"] = {
            "window_state": {"visible": False, "rect": [10, 20, 333, 222]},
            "tabs": [
                {
                    "root_path": str(tmp_path),
                    "loader_name": None,
                    "preview": True,
                    "selected_paths": [str(source_path)],
                    "sort_column": 1,
                    "sort_order": "descending",
                    "splitter_sizes": [120, 240],
                    "preview_splitter_sizes": [80, 160],
                }
            ],
            "active_tab": 0,
            "loader_kwargs_by_name": {"xarray": {"single": False}},
            "loader_extensions_by_name": {"xarray": {"coordinate_attrs": ["explorer"]}},
        }
        manager.show_ptable()
        ptable = manager.ptable_window
        ptable._set_selection_state(
            [6, 8], current_atomic_number=8, anchor_atomic_number=6
        )
        ptable._plot_atomic_number = 6
        ptable._plot_target_user_selected = True
        ptable.hv_edit.setText("120.5")
        ptable.workfunction_edit.setText("4.35")
        ptable.max_harmonic_spin.setValue(4)
        ptable.notation_combo.setCurrentIndex(ptable.notation_combo.findData("iupac"))
        ptable._refresh_window_state(ensure_visible=False)
        qtbot.wait(100)

        fname = tmp_path / "maximal-state.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        expected_snapshot = _workspace_sweep_runtime_snapshot(manager)
        expected_data_items = _workspace_sweep_data_items(manager)

        root_attrs, generation = workspace_arrays._read_workspace_header(fname)
        assert generation is not None
        manifest = generation.manifest
        assert root_attrs["imagetool_workspace_schema_version"] == (
            workspace_format._current_workspace_schema_version()
        )
        assert manifest["root_order"] == [1, 0]
        assert manifest["workspace_link_id"] == manager._operations.graph.link_id
        assert manifest["loader_state"] == expected_snapshot["loader_state"]
        assert manifest["standalone_apps"] == expected_snapshot["standalone_apps"]

        entries = {entry["uid"]: entry for entry in manifest["nodes"]}
        assert set(entries) == {
            "root-watched",
            "root-peer",
            "child-image",
            "nested-image",
            child_tool_uid,
            output_child_uid,
            figure_uid,
        }
        assert entries["root-watched"]["path"] == "0"
        assert entries["root-peer"]["path"] == "1"
        assert entries["child-image"]["path"] == "0/childtools/child-image"
        assert (
            entries["nested-image"]["path"]
            == "0/childtools/child-image/childtools/nested-image"
        )
        assert entries[child_tool_uid]["kind"] == "tool"
        assert (
            entries[output_child_uid]["path"]
            == f"0/childtools/{child_tool_uid}/childtools/{output_child_uid}"
        )
        assert entries[figure_uid]["path"] == f"figures/{figure_uid}"
        linked_entries = [entry for entry in entries.values() if "link_group" in entry]
        assert {entry["uid"] for entry in linked_entries} == {
            "root-watched",
            "root-peer",
        }
        assert {entry["link_colors"] for entry in linked_entries} == {False}

        root_payload = _workspace_sweep_h5_attr_payload(fname, "0/imagetool")
        assert {
            "itool_state",
            "itool_title",
            "itool_name",
            "itool_window_state",
            "manager_node_uid",
            "manager_node_kind",
            "manager_node_snapshot_token",
            "manager_node_source_snapshot_token",
            "manager_node_added_at",
            "manager_node_source_input_ndim",
            "manager_node_watched_varname",
            "manager_node_watched_uid",
            "manager_node_watched_workspace_link_id",
            "manager_node_watched_source_label",
            "manager_node_watched_source_uid",
            "manager_node_watched_connected",
        } <= set(root_payload)
        assert not {
            "itool_provenance_spec",
            "manager_node_live_source_spec",
            "manager_node_source_auto_update",
        }.intersection(root_payload)
        assert "manager_node_provenance_spec" not in root_payload
        assert root_payload["manager_node_watched_connected"] is False
        assert root_payload["manager_node_source_input_ndim"] == root_data.ndim
        assert "filter_operation" not in root_payload["itool_state"]
        document = workspace_format._workspace_operation_graph(manifest)
        assert document.display_filter(
            "root-watched"
        ).operation == GaussianFilterOperation(sigma={"x": 0.5})
        assert root_payload["itool_state"]["slice"]["snap_to_data"] is True
        assert root_payload["itool_state"]["slice"]["twin_coord_names"] == [
            "temperature"
        ]
        assert root_payload["itool_state"]["plotitem_states"][0]["roi_states"]
        assert (
            root_payload["itool_state"]["plotitem_states"][0]["guideline_state"][
                "count"
            ]
            == 2
        )

        child_payload = _workspace_sweep_h5_attr_payload(
            fname, "0/childtools/child-image/imagetool"
        )
        assert "manager_node_output_id" not in child_payload
        assert "manager_node_source_state" not in child_payload
        assert document.pending_updates["child-image"] == "stale"
        assert "manager_node_source_auto_update" not in child_payload
        assert "manager_node_live_source_spec" not in child_payload
        child_reader = document.declarations["child-image"]
        assert (
            child_reader.auto
            if "child-image" not in document.entries
            else document.entries["child-image"].auto
        )
        assert child_reader.selection.selection_spec() == child_source_spec
        assert "manager_node_live_source_binding" not in child_payload

        output_payload = _workspace_sweep_h5_attr_payload(
            fname,
            f"0/childtools/{child_tool_uid}/childtools/{output_child_uid}/imagetool",
        )
        assert "manager_node_output_id" not in output_payload
        output_reader = document.declarations[output_child_uid]
        assert output_reader.selection.source.output_id == "workspace-sweep.primary"
        assert "manager_node_source_state" not in output_payload
        assert document.pending_updates[output_child_uid] == "stale"
        assert "manager_node_source_auto_update" not in output_payload
        assert (
            output_reader.auto
            if output_child_uid not in document.entries
            else document.entries[output_child_uid].auto
        )
        assert "manager_node_live_source_spec" not in output_payload
        assert "manager_node_live_source_binding" not in output_payload

        tool_payload = _workspace_sweep_h5_attr_payload(
            fname, "0/childtools/sweep-child-tool/tool"
        )
        figure_payload = _workspace_sweep_h5_attr_payload(
            fname, f"figures/{figure_uid}/tool"
        )
        assert tool_payload["tool_state"] == child_window.tool_status.model_dump(
            mode="json"
        )
        assert "tool_source_state" not in tool_payload
        assert document.pending_updates[child_tool_uid] == "unavailable"
        assert tool_payload["tool_source_auto_update"] is True
        assert tool_payload["tool_script_inputs"] == [
            item.model_dump(mode="json") for item in child_window.script_inputs
        ]
        assert tool_payload["tool_primary_input"] == "data"
        assert "tool_source_spec" not in tool_payload
        assert "tool_source_binding" not in tool_payload
        assert "manager_node_provenance_spec" not in figure_payload
        assert "tool_input_provenance_spec" not in tool_payload
        with h5py.File(fname, "r") as h5_file:
            tool_group = h5_file[
                _current_workspace_payload_path(fname, "0/childtools/sweep-child-tool")
            ]
            assert "auxiliary" in tool_group
            assert (
                tool_group["auxiliary"].attrs[
                    _persistence_constants.TOOL_DATA_BLOB_NAME_ATTR
                ]
                == extra_data.name
            )

        assert manager._workspace_controller.loading._load_workspace_file(
            fname,
            replace=True,
            associate=True,
            mark_dirty=False,
            select=False,
        )
        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)
        qtbot.wait_until(lambda: figure_uid in manager._tool_graph.figure_uids)

        actual_data_items = _workspace_sweep_data_items(manager)
        actual_snapshot = _workspace_sweep_runtime_snapshot(manager)
        _workspace_sweep_assert_snapshot_equal(actual_snapshot, expected_snapshot)
        _workspace_sweep_assert_data_items_equal(actual_data_items, expected_data_items)
        assert not manager.is_workspace_modified


def test_manager_workspace_loader_state_does_not_create_explorer_app_state(
    qtbot,
    tmp_path: pathlib.Path,
    test_data,
    example_data_dir: pathlib.Path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:

    loader_name = next(
        name for name in erlab.io.loaders if erlab.io.loaders[name].file_dialog_methods
    )
    name_filter = next(iter(erlab.io.loaders[loader_name].file_dialog_methods))
    explorer_kwargs = {loader_name: {"single": True}}
    explorer_extensions = {loader_name: {"coordinate_attrs": ["shared"]}}
    root = erlab.interactive.imagetool.ImageTool(test_data, _in_manager=True)
    qtbot.addWidget(root)

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        manager.show()
        manager.add_imagetool(root, show=False)
        manager._recent_directory = str(example_data_dir)
        manager._recent_name_filter = name_filter
        manager._set_shared_loader_options(
            loader_name,
            explorer_kwargs[loader_name],
            explorer_extensions[loader_name],
        )

        fname = tmp_path / "loader-no-explorer.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        manifest = _current_workspace_manifest(fname)
        assert manifest["loader_state"]["explorer_loader_kwargs_by_name"] == (
            explorer_kwargs
        )
        assert "explorer" not in manifest["standalone_apps"]["apps"]

        manager._workspace_controller._loader_state = (
            workspace_format.WorkspaceLoaderState()
        )
        manager._recent_directory = None
        manager._recent_name_filter = None
        manager._recent_loader_kwargs_by_filter.clear()
        manager._recent_loader_extensions_by_filter.clear()

        assert manager._workspace_controller.loading._load_workspace_file(
            fname,
            replace=True,
            associate=True,
            mark_dirty=False,
            select=False,
        )
        assert "explorer" not in manager._standalone_app_pending_states

        manager._mark_workspace_layout_dirty()
        assert _request_workspace_save_and_wait(qtbot, manager)
        manifest = _current_workspace_manifest(fname)
        assert "explorer" not in manifest["standalone_apps"]["apps"]
        assert manifest["loader_state"]["explorer_loader_kwargs_by_name"] == (
            explorer_kwargs
        )

        manager.show_explorer()
        explorer = manager.explorer
        assert (
            explorer.loader_kwargs_by_name()[loader_name]
            == explorer_kwargs[loader_name]
        )
        assert (
            explorer.loader_extensions_by_name()[loader_name]
            == explorer_extensions[loader_name]
        )


def test_workspace_loader_and_standalone_app_state_edge_cases(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        controller = manager._workspace_controller
        loader = controller.loading
        saver = controller.saving

        loader._restore_workspace_loader_state({"loader_state": []})
        loader._restore_workspace_loader_state(
            {"loader_state": {"manager_loader_kwargs_by_filter": []}}
        )

        loader_calls: list[
            tuple[dict[str, dict[str, typing.Any]], dict[str, dict[str, typing.Any]]]
        ] = []

        class _LoaderStateExplorer(QtWidgets.QWidget):
            def apply_loader_state(
                self,
                *,
                kwargs_by_name: dict[str, dict[str, typing.Any]],
                extensions_by_name: dict[str, dict[str, typing.Any]],
            ) -> None:
                loader_calls.append((kwargs_by_name, extensions_by_name))

        explorer = _LoaderStateExplorer()
        qtbot.addWidget(explorer)
        manager._standalone_app_windows["explorer"] = explorer
        loader._restore_workspace_loader_state(
            {
                "loader_state": {
                    "explorer_loader_kwargs_by_name": {"example": {"single": True}},
                    "explorer_loader_extensions_by_name": {
                        "example": {"coordinate_attrs": ["sample"]}
                    },
                }
            }
        )
        assert loader_calls == [
            (
                {"example": {"single": True}},
                {"example": {"coordinate_attrs": ["sample"]}},
            )
        ]
        manager._standalone_app_windows.pop("explorer")

        assert controller._validated_standalone_app_state("missing", {}) is None
        assert (
            controller._validated_standalone_app_state("explorer", {"tabs": "bad"})
            is None
        )

        manager._standalone_app_pending_states["ptable"] = {
            "window_state": {"visible": False},
            "selected_atomic_numbers": [1],
        }
        snapshot = saver._workspace_standalone_apps_snapshot()
        assert snapshot["apps"]["ptable"]["selected_atomic_numbers"] == [1]

        loader._restore_standalone_apps_state({"standalone_apps": []})
        loader._restore_standalone_apps_state({"standalone_apps": {"apps": []}})
        loader._restore_standalone_apps_state(
            {"standalone_apps": {"apps": {"missing": {}}}}
        )

        manager.show_ptable()
        ptable = manager.ptable_window
        assert ptable.isVisible()
        hidden_ptable_state = ptable.workspace_state_payload()
        hidden_ptable_state["window_state"]["visible"] = False
        loader._restore_standalone_apps_state(
            {"standalone_apps": {"apps": {"ptable": hidden_ptable_state}}}
        )
        assert not ptable.isVisible()

        widget = QtWidgets.QWidget()
        qtbot.addWidget(widget)
        manager._apply_standalone_app_state("missing", widget, {})


def test_workspace_loader_snapshot_keeps_runtime_metadata_source(
    qtbot,
    tmp_path: pathlib.Path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        source = erlab.io.metadata.ExcelMetadataSource(
            tmp_path / "metadata.xlsx",
            sheet_name="Measurements",
            file_name_column="File",
            coordinate_mapping={"Temperature": "sample_temp"},
        )
        manager._set_shared_loader_options(
            "example",
            {"metadata": source},
            {},
        )

        payload = (
            manager._workspace_controller.saving._workspace_loader_state_snapshot()
        )

        serialized_metadata = payload["explorer_loader_kwargs_by_name"]["example"][
            "metadata"
        ]
        assert "__erlab_spreadsheet_metadata_source__" in serialized_metadata
        runtime_metadata = (
            manager._workspace_controller._loader_state.explorer_loader_kwargs_by_name[
                "example"
            ]["metadata"]
        )
        assert runtime_metadata is source
        shared_kwargs, _shared_extensions = manager._shared_loader_state()
        assert shared_kwargs["example"]["metadata"] is source


def test_workspace_loader_restore_skips_invalid_metadata_entries(
    qtbot,
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    valid_source = erlab.io.metadata.ExcelMetadataSource(
        tmp_path / "metadata.xlsx",
        file_name_column="File",
        coordinate_mapping={"Temperature": "sample_temp"},
    )
    valid_kwargs = _serialize_loader_kwargs({"single": True, "metadata": valid_source})
    invalid_kwargs = {
        "metadata": {
            "__erlab_spreadsheet_metadata_source__": {
                "type": "google_sheets",
                "share_url": "not a Google Sheets link",
            }
        }
    }

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        with caplog.at_level(logging.WARNING, logger=workspace_loading.__name__):
            manager._workspace_controller.loading._restore_workspace_loader_state(
                {
                    "loader_state": {
                        "recent_name_filter": "Valid files (*.dat)",
                        "manager_loader_kwargs_by_filter": {
                            "Valid files (*.dat)": valid_kwargs,
                            "Invalid files (*.bad)": invalid_kwargs,
                        },
                        "explorer_loader_kwargs_by_name": {
                            "example": valid_kwargs,
                            "broken": invalid_kwargs,
                        },
                    }
                }
            )

        manager_kwargs = manager._recent_loader_kwargs_by_filter
        assert set(manager_kwargs) == {"Valid files (*.dat)"}
        assert isinstance(
            manager_kwargs["Valid files (*.dat)"]["metadata"],
            erlab.io.metadata.ExcelMetadataSource,
        )
        explorer_kwargs = (
            manager._workspace_controller._loader_state.explorer_loader_kwargs_by_name
        )
        assert set(explorer_kwargs) == {"example"}
        assert isinstance(
            explorer_kwargs["example"]["metadata"],
            erlab.io.metadata.ExcelMetadataSource,
        )
        assert (
            sum(
                record.name == workspace_loading.__name__
                and record.levelno == logging.WARNING
                for record in caplog.records
            )
            == 2
        )


def test_manager_workspace_import_does_not_restore_standalone_apps(
    qtbot,
    tmp_path: pathlib.Path,
    test_data,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        manager.show()
        root = erlab.interactive.imagetool.ImageTool(test_data, _in_manager=True)
        manager.add_imagetool(root, show=False)
        manager.show_ptable()
        ptable = manager.ptable_window
        ptable.hv_edit.setText("120")
        ptable._set_selection_state(
            [8], current_atomic_number=8, anchor_atomic_number=8
        )
        ptable._refresh_window_state(ensure_visible=False)

        fname = tmp_path / "import-standalone.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)

        ptable.hv_edit.setText("30")
        ptable._set_selection_state(
            [1], current_atomic_number=1, anchor_atomic_number=1
        )
        ptable._refresh_window_state(ensure_visible=False)

        manifest = _current_workspace_manifest(fname)
        assert manager._workspace_controller.loading._from_h5py_workspace_file(
            fname, manifest, mode="import", mark_dirty=True
        )
        assert ptable.hv_edit.text() == "30"
        assert ptable.selected_atomic_numbers == (1,)

        assert manager._workspace_controller.loading._load_workspace_file(
            fname,
            replace=False,
            mark_dirty=True,
            select=False,
            associate=False,
        )
        assert ptable.hv_edit.text() == "30"
        assert ptable.selected_atomic_numbers == (1,)


def test_manager_workspace_restore_layout_ignores_missing_or_invalid_values(
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        layout = manager._workspace_controller.saving._workspace_layout_snapshot()

        manager._workspace_controller.loading._restore_workspace_layout(None)
        manager._workspace_controller.loading._restore_workspace_layout({})
        manager._workspace_controller.loading._restore_workspace_layout(
            {"manager_layout": "invalid"}
        )
        manager._workspace_controller.loading._restore_workspace_layout(
            {
                "manager_layout": {
                    "window_state": {"geometry": ""},
                    "main_splitter": "",
                    "right_splitter": "",
                }
            }
        )
        assert (
            manager._workspace_controller.saving._workspace_layout_snapshot() == layout
        )


def test_manager_workspace_load_selection_skips_unchecked_children(
    qtbot,
    monkeypatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    class _SelectedChooseDialog(_ChooseFromDataTreeDialog):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            root_item = self._tree_widget.topLevelItem(0)
            assert root_item is not None
            unchecked_child = root_item.child(1)
            assert unchecked_child is not None
            unchecked_child.setCheckState(0, QtCore.Qt.CheckState.Unchecked)

        def exec(self) -> QtWidgets.QDialog.DialogCode:
            return QtWidgets.QDialog.DialogCode.Accepted

    monkeypatch.setattr(
        workspace_loading,
        "_ChooseFromDataTreeDialog",
        _SelectedChooseDialog,
    )

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(np.arange(25).reshape((5, 5)), dims=["x", "y"])

        root_tool = itool(data, manager=False, execute=False)
        assert isinstance(root_tool, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root_tool, show=False)

        child_uids: list[str] = []
        for offset in (1.0, 2.0):
            child_tool = itool(data + offset, manager=False, execute=False)
            assert isinstance(child_tool, erlab.interactive.imagetool.ImageTool)
            child_uids.append(manager.add_imagetool_child(child_tool, 0, show=False))

        tree = manager._workspace_controller.saving._to_datatree()
        try:
            manager.remove_all_tools()
            qtbot.wait_until(lambda: manager.ntools == 0, timeout=5000)

            manager._workspace_controller.loading._from_datatree(tree)
        finally:
            tree.close()

        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)
        assert manager._tool_graph.root_wrappers[0]._childtool_indices == [
            child_uids[0]
        ]
        assert child_uids[1] not in manager._tool_graph.nodes


def test_manager_workspace_load_selection_skips_unchecked_figures(
    qtbot,
    monkeypatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    class _SelectedChooseDialog(_ChooseFromDataTreeDialog):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            root = self._tree_widget.invisibleRootItem()
            assert root is not None
            for index in range(root.childCount()):
                item = root.child(index)
                if (
                    item is not None
                    and item.data(0, QtCore.Qt.ItemDataRole.UserRole) == figure_path
                ):
                    item.setCheckState(0, QtCore.Qt.CheckState.Unchecked)
                    break
            else:
                pytest.fail("figure entry was not shown in the workspace load dialog")

        def exec(self) -> QtWidgets.QDialog.DialogCode:
            return QtWidgets.QDialog.DialogCode.Accepted

    monkeypatch.setattr(
        workspace_loading,
        "_ChooseFromDataTreeDialog",
        _SelectedChooseDialog,
    )

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(np.arange(25).reshape((5, 5)), dims=["x", "y"])

        root_tool = itool(data, manager=False, execute=False)
        assert isinstance(root_tool, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root_tool, show=False)
        figure_uid = manager.add_figuretool(
            _WorkspaceSweepFigureTool(data + 1), show=False
        )
        figure_path = f"figures/{figure_uid}"

        tree = manager._workspace_controller.saving._to_datatree()
        try:
            manager.remove_all_tools()
            qtbot.wait_until(lambda: manager.ntools == 0, timeout=5000)

            manager._workspace_controller.loading._from_datatree(tree)
        finally:
            tree.close()

        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)
        assert figure_uid not in manager._tool_graph.nodes


@pytest.mark.parametrize("transformed", [False, True])
def test_workspace_migrates_legacy_file_and_slice(
    tmp_path, manager_context, transformed
):
    path = tmp_path / "scan.h5"
    scan = xr.DataArray(
        np.arange(24, dtype=np.float32).reshape(2, 3, 4),
        dims=("z", "x", "y"),
        coords={"z": [10.0, 11.0], "x": np.arange(3.0), "y": np.arange(4.0)},
        name="scan",
        attrs={"units": "counts"},
    )
    scan.to_netcdf(path, engine="h5netcdf")
    older = tmp_path / "older.itws"
    saved = tmp_path / "migrated.itws"
    steps = (
        (TransposeOperation(dims=("z", "y", "x")), RenameOperation(name="view"))
        if transformed
        else ()
    )
    selection = IselOperation(kwargs={"z": 1})

    def view(data):
        return data.transpose("z", "y", "x").rename("view") if transformed else data

    with manager_context() as manager:
        controller = manager._workspace_controller
        origin = _workspace_test_file_spec(path)
        spec = origin.append_operations(*steps) if transformed else origin
        manager.add_imagetool(
            itool(view(scan), manager=False, execute=False),
            show=False,
            provenance_spec=spec,
        )
        source = manager._node_for_target(0)
        if transformed:
            # Store the old file input and the result in its saved axis order.
            store = manager._provenance_revisions
            raw = store.add(scan, origin, source_owner_uid=source.uid)
            source.current_revision_id = store.add(
                view(scan), spec, primary_revision_id=raw, source_owner_uid=source.uid
            )
        xr.testing.assert_identical(source.current_source_data(), view(scan))
        child_uid = manager.add_imagetool_child(
            itool(view(scan).isel(z=1), manager=False, execute=False),
            0,
            show=False,
            source_spec=public_data(selection),
            provenance_spec=compose_display_provenance(
                spec, public_data(selection), parent_data=view(scan)
            ),
            source_auto_update=False,
        )
        source.hide()
        manager._child_node(child_uid).hide()
        # The released child repeated the generated load as Python. After
        # migration only the structured file call is needed.
        assert current_workspace_code_trust_manifest(manager).entries
        manifest = _save_legacy_generation(manager, older)
        if transformed:
            assert any(
                record["primary_revision_id"]
                for record in manifest["provenance_revisions"]
            )

        # The file has already changed by the time the workspace opens.
        changed = scan.copy(data=scan.values + 42)
        changed.to_netcdf(path, engine="h5netcdf")
        for workspace in (older, saved):
            assert controller.loading._load_workspace_file(
                workspace, replace=True, associate=True, mark_dirty=False, select=False
            )
            source = manager._node_for_target(0)
            child = manager._child_node(child_uid)
            assert child.imagetool is None
            assert not current_workspace_code_trust_manifest(manager).entries
            graph = manager._operations.graph
            assert graph.has_recipe(source.uid)
            assert graph.followed_entries(child_uid) == {source.uid}
            assert not child.has_source_binding
            assert not graph.entry(child_uid).auto
            lineage = graph.recorded_lineage(graph.current_revision(child_uid))
            assert isinstance(lineage[0].producer, FileLoad)
            assert lineage[0].producer.call.selection.kind == "dataarray"
            assert lineage[0].backing is None
            assert [record.producer.operation for record in lineage[1:]] == [
                *steps,
                selection,
            ]
            xr.testing.assert_identical(graph.data(lineage[0].revision_id), scan)
            xr.testing.assert_identical(
                graph.data(lineage[-1].revision_id), view(scan).isel(z=1)
            )
            if workspace == older:
                controller.saving._save_workspace_document(saved)
                migrated = _current_workspace_manifest(saved)
                assert "operation_graph" in migrated
                # Only the graph names the operands, including the original
                # file before Transpose and Rename.
                for record in migrated["provenance_revisions"]:
                    assert "primary_revision_id" not in record
                    assert "provenance_spec" not in record

        # The old file must also import alongside its migrated copy.
        assert controller.loading._load_workspace_file(
            older, replace=False, associate=False, mark_dirty=True, select=False
        )
        copy = manager._node_for_target(1)
        assert graph.has_recipe(copy.uid)
        assert graph.followed_entries(copy._childtool_indices[0]) == {copy.uid}
        graph.refresh(child_uid)
        xr.testing.assert_identical(child.current_source_data(), view(scan).isel(z=1))
        graph.reload(child_uid)
        xr.testing.assert_identical(source.current_source_data(), view(changed))
        xr.testing.assert_identical(
            child.current_source_data(), view(changed).isel(z=1)
        )
        xr.testing.assert_identical(copy.current_source_data(), view(scan))


@pytest.mark.parametrize("named", [False, True])
def test_workspace_migrates_only_named_legacy_dataset_variable(
    tmp_path, manager_context, named
):
    path = tmp_path / "multi.h5"
    selected = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"), name="scan")
    # The saved position is ambiguous because the Dataset order can change.
    changed = (selected + 2).rename("scan")
    xr.Dataset({"other": selected + 100, "scan": changed}).to_netcdf(
        path, engine="h5netcdf"
    )
    selection = (
        FileDataSelection(kind="dataset_variable", value="scan")
        if named
        else FileDataSelection(kind="parsed_index", value=0)
    )
    spec = file_load(
        start_label="Load source",
        # The old code text alone cannot establish a structured selection.
        seed_code=f"derived = xr.load_dataset({str(path)!r})['scan']",
        file_load_source=FileLoadSource(
            path=str(path),
            loader_label="xarray.load_dataset",
            loader_text="xarray.load_dataset",
            kwargs_text="",
            replay_call=FileReplayCall(
                kind="callable",
                target="xarray.load_dataset",
                selection=selection,
            ),
        ),
    )
    with manager_context() as manager:
        manager.add_imagetool(
            itool(selected, manager=False, execute=False),
            show=False,
            provenance_spec=spec,
        )
        controller = manager._workspace_controller
        older = tmp_path / "older.itws"
        _save_legacy_generation(manager, older)
        assert controller.loading._load_workspace_file(
            older, replace=True, associate=True, mark_dirty=False, select=False
        )
        source = manager._node_for_target(0)
        graph = manager._operations.graph
        assert graph.has_recipe(source.uid) == named
        xr.testing.assert_identical(
            manager.get_imagetool(0).slicer_area.displayed_data, selected
        )
        if named:
            graph.reload(source.uid)
            xr.testing.assert_identical(source.current_source_data(), changed)
        else:
            assert source.provenance_spec == spec


def test_workspace_legacy_transform_without_input_keeps_saved_data(
    tmp_path, manager_context
):
    path = tmp_path / "scan.h5"
    scan = xr.DataArray(
        np.arange(24.0).reshape(2, 3, 4), dims=("z", "x", "y"), name="scan"
    )
    # The raw scan was never checkpointed. The current file cannot prove its values.
    (scan + 10).to_netcdf(path, engine="h5netcdf")
    spec = _workspace_test_file_spec(path).append_operations(
        IselOperation(kwargs={"z": 1})
    )
    selected = scan.isel(z=1)
    with manager_context() as manager:
        manager.add_imagetool(
            itool(selected, manager=False, execute=False),
            show=False,
            provenance_spec=spec,
        )
        controller = manager._workspace_controller
        older = tmp_path / "older.itws"
        manifest = _save_legacy_generation(manager, older)
        assert not manifest["provenance_revisions"]
        assert controller.loading._load_workspace_file(
            older, replace=True, associate=True, mark_dirty=False, select=False
        )
        source = manager._node_for_target(0)
        assert not manager._operations.graph.has_recipe(source.uid)
        assert source.provenance_spec == spec
        xr.testing.assert_identical(source.current_source_data(), selected)


def test_workspace_migrates_only_fresh_explicit_parent_links(tmp_path, manager_context):
    path = tmp_path / "scan.h5"
    scan = xr.DataArray(
        np.arange(24.0).reshape(2, 3, 4), dims=("z", "x", "y"), name="scan"
    )
    scan.to_netcdf(path, engine="h5netcdf")
    origin = _workspace_test_file_spec(path)
    selection = public_data(IselOperation(kwargs={"z": 1}))
    selected = scan.isel(z=1)
    previous = selected.copy(data=selected.values + 100)
    older = tmp_path / "older.itws"
    saved = tmp_path / "migrated.itws"
    with manager_context() as manager:
        manager.add_imagetool(
            itool(scan, manager=False, execute=False),
            show=False,
            provenance_spec=origin,
        )

        def add_child(data, **kwargs):
            return manager.add_imagetool_child(
                itool(data, manager=False, execute=False), 0, show=False, **kwargs
            )

        # This child shares the file and tree location only.
        placed = add_child(scan, provenance_spec=origin)
        # A released child carried its own copy of the load and selection.
        fresh = add_child(
            selected,
            source_spec=selection,
            provenance_spec=compose_display_provenance(
                origin, selection, parent_data=scan
            ),
        )
        stale = add_child(previous, source_spec=selection, source_state="stale")
        controller = manager._workspace_controller
        manifest = _save_legacy_generation(manager, older)
        assert not manifest["provenance_revisions"]
        # Released workspaces kept the request in the window attributes.
        with _edit_current_workspace_payload_attrs(
            older, f"0/childtools/{stale}"
        ) as attrs:
            attrs["manager_node_source_state"] = "stale"

        for workspace in (older, saved):
            assert controller.loading._load_workspace_file(
                workspace, replace=True, associate=True, mark_dirty=False, select=False
            )
            parent = manager._node_for_target(0)
            graph = manager._operations.graph
            assert manager._child_node(placed).parent_uid == parent.uid
            assert not graph.followed_entries(placed)
            assert graph.followed_entries(fresh) == {parent.uid}
            child = manager._child_node(stale)
            assert child.source_state == "stale"
            assert child.source_spec == selection
            assert not graph.has_recipe(stale)
            xr.testing.assert_identical(child.current_source_data(), previous)
            if workspace == older:
                controller.saving._save_workspace_document(saved)


@pytest.mark.parametrize("nested", [False, True])
def test_workspace_keeps_unknown_operation_as_descriptive_history(
    tmp_path, manager_context, nested
):
    data = xr.DataArray(np.arange(12.0).reshape(3, 4), dims=("x", "y"), name="scan")
    older = tmp_path / "unknown.itws"
    saved = tmp_path / "migrated.itws"
    with manager_context() as manager:
        manager.add_imagetool(itool(data, manager=False, execute=False), show=False)
        manager._node_for_target(0).hide()
        controller = manager._workspace_controller
        _save_legacy_generation(manager, older)
        payload = script(
            RenameOperation(name="scan"), start_label="Calibrated scan"
        ).model_dump(mode="json")
        payload["steps"][0]["operation"] = {"op": "retired_calibration"}
        if nested:
            history = payload
            payload = script(
                start_label="Saved selection",
                root_input=ScriptInput(name="scan", follow_source=False),
            ).model_dump(mode="json")
            payload["root_input"]["provenance_spec"] = history
        with _edit_current_workspace_payload_attrs(older) as attrs:
            attrs[_persistence_constants.MANAGER_PROVENANCE_SPEC_ATTR] = json.dumps(
                payload
            )
        for workspace in (older, saved):
            assert controller.loading._load_workspace_file(
                workspace, replace=True, associate=True, mark_dirty=False, select=False
            )
            node = manager._node_for_target(0)
            assert not manager._operations.graph.has_recipe(node.uid)
            spec = node.provenance_spec
            if nested:
                spec = spec.root_input.parsed_provenance_spec()
            assert "Calibrated scan" in spec.start_label
            assert "retired_calibration" in spec.start_label
            assert not spec.steps
            assert spec.display_code() is None
            xr.testing.assert_identical(node.current_source_data(), data)
            if workspace == older:
                controller.saving._save_workspace_document(saved)


def test_manager_workspace_load_migrates_legacy_manual_title_to_data_name(
    qtbot,
    tmp_path: pathlib.Path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(np.arange(25).reshape((5, 5)), dims=["x", "y"], name="scan")
    file_path = tmp_path / "scan.h5"
    data.to_netcdf(file_path, engine="h5netcdf")
    root = itool(
        data,
        manager=False,
        execute=False,
        file_path=file_path,
        load_func=(
            xr.load_dataarray,
            {"engine": "h5netcdf"},
            FileDataSelection(kind="dataarray"),
        ),
    )
    assert isinstance(root, erlab.interactive.imagetool.ImageTool)
    qtbot.addWidget(root)
    ds = root.to_dataset()
    root.close()
    ds.attrs["itool_title"] = "legacy manual name (scan)"
    ds.attrs["itool_name"] = "scan"
    ds.attrs["manager_node_provenance_spec"] = ds.attrs["itool_provenance_spec"]

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        manager._workspace_controller.loading._load_workspace_imagetool_dataset(
            ds,
            parent_target=None,
            node_path="0",
        )

        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)
        assert manager.name_of_imagetool(0) == "legacy manual name"
        assert manager.get_imagetool(0).slicer_area._data.name == "legacy manual name"


def test_manager_load_workspace_tool_dataset_rejects_root_tool(
    qtbot,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(np.arange(4.0), dims=("x",), name="data")
    tool = _AddedTimeChildTool(data)
    qtbot.addWidget(tool)
    ds = tool.to_dataset()

    with (
        manager_context() as manager,
        pytest.raises(ValueError, match="figure"),
    ):
        manager._workspace_controller.loading._load_workspace_tool_dataset(
            ds, parent_target=None
        )


def test_manager_load_workspace_tool_dataset_materializes_reference(
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(
        np.arange(16.0).reshape((4, 4)), dims=("x", "y"), name="parent"
    ).chunk({"x": 2, "y": 2})

    with manager_context() as manager:
        parent = itool(data, manager=False, execute=False, auto_compute=False)
        assert isinstance(parent, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(parent, show=False)

        child = _WorkspaceSweepChildTool(data.rename("child"))
        add_source_childtool(manager, child, 0, show=False)
        with child._save_tool_data_reference_context(manager._tool_graph.nodes):
            ds = child.to_dataset()

        target = manager._workspace_controller.loading._load_workspace_tool_dataset(
            ds, parent_target=0
        )
        loaded_child = manager.get_childtool(target)

        assert data.chunks is not None
        assert loaded_child.tool_data.chunks is None
        assert_numpy_backed(loaded_child.tool_data)
        xr.testing.assert_identical(
            loaded_child.tool_data, data.rename("child").compute()
        )


def test_manager_workspace_partially_loads_corrupted_child_with_warning(
    qtbot,
    monkeypatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    dialogs: list[typing.Any] = []

    class _RecordingMessageDialog(QtWidgets.QDialog):
        def __init__(self, parent=None, **kwargs) -> None:
            super().__init__(parent)
            self.parent = parent
            self.kwargs = kwargs
            dialogs.append(self)

        def exec(self):
            return QtWidgets.QDialog.DialogCode.Accepted

    monkeypatch.setattr(
        erlab.interactive.utils, "MessageDialog", _RecordingMessageDialog
    )

    data = xr.DataArray(
        np.arange(25.0).reshape(5, 5),
        dims=("y", "x"),
        name="source",
    )
    with manager_context() as manager:
        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)

        child = DerivativeTool(data)
        child_uid = add_source_childtool(manager, child, 0, show=False)

        tree = manager._workspace_controller.saving._to_datatree()
        try:
            root_ds = typing.cast("xr.DataTree", tree["0/imagetool"]).to_dataset(
                inherit=False
            )
            child_ds = typing.cast(
                "xr.DataTree", tree[f"0/childtools/{child_uid}/tool"]
            ).to_dataset(inherit=False)
            child_ds = child_ds.copy(deep=True)
            child_ds.attrs.pop(_persistence_constants.TOOL_DATA_REFERENCES_ATTR, None)
            saved_data_name = _persistence_constants.SAVED_TOOL_DATA_NAME
            child_ds[saved_data_name] = xr.DataArray(
                np.arange(50.0).reshape(2, 5, 5),
                dims=("z", "y", "x"),
                name=saved_data_name,
            )
            corrupted_tree = xr.DataTree.from_dict(
                {
                    "0/imagetool": root_ds,
                    f"0/childtools/{child_uid}/tool": child_ds,
                }
            )
            corrupted_tree.attrs.update(tree.attrs)
        finally:
            tree.close()

        assert manager._workspace_controller.loading._from_datatree(
            corrupted_tree,
            replace=True,
            mark_dirty=False,
            select=False,
        )
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)
        assert manager._tool_graph.root_wrappers[0]._childtool_indices == []

        assert manager._workspace_controller.loading._finish_workspace_file_load(True)

        partial_dialogs = [
            dialog
            for dialog in dialogs
            if dialog.kwargs.get("title") == "Workspace Partially Loaded"
        ]
        assert len(partial_dialogs) == 1
        dialog = partial_dialogs[0]
        assert dialog.parent is manager
        assert f"0/childtools/{child_uid}" in dialog.kwargs["informative_text"]
        assert "Input DataArray must be 2D" in dialog.kwargs["detailed_text"]


def test_manager_workspace_roundtrips_child_plot_appearance(
    qtbot,
    tmp_path: pathlib.Path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    data = xr.DataArray(
        np.arange(25.0).reshape(5, 5),
        dims=("y", "x"),
        name="source",
    )
    with manager_context() as manager:
        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        child = DerivativeTool(data)
        child_uid = add_source_childtool(manager, child, 0, show=False)
        manager._workspace_controller._mark_workspace_clean()

        histogram = child.hists[0]
        histogram.gradient.setColorMap(
            pg.colormap.get("plasma", source="matplotlib", skipCache=True)
        )
        histogram.gradient.sigGradientChangeFinished.emit(histogram.gradient)
        histogram.region.lines[0].sigDragged.emit(histogram.region.lines[0])
        histogram.setLevels(3.0, 18.0)
        histogram.sigLevelChangeFinished.emit(histogram)
        qtbot.wait_until(lambda: manager.is_workspace_modified)
        expected_positions, expected_colors = histogram.gradient.colorMap().getStops(
            pg.ColorMap.BYTE
        )

        fname = tmp_path / "child-plot-appearance.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        assert manager._workspace_controller.loading._load_workspace_file(
            fname,
            replace=True,
            associate=False,
            mark_dirty=False,
            select=False,
        )

        node = manager._child_node(child_uid)
        if node.pending_workspace_payload is not None:
            assert node.materialize_pending_workspace_payload()
        restored = node.tool_window
        assert isinstance(restored, DerivativeTool)
        assert restored.hists[0].getLevels() == pytest.approx((3.0, 18.0))
        actual_positions, actual_colors = (
            restored.hists[0].gradient.colorMap().getStops(pg.ColorMap.BYTE)
        )
        np.testing.assert_allclose(actual_positions, expected_positions)
        np.testing.assert_array_equal(actual_colors, expected_colors)
        assert not manager.is_workspace_modified


def test_manager_workspace_no_loaded_windows_error_without_skipped_nodes(
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        controller = manager._workspace_controller
        loader = controller.loading
        controller._skipped_workspace_nodes = []
        with pytest.raises(ValueError, match="No workspace windows") as exc_info:
            loader._raise_no_workspace_windows_loaded()
        assert exc_info.value.__cause__ is None


def test_manager_load_workspace_figures_counts_loaded_and_skipped(
    monkeypatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    tree = xr.DataTree.from_dict(
        {
            "figures/loaded": xr.Dataset(),
            "figures/skipped": xr.Dataset(),
        }
    )
    manifest = {
        "nodes": [
            {"path": "figures/missing"},
            {"path": "figures/loaded"},
            {"path": "figures/skipped"},
        ]
    }
    calls: list[str | None] = []

    def _fake_load_workspace_node_or_warn(*_args, **kwargs):
        calls.append(kwargs.get("node_path"))
        if kwargs.get("node_path") == "figures/skipped":
            return None
        return "figure-target"

    with manager_context() as manager:
        monkeypatch.setattr(
            manager._workspace_controller.loading,
            "_load_workspace_node_or_warn",
            _fake_load_workspace_node_or_warn,
        )
        assert (
            manager._workspace_controller.loading._load_workspace_figures(
                tree, manifest=manifest
            )
            == 1
        )

    assert calls == ["figures/loaded", "figures/skipped"]


def test_manager_from_h5py_workspace_manifest_validation(
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    fname = tmp_path / "missing.itws"

    with manager_context() as manager:
        with pytest.raises(TypeError, match="missing node ordering"):
            manager._workspace_controller.loading._from_h5py_workspace_file(
                fname, {}, mode="import", mark_dirty=False
            )
        with pytest.raises(ValueError, match="no loadable nodes"):
            manager._workspace_controller.loading._from_h5py_workspace_file(
                fname,
                {
                    "nodes": [
                        [],
                        {"path": 0, "kind": "imagetool"},
                        {"path": "0", "kind": "unknown"},
                    ],
                    "root_order": [],
                },
                mode="import",
                mark_dirty=False,
            )
        with pytest.raises(ValueError, match="duplicate node path '0'"):
            manager._workspace_controller.loading._from_h5py_workspace_file(
                fname,
                {
                    "root_order": ["0"],
                    "nodes": [
                        {"path": "0", "kind": "imagetool"},
                        {"path": "0", "kind": "tool"},
                    ],
                },
                mode="import",
                mark_dirty=False,
            )
        with pytest.raises(ValueError, match="no loadable root nodes"):
            manager._workspace_controller.loading._from_h5py_workspace_file(
                fname,
                {
                    "nodes": [{"path": "0/childtools/tool", "kind": "tool"}],
                    "root_order": [],
                },
                mode="import",
                mark_dirty=False,
            )


def test_manager_from_h5py_workspace_restores_empty_workspace(
    qtbot,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        manager.show()
        manager.resize(640, 520)
        expected_size = manager.size()
        fname = tmp_path / "empty.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        manifest = _current_workspace_manifest(fname)
        assert manifest["nodes"] == []

        root = itool(
            xr.DataArray(np.arange(9.0).reshape(3, 3), dims=("x", "y")),
            manager=False,
            execute=False,
        )
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        manager.resize(480, 500)

        assert manager._workspace_controller.loading._from_h5py_workspace_file(
            fname,
            manifest,
            mode="open",
            mark_dirty=False,
        )
        qtbot.wait_until(
            lambda: manager.ntools == 0 and manager.size() == expected_size,
            timeout=5000,
        )


def test_manager_from_h5py_workspace_falls_back_after_fast_read_error(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(np.arange(25.0).reshape(5, 5), dims=("x", "y"))
        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        fname = tmp_path / "fallback-load.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        manifest = _current_workspace_manifest(fname)

        manager.remove_all_tools()
        qtbot.wait_until(lambda: manager.ntools == 0, timeout=5000)

        def _raise_fast_read(*_args, **_kwargs):
            raise RuntimeError("fast path failed")

        monkeypatch.setattr(
            workspace_arrays,
            "_read_workspace_dataset_group_h5py",
            _raise_fast_read,
        )

        assert manager._workspace_controller.loading._from_h5py_workspace_file(
            fname, manifest, mode="open", mark_dirty=False
        )
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)


@pytest.mark.parametrize("associate", [True, False])
def test_unreadable_generation_does_not_open_a_legacy_tree(
    tmp_path, manager_context, monkeypatch, associate
):
    path = tmp_path / "missing-body.itws"
    with workspace_store.WorkspaceStore(path, create=True) as store:
        store.publish({"nodes": []})
    with h5py.File(path, "r+") as file:
        generations = file[_persistence_constants.WORKSPACE_GENERATIONS_GROUP]
        del next(iter(generations.values()))["body"]
    damaged = path.read_bytes()

    def unexpected(*args, **kwargs):
        pytest.fail("A damaged generation must not trigger a legacy tree scan")

    monkeypatch.setattr(workspace_arrays, "open_workspace_datatree", unexpected)
    with manager_context() as manager:
        with pytest.raises(ValueError, match="no valid committed generation"):
            manager._workspace_controller.loading._load_workspace_file(
                path,
                replace=associate,
                associate=associate,
                mark_dirty=not associate,
                select=False,
            )
        assert manager.workspace_path is None
    assert path.read_bytes() == damaged


def test_manager_load_workspace_file_reports_generation_loader_error(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(np.arange(25.0).reshape(5, 5), dims=("x", "y"))
        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        fname = tmp_path / "load-fallback.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        manager.remove_all_tools()
        qtbot.wait_until(lambda: manager.ntools == 0, timeout=5000)

        def _raise_fast_load(*_args, **_kwargs) -> bool:
            raise RuntimeError("fast load failed")

        monkeypatch.setattr(
            manager._workspace_controller.loading,
            "_from_h5py_workspace_file",
            _raise_fast_load,
        )

        with pytest.raises(RuntimeError, match="fast load failed"):
            manager._workspace_controller.loading._load_workspace_file(
                fname,
                replace=True,
                associate=True,
                mark_dirty=False,
                select=False,
            )
        assert manager.ntools == 0
        assert manager._workspace_state.path is None


def test_manager_from_h5py_workspace_logs_restore_failure(
    qtbot,
    caplog,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(np.arange(25.0).reshape(5, 5), dims=("x", "y"))
        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        fname = tmp_path / "restore-failure.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        manifest = _current_workspace_manifest(fname)

        def _raise_load(*_args, **_kwargs):
            raise RuntimeError("load failed")

        def _raise_restore(*_args, **_kwargs):
            raise RuntimeError("restore failed")

        loader = manager._workspace_controller.loading
        monkeypatch.setattr(loader, "_load_workspace_imagetool_dataset", _raise_load)
        monkeypatch.setattr(loader, "_restore_replaced_workspace", _raise_restore)

        with (
            caplog.at_level(logging.ERROR, logger=workspace_loading.logger.name),
            pytest.raises(ValueError, match="No workspace windows") as exc_info,
        ):
            manager._workspace_controller.loading._from_h5py_workspace_file(
                fname, manifest, mode="open", mark_dirty=False
            )
        assert isinstance(exc_info.value.__cause__, RuntimeError)
        assert str(exc_info.value.__cause__) == "load failed"
        assert "Failed to restore previous workspace" in caplog.text
        assert "restore failed" in caplog.text


def test_manager_workspace_rebind_skips_missing_snapshot_and_keeps_chunks(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(np.arange(16.0).reshape(4, 4), dims=("x", "y")).chunk(
            {"x": 2}
        )
        root = itool(data, manager=False, execute=False, auto_compute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        uid = manager._tool_graph.root_wrappers[0].uid
        calls: list[typing.Any] = []

        def _fake_rebind_data(_fname, _uid, *, chunks, payload_path=None):
            calls.append((chunks, payload_path))
            return data

        monkeypatch.setattr(
            manager._workspace_controller.loading,
            "_workspace_rebind_data_for_uid",
            _fake_rebind_data,
        )

        manager._workspace_controller.loading._rebind_workspace_backed_imagetools(
            tmp_path / "workspace.itws", backing_snapshot={}
        )
        assert calls == []

        manager._workspace_controller.loading._rebind_workspace_backed_imagetools(
            tmp_path / "workspace.itws"
        )

        assert uid in manager._tool_graph.nodes
        assert calls == [({}, "0/imagetool")]


def test_manager_workspace_rebind_reads_manifest_once(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(np.arange(16.0).reshape(4, 4), dims=("x", "y"))
        for _ in range(2):
            tool = itool(data, manager=False, execute=False)
            assert isinstance(tool, erlab.interactive.imagetool.ImageTool)
            manager.add_imagetool(tool, show=False)
        uids = [wrapper.uid for wrapper in manager._tool_graph.root_wrappers.values()]
        manifest_calls = 0
        payload_paths: list[str | None] = []

        def _manifest(_fname):
            nonlocal manifest_calls
            manifest_calls += 1
            return {
                "nodes": [
                    {
                        "uid": uid,
                        "kind": "imagetool",
                        "path": str(index),
                        "payload_path": f"/objects/{uid}",
                    }
                    for index, uid in enumerate(uids)
                ]
            }

        def _fake_rebind_data(
            _fname, _uid, *, chunks, payload_path=None
        ) -> xr.DataArray:
            payload_paths.append(payload_path)
            return data

        loading = manager._workspace_controller.loading
        monkeypatch.setattr(loading, "_workspace_manifest_for_path", _manifest)
        monkeypatch.setattr(
            loading, "_workspace_rebind_data_for_uid", _fake_rebind_data
        )

        loading._rebind_workspace_backed_imagetools(tmp_path / "workspace.itws")

        assert manifest_calls == 1
        assert payload_paths == [f"/objects/{uid}" for uid in uids]


def test_manager_loaded_workspace_association_updates_file_path(
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        workspace = tmp_path / "loaded.itws"
        with workspace_store.WorkspaceStore(workspace, create=True):
            pass
        file_path_calls: list[str] = []

        with monkeypatch.context() as patch:
            patch.setattr(
                ImageToolManager,
                "setWindowFilePath",
                lambda _manager, path: file_path_calls.append(path),
            )
            with manager._workspace_controller._workspace_document_access_context(
                workspace
            ) as access:
                manager._workspace_controller._associate_loaded_workspace_file(
                    access.path,
                    workspace_format._current_workspace_schema_version(),
                    workspace_access=access,
                    rebind_data=False,
                )
            assert file_path_calls == [str(workspace.resolve())]

        assert manager.workspace_path == str(workspace.resolve())
        assert workspace.name in manager.windowTitle()
        assert not manager.isWindowModified()


def test_manager_loaded_workspace_association_rebinds_data_after_path_update(
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        workspace = tmp_path / "loaded-rebind.itws"
        with workspace_store.WorkspaceStore(workspace, create=True):
            pass
        rebind_paths: list[pathlib.Path] = []

        monkeypatch.setattr(
            manager._workspace_controller.loading,
            "_rebind_workspace_backed_imagetools",
            lambda path: rebind_paths.append(pathlib.Path(path)),
        )
        with manager._workspace_controller._workspace_document_access_context(
            workspace
        ) as access:
            manager._workspace_controller._associate_loaded_workspace_file(
                access.path,
                workspace_format._current_workspace_schema_version(),
                workspace_access=access,
                rebind_data=True,
            )

        assert rebind_paths == [workspace.resolve()]


def test_manager_close_cancel_restores_workspace_document_closing_state(
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        workspace = tmp_path / "cancel-close.itws"
        manager._workspace_state.path = workspace
        manager._workspace_state.structure_modified = True
        manager._workspace_state.closing_document = False
        event = QtGui.QCloseEvent()
        file_path_calls: list[str] = []

        with monkeypatch.context() as patch:
            patch.setattr(
                ImageToolManager,
                "setWindowFilePath",
                lambda _manager, path: file_path_calls.append(path),
            )
            patch.setattr(
                manager._workspace_controller,
                "_dirty_workspace_save_choice",
                lambda _message: "cancel",
            )
            manager._workspace_controller._update_workspace_window_title()
            manager.closeEvent(event)

        assert file_path_calls == [str(workspace)]
        assert not event.isAccepted()
        assert not manager._workspace_state.closing_document


def test_manager_open_recent_workspace_reports_load_errors(
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    workspace = tmp_path / "broken.itws"
    workspace.touch()

    with manager_context() as manager:
        monkeypatch.setattr(
            manager._workspace_controller,
            "_dirty_workspace_save_choice",
            lambda _message: "clean",
        )
        monkeypatch.setattr(
            manager._workspace_controller.loading,
            "_load_workspace_file",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("boom")),
        )

        lock_errors: list[pathlib.Path] = []
        monkeypatch.setattr(
            workspace_storage,
            "_is_workspace_file_lock_error",
            lambda _exc: True,
        )
        monkeypatch.setattr(
            erlab.interactive.imagetool.manager._workspace._controller,
            "_show_workspace_file_lock_error",
            lambda _parent, path: lock_errors.append(pathlib.Path(path)),
        )
        assert not manager.open_recent_workspace(workspace)
        assert lock_errors == [workspace.resolve()]

        critical_messages: list[tuple[str, str]] = []
        monkeypatch.setattr(
            workspace_storage,
            "_is_workspace_file_lock_error",
            lambda _exc: False,
        )
        monkeypatch.setattr(
            erlab.interactive.utils.MessageDialog,
            "critical",
            lambda _parent, title, message: critical_messages.append((title, message)),
        )
        assert not manager.open_recent_workspace(workspace)
        assert critical_messages == [
            ("Error", "An error occurred while loading the workspace file.")
        ]


def test_manager_startup_pending_files_combines_file_open_events(tmp_path) -> None:
    event_file = tmp_path / "event.h5"
    argv_file = tmp_path / "argv.h5"

    assert manager_module._startup_pending_files([event_file], [argv_file]) == [
        event_file,
        argv_file,
    ]
    assert manager_module._startup_pending_files([event_file], [event_file]) == [
        event_file
    ]


def test_manager_startup_pending_files_keeps_unresolved_paths(
    monkeypatch, tmp_path
) -> None:
    event_file = tmp_path / "event.h5"
    argv_file = tmp_path / "argv.h5"

    def fail_resolve(self: pathlib.Path) -> pathlib.Path:
        raise OSError("unavailable")

    monkeypatch.setattr(pathlib.Path, "resolve", fail_resolve)

    assert manager_module._startup_pending_files([event_file], [argv_file]) == [
        event_file,
        argv_file,
    ]
    assert manager_module._startup_pending_files([event_file], [event_file]) == [
        event_file
    ]


def test_manager_startup_open_workspace_dialog_schedules_load(
    monkeypatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    calls: list[tuple[int, weakref.ReferenceType[object] | None, str]] = []

    def record_single_shot(interval: int, callback: Callable[[], None]) -> None:
        receiver = getattr(callback, "__self__", None)
        calls.append(
            (
                interval,
                weakref.ref(receiver) if receiver is not None else None,
                getattr(callback, "__name__", ""),
            )
        )

    monkeypatch.setattr(
        manager_module.sys,
        "argv",
        ["erlab-imagetool-manager", manager_desktop.OPEN_WORKSPACE_DIALOG_ARG],
    )
    monkeypatch.setattr(
        manager_module.QtCore.QTimer,
        "singleShot",
        record_single_shot,
    )

    with manager_context() as manager:
        assert any(
            interval == 0
            and receiver_ref is not None
            and receiver_ref() is manager
            and name == "load"
            for interval, receiver_ref, name in calls
        )


def test_manager_active_window_and_focus_restore_guards(
    qtbot,
    monkeypatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        active = QtWidgets.QWidget()
        origin = QtWidgets.QWidget()
        other = QtWidgets.QWidget()
        qtbot.addWidget(active)
        qtbot.addWidget(origin)
        qtbot.addWidget(other)
        origin.show()
        other.show()

        monkeypatch.setattr(
            QtWidgets.QApplication, "activeWindow", staticmethod(lambda: active)
        )
        monkeypatch.setattr(manager, "_node_uid_from_window", lambda _window: "uid")
        monkeypatch.setattr(
            erlab.interactive.utils, "qt_is_valid", lambda *_objs: False
        )
        assert manager._workspace_controller._active_managed_window() is None

        monkeypatch.setattr(
            QtWidgets.QApplication, "activeWindow", staticmethod(lambda: other)
        )
        monkeypatch.setattr(erlab.interactive.utils, "qt_is_valid", lambda *_objs: True)
        manager._workspace_controller._restore_focus_after_workspace_save(origin)


def test_open_multiple_files_loads_workspace_and_reads_metadata(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(np.arange(25.0).reshape(5, 5), dims=("x", "y"))
        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        fname = tmp_path / "open-multiple.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)

        manager.remove_all_tools()
        qtbot.wait_until(lambda: manager.ntools == 0, timeout=5000)
        monkeypatch.setattr(
            workspace_arrays,
            "open_workspace_datatree",
            lambda *args, **kwargs: pytest.fail(
                "Opening a dropped workspace must not scan every group"
            ),
        )
        manager._data_ingress.open_multiple_files([fname], try_workspace=True)

        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)
        assert manager.workspace_path == str(fname.resolve())


def test_manager_workspace_import_appends_without_reassociation(
    qtbot,
    monkeypatch,
    accept_dialog,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    choose_dialog_calls = {"count": 0}

    class _SelectSecondDialog(_ChooseFromWorkspaceManifestDialog):
        def __init__(self, *args, **kwargs) -> None:
            choose_dialog_calls["count"] += 1
            super().__init__(*args, **kwargs)
            first_item = self._tree_widget.topLevelItem(0)
            assert first_item.data(0, QtCore.Qt.ItemDataRole.UserRole) == "0"
            first_item.setCheckState(0, QtCore.Qt.CheckState.Unchecked)

        def exec(self) -> QtWidgets.QDialog.DialogCode:
            return QtWidgets.QDialog.DialogCode.Accepted

    monkeypatch.setattr(
        workspace_loading,
        "_ChooseFromWorkspaceManifestDialog",
        _SelectSecondDialog,
    )

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(np.arange(25).reshape((5, 5)), dims=["x", "y"])

        base_tool = itool(data, manager=False, execute=False)
        assert isinstance(base_tool, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(base_tool, show=False)

        current_fname = tmp_path / "current.itws"
        manager._workspace_controller.saving._save_workspace_document(current_fname)
        adopt_workspace_path(manager, current_fname)
        manager._workspace_controller._mark_workspace_clean()

        import_tool = itool(data + 1, manager=False, execute=False)
        assert isinstance(import_tool, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(import_tool, show=False)
        import_fname = tmp_path / "import.itws"
        manager._workspace_controller.saving._save_workspace_document(import_fname)

        manager.remove_imagetool(1)
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)
        manager._workspace_controller._mark_workspace_clean()

        def _go_to_file(dialog: QtWidgets.QFileDialog):
            dialog.setDirectory(str(tmp_path))
            dialog.selectFile(str(import_fname))
            focused = dialog.focusWidget()
            if isinstance(focused, QtWidgets.QLineEdit):
                focused.setText(import_fname.name)

        accept_dialog(
            lambda: manager.import_workspace(native=False),
            pre_call=_go_to_file,
        )

        qtbot.wait_until(lambda: manager.ntools == 2, timeout=5000)
        assert choose_dialog_calls["count"] == 1
        assert manager.workspace_path == str(current_fname.resolve())
        assert manager.is_workspace_modified


def test_manager_workspace_selected_import_uses_manifest_fast_path(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(np.arange(25).reshape((5, 5)), dims=["x", "y"])

        root_a = itool(data, manager=False, execute=False)
        assert isinstance(root_a, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root_a, show=False)
        child_uid = add_source_childtool(
            manager, _WorkspaceSweepChildTool(data + 10), 0, show=False
        )
        root_b = itool(data + 1, manager=False, execute=False)
        assert isinstance(root_b, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root_b, show=False)
        figure_uid = manager.add_figuretool(
            _WorkspaceSweepFigureTool(data + 20), show=False
        )

        fname = tmp_path / "manifest-selected-import.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        manifest = _current_workspace_manifest(fname)
        nodes = manifest["nodes"]
        paths = {
            str(entry["path"])
            for entry in nodes
            if isinstance(entry, dict) and isinstance(entry.get("path"), str)
        }
        root_paths = sorted(path for path in paths if "/" not in path)
        child_paths = sorted(path for path in paths if "/childtools/" in path)
        figure_paths = sorted(
            path
            for path in paths
            if path.startswith("figures/") and path.count("/") == 1
        )
        assert root_paths == ["0", "1"]
        assert child_paths == ["0/childtools/" + child_uid]
        assert figure_paths == ["figures/" + figure_uid]

        manager.remove_all_tools()
        qtbot.wait_until(lambda: manager.ntools == 0, timeout=5000)

        class _SelectRootOnlyDialog(_ChooseFromWorkspaceManifestDialog):
            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)
                self._uncheck_children()
                for index in range(self._tree_widget.topLevelItemCount()):
                    item = self._tree_widget.topLevelItem(index)
                    if item.data(0, QtCore.Qt.ItemDataRole.UserRole) != root_paths[0]:
                        item.setCheckState(0, QtCore.Qt.CheckState.Unchecked)

            def exec(self) -> QtWidgets.QDialog.DialogCode:
                return QtWidgets.QDialog.DialogCode.Accepted

        monkeypatch.setattr(
            workspace_loading,
            "_ChooseFromWorkspaceManifestDialog",
            _SelectRootOnlyDialog,
        )
        monkeypatch.setattr(
            workspace_arrays,
            "open_workspace_datatree",
            lambda *args, **kwargs: pytest.fail(
                "selected current-schema loads should use manifest h5py path"
            ),
        )

        assert manager._workspace_controller.loading._load_workspace_file(
            fname,
            replace=False,
            associate=False,
            mark_dirty=True,
            select=True,
        )
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)
        assert manager._tool_graph.root_wrappers[0]._childtool_indices == []
        assert figure_uid not in manager._tool_graph.nodes


def test_manager_workspace_load_context_batches_secondary_ui_refreshes(
    monkeypatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        calls: list[tuple[str, object]] = []

        monkeypatch.setattr(manager, "_figure_uids", list)
        monkeypatch.setattr(
            manager._figure_collection,
            "_set_available",
            lambda available: calls.append(("figures", available)),
        )
        monkeypatch.setattr(
            manager._details_panel,
            "_update_info",
            lambda *, uid=None: calls.append(("info", uid)),
        )
        monkeypatch.setattr(
            manager._details_panel,
            "_update_actions",
            lambda: calls.append(("actions", None)),
        )
        monkeypatch.setattr(
            manager._lineage_controller,
            "_refresh_dependency_dependents",
            lambda uid: calls.append(("dependency", uid)),
        )
        update_figure_gallery_icon = manager._figure_collection.update_gallery_icon

        def _update_figure_gallery_icon(uid: str) -> None:
            if manager._workspace_ui_refresh_defer_depth > 0:
                update_figure_gallery_icon(uid)
                return
            calls.append(("gallery", uid))

        monkeypatch.setattr(
            manager._figure_collection,
            "update_gallery_icon",
            _update_figure_gallery_icon,
        )
        refresh_figure_source_controls = (
            manager._figure_workflows._refresh_figure_source_controls
        )

        def _refresh_figure_source_controls() -> None:
            if manager._workspace_ui_refresh_defer_depth > 0:
                refresh_figure_source_controls()
                return
            calls.append(("source_controls", None))

        monkeypatch.setattr(
            manager._figure_workflows,
            "_refresh_figure_source_controls",
            _refresh_figure_source_controls,
        )

        with manager._workspace_controller._workspace_load_context():
            manager._figure_collection.sync(select_uid="figure")
            manager._update_info(uid="figure")
            manager._update_info(uid="figure")
            manager._update_actions()
            manager._update_actions()
            manager._refresh_dependency_dependents("source")
            manager._refresh_dependency_dependents("source")
            manager._figure_collection.update_gallery_icon("figure")
            manager._figure_collection.update_gallery_icon("figure")
            manager._figure_collection.update_gallery_icon("figure")
            manager._figure_workflows._refresh_figure_source_controls()
            manager._figure_workflows._refresh_figure_source_controls()
            assert calls == []

        assert calls == [
            ("figures", False),
            ("dependency", "source"),
            ("source_controls", None),
            ("gallery", "figure"),
            ("actions", None),
            ("info", "figure"),
        ]


def test_manager_workspace_restore_event_drain_avoids_event_loop(
    qtbot,
    monkeypatch,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    class _Emitter(QtCore.QObject):
        sigRecord = QtCore.Signal()

    class _Receiver(QtCore.QObject):
        @QtCore.Slot()
        def record(self) -> None:
            calls.append("record")

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        calls: list[str] = []
        emitter = _Emitter(manager)
        receiver = _Receiver(manager)
        deferred_widget = QtWidgets.QWidget(manager)
        emitter.sigRecord.connect(
            receiver.record,
            QtCore.Qt.ConnectionType.QueuedConnection,
        )
        emitter.sigRecord.emit()
        deferred_widget.deleteLater()

        with monkeypatch.context() as restore_drain_patch:
            restore_drain_patch.setattr(
                QtWidgets.QApplication,
                "processEvents",
                lambda *_args, **_kwargs: pytest.fail(
                    "workspace restore draining must not spin the event loop"
                ),
            )
            manager._workspace_controller._drain_workspace_restore_events()

    assert calls == ["record"]
    assert not erlab.interactive.utils.qt_is_valid(deferred_widget)


def test_manager_workspace_load_uses_h5py_fast_path(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(
            np.arange(25, dtype=np.float64).reshape((5, 5)),
            dims=["x", "y"],
            coords={"x": np.arange(5), "y": np.arange(5)},
        )

        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)

        fname = tmp_path / "h5py-fast-load.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        manager.remove_all_tools()
        qtbot.wait_until(lambda: manager.ntools == 0, timeout=5000)

        monkeypatch.setattr(
            workspace_arrays,
            "open_workspace_datatree",
            lambda *args, **kwargs: pytest.fail(
                "simple v4 load should not open the workspace DataTree"
            ),
        )

        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )
        node = manager._node_for_target(0)
        if node.pending_workspace_memory_payload is not None:
            loader = manager._workspace_controller.loading
            assert loader.pending._materialize_pending_workspace_payload(node)
        loaded = manager.get_imagetool(0).slicer_area
        assert_numpy_backed(loaded._data)
        assert not loaded.data_chunked
        assert not loaded.data_file_backed
        np.testing.assert_array_equal(loaded._data.values, data.values)

        controller = manager._workspace_controller
        store = controller._workspace_store
        assert store is not None
        saved = store.current_generation().manifest
        assert manager._workspace_state.saved_manifest == saved
        assert manager._workspace_state.saved_extension_object_ids == frozenset()

        def _unexpected_metadata_read(*args, **kwargs):
            pytest.fail("save preparation must use the loaded metadata cache")

        monkeypatch.setattr(store, "current_generation", _unexpected_metadata_read)
        monkeypatch.setattr(
            workspace_arrays,
            "_read_workspace_header",
            _unexpected_metadata_read,
        )
        monkeypatch.setattr(
            workspace_storage,
            "_existing_workspace_object_ids",
            _unexpected_metadata_read,
        )
        snapshot = controller.saving._workspace_save_snapshot(fname)
        try:
            object_id = saved["nodes"][0]["payload_object_id"]
            assert (
                snapshot.generation_plan.manifest["nodes"][0]["payload_object_id"]
                == object_id
            )
            reused = next(
                item
                for item in snapshot.generation_plan.objects
                if item.object_id == object_id
            )
            assert reused.dataset is None
        finally:
            snapshot.close()


@pytest.mark.parametrize(
    "attrs_mode", ["missing", "empty", "invalid", "hidden", "visible"]
)
def test_manager_h5py_workspace_load_decodes_manifest_attrs_once(
    qtbot, monkeypatch, tmp_path, manager_context, attrs_mode
) -> None:
    data = xr.DataArray(
        np.arange(25.0).reshape(5, 5),
        dims=("x", "y"),
        coords={"x": np.arange(5), "y": np.arange(5)},
        name="source",
    )
    with manager_context() as manager:
        for _ in range(2):
            manager.add_imagetool(
                erlab.interactive.imagetool.ImageTool(data, _in_manager=True),
                show=False,
            )
        fname = tmp_path / "manifest-attrs.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        manifest = _current_workspace_manifest(fname)
        entry = manifest["nodes"][1]
        expected_attrs = _current_workspace_payload_attrs(fname, "1")
        if attrs_mode == "missing":
            del entry["payload_attrs"]
            # The immutable data object has no copy of the display table.
            expected_attrs.pop("itool_window_state")
        elif attrs_mode == "empty":
            entry["payload_attrs"] = []
            expected_attrs = {}
        elif attrs_mode == "invalid":
            entry["payload_attrs"] = {"invalid": True}
        else:
            expected_attrs.pop("itool_window_state")
            expected_attrs["itool_visible"] = attrs_mode == "visible"
            expected_attrs["manager_node_note"] = "Updated manifest note"
            expected_attrs["calibration"] = np.arange(3, dtype=np.int16)
            expected_attrs["metadata"] = (1, {"gain": 2})
            entry["payload_attrs"] = workspace_format._workspace_manifest_attrs(
                expected_attrs
            )

        loader = manager._workspace_controller.loading
        original_decode = workspace_format._restore_workspace_manifest_attrs
        original_load = loader._load_workspace_imagetool_dataset
        decoded_payloads = []
        loaded_datasets = {}

        def _record_decode(payload):
            decoded_payloads.append(payload)
            return original_decode(payload)

        def _record_load(ds, **kwargs):
            loaded_datasets[kwargs["node_path"]] = ds.copy(deep=False)
            return original_load(ds, **kwargs)

        monkeypatch.setattr(
            workspace_format, "_restore_workspace_manifest_attrs", _record_decode
        )
        monkeypatch.setattr(loader, "_load_workspace_imagetool_dataset", _record_load)

        assert loader._from_h5py_workspace_file(
            fname, manifest, mode="open", mark_dirty=False
        )
        assert len(decoded_payloads) == (1 if attrs_mode == "missing" else 2)
        if attrs_mode != "invalid":
            xr.testing.assert_identical(
                xr.Dataset(attrs=loaded_datasets["1"].attrs),
                xr.Dataset(attrs=expected_attrs),
            )
        if attrs_mode in {"empty", "invalid"}:
            assert manager.ntools == 1
            assert len(loader._skipped_workspace_nodes) == 1
            error = loader._skipped_workspace_nodes[0][3]
            assert isinstance(error, KeyError if attrs_mode == "empty" else TypeError)
        else:
            assert manager.ntools == 2
            assert loader._skipped_workspace_nodes == []
            node = manager._node_for_target(1)
            if node.pending_workspace_memory_payload is not None:
                assert loader.pending._materialize_pending_workspace_payload(node)
            xr.testing.assert_identical(
                manager.get_imagetool(1).slicer_area._data, data
            )


def test_manager_h5py_workspace_load_defers_hidden_imagetool_refresh_and_profiles(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(
            np.arange(25, dtype=np.float64).reshape((5, 5)),
            dims=["x", "y"],
            coords={"x": np.arange(5), "y": np.arange(5)},
        )

        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)

        fname = tmp_path / "profiled-h5py-load.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        manifest = _current_workspace_manifest(fname)

        manager.remove_all_tools()
        qtbot.wait_until(lambda: manager.ntools == 0, timeout=5000)

        original_restore_state = imagetool_viewer.ImageSlicerArea._restore_state
        original_refresh_all = imagetool_viewer.ImageSlicerArea.refresh_all
        restoring_state: list[imagetool_viewer.ImageSlicerArea] = []
        refresh_during_restore: list[imagetool_viewer.ImageSlicerArea] = []

        def _record_restore_state(self, *args, **kwargs):
            restoring_state.append(self)
            try:
                return original_restore_state(self, *args, **kwargs)
            finally:
                restoring_state.pop()

        def _record_refresh_all(self):
            if restoring_state and restoring_state[-1] is self:
                refresh_during_restore.append(self)
            return original_refresh_all(self)

        monkeypatch.setattr(
            imagetool_viewer.ImageSlicerArea,
            "_restore_state",
            _record_restore_state,
        )
        monkeypatch.setattr(
            imagetool_viewer.ImageSlicerArea,
            "refresh_all",
            _record_refresh_all,
        )

        profiler = workspace_loading._WorkspaceLoadProfiler(fname)
        assert manager._workspace_controller.loading._from_h5py_workspace_file(
            fname,
            manifest,
            mode="open",
            mark_dirty=False,
            profiler=profiler,
        )
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)

        loaded = manager.get_imagetool(0).slicer_area
        assert loaded not in refresh_during_restore

        assert profiler._durations["imagetool widget restore"] > 0.0
        assert profiler._durations["imagetool manager registration"] > 0.0
        assert "imagetool state restore: layout" in profiler._durations
        assert "imagetool state refresh" not in profiler._durations


@pytest.mark.parametrize("use_dask", [False, True])
@pytest.mark.parametrize("current_cursor", [0, 1])
@pytest.mark.parametrize(
    ("ndim", "transpose"), [(1, False), (1, True), (2, False), (3, False)]
)
def test_manager_workspace_load_restores_active_cursor_preview_once(
    qtbot,
    tmp_path,
    use_dask: bool,
    current_cursor: int,
    ndim: int,
    transpose: bool,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    from dask.callbacks import Callback

    from erlab.interactive.imagetool.manager._wrapper import (
        _preview_curve_from_imagetool,
    )

    shape = (4, 5, 6)[-ndim:]
    data = xr.DataArray(
        np.arange(np.prod(shape), dtype=np.float32).reshape(shape),
        dims=("x", "y", "z")[-ndim:],
        coords={"z": np.linspace(-1, 1, 6)},
    )
    if use_dask:
        data = data.chunk(dict.fromkeys(data.dims, 2))
    with manager_context() as manager:
        root = erlab.interactive.imagetool.ImageTool(data, auto_compute=False)
        manager.add_imagetool(root, show=True)
        qtbot.waitUntil(lambda: root.isVisible())
        root.slicer_area.add_cursor()
        root.slicer_area.set_current_cursor(current_cursor)
        if ndim == 3:
            root.slicer_area.set_index(2, 3)
            root.slicer_area.array_slicer.set_bins(current_cursor, [1, 1, 3])
        if transpose:
            root.slicer_area.transpose_main_image()
        expected_image = root.slicer_area.main_image.slicer_data_items[
            current_cursor
        ].image.copy()
        expected_slice = root.slicer_area.array_slicer.state
        expected_curve = _preview_curve_from_imagetool(root)
        fname = tmp_path / "active-cursor.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        manager.remove_all_tools()
        QtWidgets.QApplication.processEvents()

        computations: list[None] = []
        with Callback(start=lambda _graph: computations.append(None)):
            assert manager._workspace_controller.loading._load_workspace_file(
                fname, replace=True, associate=True, mark_dirty=False, select=False
            )
            loaded = manager.get_imagetool(0).slicer_area
            qtbot.waitUntil(lambda: not loaded._update_delayed)
            node = manager._node_for_target(0)
            # Details requests a curve before the image. Neither preview should
            # compute the inactive cursor or repeat the initial display load.
            curve = _preview_curve_from_imagetool(node.imagetool)
            ratio, pixmap = node._preview_image

        assert computations == ([None] if use_dask else [])
        assert (loaded.data.chunks is not None) is use_dask
        assert loaded.current_cursor == current_cursor
        assert loaded.array_slicer.state == expected_slice
        image_item = loaded.main_image.slicer_data_items[current_cursor]
        np.testing.assert_array_equal(image_item.image, expected_image)
        assert np.isfinite(ratio)
        assert not pixmap.isNull()
        expected_pixmap = image_item.getPixmap().transformed(
            QtGui.QTransform().scale(1.0, -1.0)
        )
        assert pixmap.toImage() == expected_pixmap.toImage()
        if expected_curve is None:
            assert curve is None
        else:
            assert curve is not None
            np.testing.assert_array_equal(curve[0], expected_curve[0])
            np.testing.assert_array_equal(curve[1], expected_curve[1])


def test_manager_h5py_workspace_load_defers_hidden_secondary_plot_widgets(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        for index in range(4):
            manager.add_imagetool(
                erlab.interactive.imagetool.ImageTool(
                    _workspace_sweep_data(f"window_{index}"),
                    _in_manager=True,
                ),
                show=False,
            )

        fname = tmp_path / "lazy-secondary-plots.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        manager.remove_all_tools()
        qtbot.wait_until(lambda: manager.ntools == 0, timeout=5000)

        constructed_display_axes: list[tuple[int, ...] | tuple[int, int]] = []
        original_init = imagetool_plot_items.ItoolGraphicsLayoutWidget.__init__

        def _record_graphics_layout_init(self, *args, **kwargs) -> None:
            constructed_display_axes.append(tuple(kwargs["display_axis"]))
            original_init(self, *args, **kwargs)

        monkeypatch.setattr(
            imagetool_plot_items.ItoolGraphicsLayoutWidget,
            "__init__",
            _record_graphics_layout_init,
        )

        assert manager._workspace_controller.loading._load_workspace_file(
            fname,
            replace=True,
            associate=False,
            mark_dirty=False,
            select=False,
        )
        qtbot.wait_until(lambda: manager.ntools == 4, timeout=5000)

        loaded_areas = []
        for index in range(manager.ntools):
            wrapper = manager._tool_graph.root_wrappers[index]
            assert wrapper.pending_workspace_memory_payload is not None
            assert wrapper.imagetool is None
        assert loaded_areas == []
        assert constructed_display_axes == []

        manager.show_imagetool(0)
        first_tool = manager.get_imagetool(0)
        qtbot.wait_until(
            lambda: first_tool.slicer_area._secondary_plots_materialized,
            timeout=5000,
        )
        first_area = first_tool.slicer_area
        assert first_area._plot_widgets_constructed == 8
        assert first_area._secondary_plot_materialization_duration > 0.0
        assert len(first_area.axes) == 8
        assert constructed_display_axes == [
            (0, 1),
            (0,),
            (0, 2),
            (3,),
            (2,),
            (3, 2),
            (2, 1),
            (1,),
        ]


def test_manager_workspace_load_preserves_transposed_inverted_axis_limits(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(
            np.arange(125, dtype=np.float64).reshape((5, 5, 5)),
            dims=["x", "y", "z"],
            coords={"x": np.arange(5.0), "y": np.arange(5.0), "z": np.arange(5.0)},
        )
        expected_limits = {"x": [1.0, 3.0], "y": [0.0, 2.0], "z": [2.0, 4.0]}

        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        root.slicer_area.set_manual_limits(expected_limits)
        root.slicer_area.set_axis_inverted("x", True)
        root.slicer_area.transpose_main_image()
        manager.add_imagetool(root, show=False)

        fname = tmp_path / "transposed-inverted-limits.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        manager.remove_all_tools()
        qtbot.wait_until(lambda: manager.ntools == 0, timeout=5000)

        monkeypatch.setattr(
            workspace_arrays,
            "open_workspace_datatree",
            lambda *args, **kwargs: pytest.fail(
                "simple v4 load should not open the workspace DataTree"
            ),
        )

        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )
        node = manager._node_for_target(0)
        if node.pending_workspace_memory_payload is not None:
            loader = manager._workspace_controller.loading
            assert loader.pending._materialize_pending_workspace_payload(node)
        loaded = manager.get_imagetool(0).slicer_area
        assert loaded.data.dims == ("y", "x", "z")
        assert loaded.manual_limits == expected_limits
        _assert_manual_limits_view_ranges(loaded, expected_limits)
        assert loaded.axis_inversions == {"x": True}
        assert_numpy_backed(loaded._data)
        np.testing.assert_array_equal(
            loaded._data.transpose(*data.dims).values, data.values
        )


def test_manager_workspace_load_h5py_fast_path_falls_back_per_payload(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(
            np.arange(25, dtype=np.float64).reshape((5, 5)),
            dims=["x", "y"],
            coords={"x": np.arange(5), "y": np.arange(5), "label": "sample"},
        )

        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)

        fname = tmp_path / "h5py-group-fallback.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        manager.remove_all_tools()
        qtbot.wait_until(lambda: manager.ntools == 0, timeout=5000)

        monkeypatch.setattr(
            workspace_arrays,
            "open_workspace_datatree",
            lambda *args, **kwargs: pytest.fail(
                "unsupported payload should fall back by group, not by whole tree"
            ),
        )

        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )
        loaded = manager.get_imagetool(0).slicer_area
        assert_numpy_backed(loaded._data)
        assert not loaded.data_chunked
        assert not loaded.data_file_backed
        assert loaded._data.coords["label"].item() == "sample"


def test_manager_workspace_load_dialog_skips_stale_internal_groups(
    qtbot,
    accept_dialog,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(np.arange(25).reshape((5, 5)), dims=["x", "y"])

        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)

        fname = tmp_path / "stale-dialog.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        with h5py.File(fname, "a") as h5_file:
            h5_file.create_group("__itws_pending_stale")
            h5_file.create_group("__itws_backup_stale")

        manager.remove_all_tools()
        qtbot.wait_until(lambda: manager.ntools == 0, timeout=5000)

        accept_dialog(
            lambda: manager._workspace_controller.loading._load_workspace_file(
                fname,
                replace=True,
                mark_dirty=False,
                select=True,
                associate=False,
            )
        )

        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)


@pytest.mark.parametrize("copied", [False, True])
def test_workspace_replacement_rehomes_matching_revision_checkpoints(
    qtbot, monkeypatch, tmp_path, manager_context, copied
) -> None:
    expected = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "y"))
    original = tmp_path / "original.itws"
    destination = tmp_path / "saved.itws"
    with manager_context() as manager:
        target = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(expected, _in_manager=True),
            show=False,
        )
        node = manager._node_for_target(target)
        historical_id = node.revision_id_for_role("source")
        node.slicer_area.replace_source_data(expected + 10)
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(original)
        current_id = node.current_revision_id
        assert controller.loading._load_workspace_file(
            original, replace=True, associate=True, mark_dirty=False, select=False
        )
        incoming = tmp_path / "copy.itws" if copied else original
        if copied:
            shutil.copy2(original, incoming)
        assert controller.loading._load_workspace_file(
            incoming, replace=True, associate=True, mark_dirty=False, select=False
        )
        assert manager._node_for_target(0).current_revision_id == current_id
        for record in manager._provenance_revisions.reachable([current_id]):
            assert record.checkpoint.source.file_path == str(incoming)
            assert record.revision_id not in manager._provenance_revisions._data
        if copied:
            lock = workspace_storage._acquire_workspace_document_lock(original)
            lock.unlock()
            original.unlink()
        monkeypatch.setattr(
            controller, "_workspace_save_dialog", lambda **_kwargs: destination
        )
        assert _request_workspace_save_as_and_wait(qtbot, manager, native=False)
        for record in manager._provenance_revisions.reachable([current_id]):
            assert record.checkpoint.source.file_path == str(destination)
        incoming.unlink()
        xr.testing.assert_identical(
            manager._provenance_revisions.resolve_data(historical_id).compute(),
            expected,
        )
        xr.testing.assert_identical(
            manager._provenance_revisions.resolve_data(current_id).compute(),
            expected + 10,
        )


def test_workspace_import_deduplicates_owned_revision_sources(
    qtbot, monkeypatch, tmp_path, manager_context
) -> None:
    expected = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "y"))
    original = tmp_path / "original.itws"
    incoming = tmp_path / "import.itws"
    destination = tmp_path / "saved.itws"
    with manager_context() as manager:
        target = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(expected, _in_manager=True),
            show=False,
        )
        revision_id = manager._node_for_target(target).revision_id_for_role("source")
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(original)
        assert controller.loading._load_workspace_file(
            original, replace=True, associate=True, mark_dirty=False, select=False
        )
        shutil.copy2(original, incoming)
        registry = manager._provenance_revisions
        source = manager._provenance_revisions.get(revision_id).checkpoint.source
        assert controller.loading._load_workspace_file(
            incoming, replace=False, associate=False, mark_dirty=True, select=False
        )
        assert manager.ntools == 2
        assert manager._provenance_revisions is registry
        assert (
            manager._provenance_revisions.get(revision_id).checkpoint.source is source
        )
        for node in manager._tool_graph.root_wrappers.values():
            if node.pending_workspace_payload is not None:
                assert (
                    controller.loading.pending._materialize_pending_workspace_payload(
                        node
                    )
                )
        assert incoming.resolve() not in controller._workspace_sources
        with pytest.raises(BlockingIOError):
            workspace_storage._acquire_workspace_document_lock(original)
        lock = workspace_storage._acquire_workspace_document_lock(incoming)
        lock.unlock()
        incoming.unlink()
        monkeypatch.setattr(
            controller, "_workspace_save_dialog", lambda **_kwargs: destination
        )
        assert _request_workspace_save_as_and_wait(qtbot, manager, native=False)
        original.unlink()
        xr.testing.assert_identical(
            manager._provenance_revisions.resolve_data(revision_id).compute(), expected
        )


def test_import_cannot_borrow_a_missing_checkpoint(manager_context, tmp_path):
    scan = xr.DataArray(np.arange(24.0).reshape(6, 4), dims=("x", "y"))
    path = tmp_path / "original.itws"
    incoming = tmp_path / "copy.itws"
    with manager_context() as manager:
        index = manager.add_imagetool(
            itool(scan, manager=False, execute=False), show=False
        )
        node = manager._node_for_target(index)
        operations = manager._operations
        operations.submit(
            ThinOperation(mode="per_dim", factors={"x": 2}),
            {"data": Follow(node.uid)},
            placement="replace",
            destination=node.uid,
            output_name="thinned",
        )
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(path)
        shutil.copy2(path, incoming)
        current = operations.graph.current_revision(node.uid)
        original, _ = operations.graph.recorded_lineage(current)
        manifest = _current_workspace_manifest(incoming)
        row = next(
            item
            for item in manifest["provenance_revisions"]
            if item["revision_id"] == original.revision_id
        )
        assert row.pop("checkpoint_object_id")
        with pytest.raises(ValueError, match="missing graph checkpoints"):
            controller.loading._from_h5py_workspace_file(
                incoming, manifest, mode="import", mark_dirty=True
            )
        assert manager.ntools == 1
        assert operations.graph.current_revision(node.uid) == current
        xr.testing.assert_identical(operations.graph.data(original.revision_id), scan)


def test_imported_replacement_history_follows_the_imported_scan(
    manager_context, tmp_path
) -> None:
    scan = xr.DataArray(
        np.arange(60.0).reshape(3, 4, 5),
        coords={"x": np.arange(3), "y": np.arange(4), "z": np.arange(5)},
        name="scan",
    )
    path = tmp_path / "history.itws"

    def window(data):
        return itool(data, manager=False, execute=False)

    with manager_context() as sender:
        index = sender.add_imagetool(window(scan), show=False)
        source = sender._node_for_target(index).uid
        result = sender._operations.submit(
            ThinOperation(mode="per_dim", factors={"z": 2}),
            {"data": Follow(source)},
            placement="detach",
            output_name="thinned",
        )
        sender._operations.submit(
            QSelAggregationOperation(dims=("x",), func="mean"),
            {"data": Follow(result)},
            placement="replace",
            destination=result,
            output_name="aggregated",
        )
        sender.get_imagetool(result).hide()
        sender._workspace_controller.saving._save_workspace_document(path)

    with manager_context() as manager:
        manifest = _current_workspace_manifest(path)
        for node in manifest["nodes"]:
            manager.add_imagetool(window(scan + 100), uid=node["uid"], show=False)
            assert "current_revision_id" not in node
        assert manager._workspace_controller.loading._from_h5py_workspace_file(
            path, manifest, mode="import", mark_dirty=True
        )
        imported = manager._node_for_target(2)
        aggregate = manager._node_for_target(3)
        assert aggregate.imagetool is None
        history = aggregate.provenance_spec
        manager.get_imagetool(3)
        assert aggregate.displayed_provenance_spec == history
        graph = manager._operations.graph
        applied = graph.revision(graph.current_revision(aggregate.uid)).producer
        ((_, thin_id),) = applied.operands
        thin = graph.revision(thin_id).producer
        assert thin.origin("data").entry_id == imported.uid

        manager.get_imagetool(2).slicer_area.replace_source_data(scan + 10)
        manager._operations.graph.refresh(aggregate.uid)
        xr.testing.assert_identical(
            aggregate.current_source_data(), (scan + 10).thin(z=2).qsel.mean("x")
        )


@pytest.fixture
def exported_scan(qtbot, manager_context, tmp_path):

    scan = xr.DataArray(
        np.arange(24.0).reshape(4, 6),
        coords={"x": np.arange(4.0), "y": np.arange(6.0)},
        name="scan",
    )
    path = tmp_path / "scan.h5"
    scan.to_netcdf(path, engine="h5netcdf")
    workspace = tmp_path / "hidden.itws"
    exported = tmp_path / "thinned.h5"
    with manager_context() as sender:
        open_netcdf_scans(qtbot, sender, [path])
        source = sender._node_for_target(0).uid
        result = sender._operations.submit(
            ThinOperation(mode="per_dim", factors={"x": 2}),
            {"data": Follow(source, "source")},
            placement="detach",
            output_name="thinned",
        )
        sender.get_imagetool(result).hide()
        sender.remove_imagetool(0)
        sender._workspace_controller.saving._save_workspace_document(workspace)

    with manager_context() as receiver:
        assert receiver._workspace_controller.loading._load_workspace_file(
            workspace, replace=True, associate=True, mark_dirty=False, select=False
        )
        assert receiver._node_for_target(result).imagetool is None
        receiver.get_imagetool(result).to_file(exported)

    workspace.unlink()
    tool = erlab.interactive.imagetool.ImageTool.from_file(exported)
    qtbot.addWidget(tool)
    return tool, path, scan


def test_standalone_history_loads_scan_after_source_window_closes(
    exported_scan, qtbot, monkeypatch
) -> None:
    from erlab._provenance._execution import replay_script_provenance

    tool, path, scan = exported_scan
    expected = scan.isel(x=slice(None, None, 2))
    xr.testing.assert_identical(tool.slicer_area.displayed_data, expected)
    code = tool.provenance_spec.display_code()
    assert code is not None
    namespace = {}
    exec(code, namespace)  # noqa: S102
    xr.testing.assert_identical(namespace["thinned"], expected)
    (scan + 10).to_netcdf(path, engine="h5netcdf")
    assert tool.provenance_spec.display_code() is None
    with pytest.raises(OSError, match="has changed"):
        replay_script_provenance(tool.provenance_spec, {})

    # Explicit Reload accepts the replacement. Old code and old exports
    # still refer to the identified file version.
    area = tool.slicer_area
    assert area.reloadable
    monkeypatch.setattr(
        erlab.interactive.utils.MessageDialog,
        "critical",
        lambda *_args, **_kwargs: pytest.fail("Cannot reload the new scan"),
    )
    assert area._reload()
    xr.testing.assert_identical(area.displayed_data, expected + 10)
    restored = erlab.interactive.imagetool.ImageTool.from_dataset(tool.to_dataset())
    qtbot.addWidget(restored)
    namespace = {}
    exec(restored.provenance_spec.display_code(), namespace)  # noqa: S102
    xr.testing.assert_identical(namespace["thinned"], expected + 10)
    with pytest.raises(OSError, match="has changed"):
        exec(code, {})  # noqa: S102


def test_attaching_a_script_keeps_the_recorded_input_and_code_approval(exported_scan):
    from erlab._provenance._execution import (
        can_reload_with_trusted_code,
        can_reload_without_trust,
    )

    tool, path, scan = exported_scan
    spec = tool.provenance_spec.append_operations(
        ScriptCodeOperation(label="Offset", code="thinned = thinned + 1")
    )
    assert not can_reload_without_trust(spec)
    assert can_reload_with_trusted_code(spec)
    namespace = {}
    exec(spec.display_code(), namespace)  # noqa: S102
    xr.testing.assert_identical(
        namespace["thinned"], scan.isel(x=slice(None, None, 2)) + 1
    )
    (scan + 5).to_netcdf(path, engine="h5netcdf")
    assert spec.display_code() is None


def test_manager_continues_a_standalone_scan_after_reopen(
    exported_scan, manager_context, qtbot, tmp_path
):
    tool, path, scan = exported_scan
    workspace = tmp_path / "continued.itws"
    with manager_context() as manager:
        source = manager.add_imagetool(tool, show=False)
        target = manager._operations.submit(
            TransposeOperation(dims=("y", "x")),
            {"data": Follow(manager._node_for_target(source).uid, "source")},
            placement="detach",
            output_name="transposed",
        )
        manager.remove_imagetool(source)
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(workspace)
        assert controller.loading._load_workspace_file(
            workspace, replace=True, associate=True, mark_dirty=False, select=False
        )
        exported = manager.get_imagetool(target).to_dataset()

    restored = erlab.interactive.imagetool.ImageTool.from_dataset(exported)
    qtbot.addWidget(restored)
    history = restored.provenance_spec
    namespace = {}
    exec(history.display_code(), namespace)  # noqa: S102
    xr.testing.assert_identical(namespace["transposed"], scan[::2].T)
    (scan + 1).to_netcdf(path, engine="h5netcdf")
    assert history.display_code() is None


def test_imported_scan_reads_only_the_identified_file_until_reload(
    exported_scan, manager_context, monkeypatch
):
    tool, path, scan = exported_scan
    with manager_context() as manager:
        graph = manager._operations.graph
        read = graph._read_file
        opened = []

        def observe(source, call):
            opened.append(source.path)
            return read(source, call)

        monkeypatch.setattr(graph, "_read_file", observe)
        source = manager.add_imagetool(tool, show=False)
        uid = manager._node_for_target(source).uid
        raw, result = graph.recorded_lineage(graph.current_revision(uid))
        assert not opened
        assert graph.checkpoint_ids == {result.revision_id}
        xr.testing.assert_identical(graph.data(raw.revision_id), scan)
        (scan + 1).to_netcdf(path, engine="h5netcdf")
        with pytest.raises(OSError, match="has changed"):
            graph.data(raw.revision_id)
        assert len(opened) == 1
        xr.testing.assert_identical(tool.slicer_area.displayed_data, scan[::2])
        assert manager._operations.update(uid, reload=True)
        assert len(opened) == 2
        xr.testing.assert_identical(tool.slicer_area.displayed_data, (scan + 1)[::2])


def test_rejected_reload_keeps_the_exported_scan_and_history(
    exported_scan, monkeypatch
) -> None:
    tool, path, scan = exported_scan
    area = tool.slicer_area
    previous = tool.provenance_spec
    expected = scan.isel(x=slice(None, None, 2))
    (scan + 10).to_netcdf(path, engine="h5netcdf")
    attempted = []

    def reject(data, kwargs):
        attempted.append(data)
        raise ValueError("Cannot install the new scan")

    monkeypatch.setattr(area, "_replace_reload_data", reject)
    monkeypatch.setattr(
        erlab.interactive.utils.MessageDialog, "critical", lambda *_: None
    )
    assert not area._reload()
    (loaded,) = attempted
    xr.testing.assert_identical(loaded, expected + 10)
    xr.testing.assert_identical(area.displayed_data, expected)
    assert tool.provenance_spec is previous


def test_hidden_result_exports_source_history_after_inputs_close(
    qtbot, manager_context, tmp_path
) -> None:
    scan = xr.DataArray(
        np.arange(24.0).reshape(4, 6),
        coords={"x": np.arange(4.0), "y": np.arange(6.0)},
        name="scan",
    )
    sort = SortByOperation(variables=("x",), ascending=False)
    coarsen = CoarsenOperation(
        dim={"y": 2}, boundary="exact", side="left", coord_func="mean", reducer="mean"
    )
    smoothing = GaussianFilterOperation(sigma={"x": 0.8})
    path = tmp_path / "hidden.itws"
    exported = tmp_path / "exported.h5"

    def window(data):
        return itool(data, manager=False, execute=False)

    with manager_context() as manager:
        index = manager.add_imagetool(window(scan), show=False)
        source = manager._node_for_target(index).uid
        for operation, name in ((sort, "sorted_data"), (coarsen, "coarse_scan")):
            source = manager._operations.submit(
                operation,
                {"data": Follow(source, "source")},
                placement="detach",
                output_name=name,
            )
        result = manager.get_imagetool(source)
        result.slicer_area.apply_filter_operation(smoothing)
        result.hide()
        manager.remove_imagetool(0)
        manager.remove_imagetool(1)
        original = result.to_dataset()
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(path)

        (entry,) = _current_workspace_manifest(path)["nodes"]
        key = _persistence_constants.ITOOL_PROVENANCE_SPEC_ATTR
        assert key not in _current_workspace_payload_attrs(path, entry["path"])
        with h5py.File(path, "r") as saved:
            assert key not in saved[entry["payload_path"]].attrs

        assert controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        hidden = manager._node_for_target(source)
        assert hidden.provenance_spec.operations == (coarsen,)
        assert hidden.imagetool is None
        restored = manager.get_imagetool(source)
        restored.to_file(exported)
        duplicate = restored.duplicate(_in_manager=False)
        qtbot.addWidget(duplicate)

    # Neither the Manager nor the two input windows can supply history here.
    before = erlab.interactive.imagetool.ImageTool.from_dataset(original)
    qtbot.addWidget(before)
    after = erlab.interactive.imagetool.ImageTool.from_file(exported)
    qtbot.addWidget(after)
    expected = smoothing.apply(scan.sortby("x", ascending=False).coarsen(y=2).mean())
    for tool in (before, after, duplicate):
        spec = tool.provenance_spec
        assert spec.operations == (coarsen,)
        (item,) = spec.replay_inputs
        assert item.provenance_spec is None
        assert item.revision_id is not None
        assert spec._recording.revision(item.revision_id).producer.operation == sort
        displayed = tool.slicer_area.displayed_provenance_spec()
        assert displayed.steps[-1].operation == DisplayFilter(
            operation=smoothing, input_dims=scan.dims
        )
        namespace = {"data": scan}
        exec(displayed.display_code(), namespace)  # noqa: S102
        xr.testing.assert_identical(namespace[displayed.active_name], expected)
        xr.testing.assert_identical(tool.slicer_area.displayed_data, expected)


@pytest.mark.parametrize("transfer", ["duplicate", "import"])
@pytest.mark.parametrize("role", ["source", "displayed"])
@pytest.mark.parametrize("grouped", [False, True])
def test_transferred_transform_history_keeps_the_recorded_input(
    manager_context, tmp_path, transfer, role, grouped
) -> None:
    scan = xr.DataArray(
        np.arange(24.0).reshape(4, 6),
        coords={"x": np.arange(4.0), "y": np.arange(6.0)},
        name="scan",
    )
    path = tmp_path / "transforms.itws"
    smoothing = GaussianFilterOperation(sigma={"x": 0.8})
    sort = SortByOperation(variables=("x",), ascending=False)
    coarsen = CoarsenOperation(
        dim={"y": 2}, boundary="exact", side="left", coord_func="mean", reducer="mean"
    )
    if grouped:
        sort, coarsen = stamp_operation_group((sort, coarsen), kind="sorted_coarsen")

    def expected(data):
        if role == "displayed":
            data = smoothing.apply(data)
        return data.sortby("x", ascending=False).coarsen(y=2).mean()

    with manager_context() as manager:
        manager.add_imagetool(itool(scan, manager=False, execute=False), show=False)
        source = manager._node_for_target(0)
        source.slicer_area.apply_filter_operation(smoothing)
        label = source.display_text
        snapshot = source.snapshot_token_for_role(role)
        result = manager._operations.submit(
            sort,
            {"data": Follow(source.uid, role)},
            then=(coarsen,),
            placement="nest",
            destination=source.uid,
            output_name="coarse_scan",
        )
        manager.get_imagetool(result).hide()
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(path)
        assert controller.loading._load_workspace_file(
            path, replace=True, associate=True, mark_dirty=False, select=False
        )
        if transfer == "duplicate":
            manager.duplicate_imagetool(0)
        else:
            assert controller.loading._load_workspace_file(
                path, replace=False, associate=False, mark_dirty=True, select=False
            )

        graph = manager._operations.graph
        copied = manager._node_for_target(1)
        (child_id,) = copied._childtool_indices
        child = manager._child_node(child_id)
        assert graph.followed_entries(child_id) == {copied.uid}
        assert graph.source_revision(copied.uid) != graph.current_revision(copied.uid)
        rows = [row for row in child.derivation_display_rows if row.application_id]
        assert len(rows) == 2
        editor = manager._provenance_edit_controller
        first, last = [editor._display_spec_for_row(child, row) for row in rows]
        if grouped:
            assert first == last
            assert first.operations == (sort, coarsen)
        else:
            assert first.operations == (sort,)
            assert first.active_name == "sorted_data"
            assert last.operations == (coarsen,)
            assert last.replay_inputs[0].revision_id == rows[0].application_id
        assert last.active_name == "coarse_scan"
        operand = first.replay_inputs[0]
        assert operand.revision_id == (
            graph.source_revision(copied.uid)
            if role == "source"
            else graph.current_revision(copied.uid)
        )
        assert operand.data_role == role
        assert operand.node_uid == copied.uid
        # The copied window has a new ID. The label and snapshot belong
        # to the calculation before the copy.
        assert operand.label == label
        assert operand.node_snapshot_token == snapshot
        assert snapshot == copied.snapshot_token_for_role(role)

        original = graph.source_revision(result)
        updated = scan + 100
        area = manager.get_imagetool(1).slicer_area
        area.replace_source_data(updated)
        area.apply_filter_operation(smoothing)
        graph.refresh(child_id)
        assert manager._operations.output_name(child_id) == "coarse_scan"
        xr.testing.assert_identical(child.current_source_data(), expected(updated))
        assert graph.source_revision(result) == original
        xr.testing.assert_identical(
            manager._child_node(result).current_source_data(), expected(scan)
        )


@pytest.mark.parametrize("multiple", [False, True])
@pytest.mark.parametrize("legacy", [False, True])
def test_workspace_imported_history_keeps_each_source_binding(
    qtbot, monkeypatch, tmp_path, manager_context, multiple, legacy
) -> None:
    from tests.interactive.imagetool.manager.helpers import select_tools

    data = xr.DataArray(
        np.arange(6.0).reshape(2, 3),
        dims=("x", "y"),
        coords={"x": [0, 1], "y": [0, 1, 2]},
    )
    incoming = tmp_path / "incoming.itws"
    saved = tmp_path / "saved.itws"
    with manager_context() as manager:

        def add(value, spec=None):
            return manager.add_imagetool(
                erlab.interactive.imagetool.ImageTool(value, _in_manager=True),
                provenance_spec=spec,
                show=False,
            )

        def plus_one(node):
            binding = (
                ScriptInput(
                    name="data",
                    node_uid=node.uid,
                    node_snapshot_token=node.snapshot_token,
                )
                if legacy and node.provenance_spec is None
                else manager._lineage_controller._script_input_for_node(
                    node, name="data"
                )
            )
            return script(
                ScriptCodeOperation(label="Add one", code="derived = data + 1"),
                start_label="Calculation",
                primary_input="data",
                active_name="derived",
                script_inputs=(binding,),
            )

        original = manager._node_for_target(add(data))
        derived = manager._node_for_target(add(data + 1, plus_one(original)))
        final_spec = plus_one(derived)
        historical_id = final_spec.script_inputs[0].revision_id
        final = manager._node_for_target(add(data + 2, final_spec))
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(incoming)
        canonical = manager._provenance_revisions.get(historical_id)
        for _ in range(2):
            assert controller.loading._load_workspace_file(
                incoming,
                replace=False,
                associate=False,
                mark_dirty=True,
                select=False,
            )
        original.slicer_area.replace_source_data(data + 100)
        targets = []
        for source_index, final_index, offset in ((3, 5, 10), (6, 8, 20)):
            source = manager._node_for_target(source_index)
            derived_copy = manager._node_for_target(source_index + 1)
            binding = manager._lineage_controller._script_input_for_node(
                derived_copy,
                name="captured",
                data_role="source",
            )
            assert (
                binding.parsed_provenance_spec().script_inputs[0].node_uid == source.uid
            )
            manager.get_imagetool(source_index).slicer_area.replace_source_data(
                data + offset
            )
            target = manager._node_for_target(final_index)
            # Import gives this copy of the calculation its own binding.
            assert (
                target.provenance_spec.script_inputs[0].revision_id
                == binding.revision_id
            )
            row = next(
                row
                for row in target.derivation_display_rows
                if row.on_primary_chain and row.revision_id == binding.revision_id
            )
            targets.append((target, row, source, offset))
        editor = manager._provenance_edit_controller
        monkeypatch.setattr(editor, "_confirm_revert", lambda: True)
        monkeypatch.setattr(
            editor, "_show_failed", lambda title, exc: pytest.fail(f"{title}: {exc}")
        )
        monkeypatch.setattr(editor, "_show_unavailable", pytest.fail)
        if multiple:
            select_tools(manager, [node.index for node, _, _, _ in targets])
            manager._update_info()
            editor.revert_rows(tuple((node.uid, row) for node, row, _, _ in targets))
            manager.tree_view.clearSelection()
        else:
            for node, row, _, _ in targets:
                select_tools(manager, [node.index])
                manager._update_info()
                assert editor.can_revert_row(row)[0]
                editor.revert_row(row)
                manager.tree_view.clearSelection()
        for node, _, source, offset in targets:
            xr.testing.assert_identical(node.current_source_data(), data + 1)
            assert node.provenance_spec.script_inputs[0].node_uid == source.uid
            stored = manager._provenance_revisions.get(node.current_revision_id)
            assert stored.provenance_spec.script_inputs[0].node_uid == source.uid
            select_tools(manager, [node.index])
            manager._update_info()
            assert not manager.reload_action.isVisible()
            manager.metadata_provenance_page.update_button.click()
            xr.testing.assert_identical(node.current_source_data(), data + offset + 1)
            manager.tree_view.clearSelection()
        assert manager._provenance_revisions.get(historical_id) == canonical
        xr.testing.assert_identical(final.current_source_data(), data + 2)
        controller.saving._save_workspace_document(saved)
        assert controller.loading._load_workspace_file(
            saved, replace=True, associate=True, mark_dirty=False, select=False
        )
        for source_index, final_index, offset in ((3, 5, 10), (6, 8, 20)):
            target = manager._node_for_target(final_index)
            assert (
                target.provenance_spec.script_inputs[0].node_uid
                == manager._node_for_target(source_index).uid
            )
            xr.testing.assert_identical(target.current_source_data(), data + offset + 1)


@pytest.mark.parametrize("close_source", [False, True])
def test_workspace_open_captured_input_keeps_imported_recipe(
    qtbot, monkeypatch, tmp_path, manager_context, close_source
) -> None:
    from tests.interactive.imagetool.manager.helpers import select_tools

    data = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "y"))
    with manager_context() as manager:

        def add(value, spec=None):
            return manager.add_imagetool(
                erlab.interactive.imagetool.ImageTool(value, _in_manager=True),
                provenance_spec=spec,
                show=False,
            )

        def plus_one(binding, primary=None):
            return script(
                ScriptCodeOperation(label="Add one", code="derived = data + 1"),
                start_label="Calculation",
                active_name="derived",
                primary_input=primary,
                script_inputs=(binding,),
            )

        original = manager._node_for_target(add(data))
        derived = manager._node_for_target(
            add(
                data + 1,
                plus_one(
                    manager._lineage_controller._script_input_for_node(
                        original, name="data"
                    ),
                    primary="data",
                ),
            )
        )
        binding = manager._lineage_controller._script_input_for_node(
            derived, name="data"
        )
        add(data + 2, plus_one(binding))
        path = tmp_path / "captured.itws"
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(path)
        assert controller.loading._load_workspace_file(
            path, replace=False, associate=False, mark_dirty=True, select=False
        )
        imported_source = manager._node_for_target(3)
        source_uid = imported_source.uid
        original.slicer_area.replace_source_data(data + 100)
        if close_source:
            manager.remove_imagetool(3)
        select_tools(manager, [5])
        manager._update_info()
        target = manager._node_for_target(5)
        row = next(
            row
            for row in target.derivation_display_rows
            if row.replay_ref is not None and row.replay_ref.kind == "script_input"
        )
        editor = manager._provenance_edit_controller
        monkeypatch.setattr(editor, "_show_unavailable", pytest.fail)
        assert editor.can_open_input_row(row)[0]
        editor.open_input_row(row)
        opened = manager._node_for_target(max(manager._tool_graph.root_wrappers))
        xr.testing.assert_identical(opened.current_source_data(), data + 1)
        assert opened.provenance_spec.script_inputs[0].node_uid == source_uid


@pytest.mark.parametrize("remove_before_node", [1, 2])
def test_workspace_load_retains_unregistered_incoming_revisions(
    qtbot, monkeypatch, tmp_path, manager_context, remove_before_node
) -> None:
    data = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "y"))
    incoming = tmp_path / "incoming.itws"
    expected_revisions = {}
    with manager_context() as manager:
        for offset in (0, 10):
            target = manager.add_imagetool(
                erlab.interactive.imagetool.ImageTool(data + offset, _in_manager=True),
                show=False,
            )
            manager._node_for_target(target).revision_id_for_role("source")
        manager._workspace_controller.saving._save_workspace_document(incoming)
        for revision_id in manager._provenance_revisions.revision_ids:
            expected_revisions[revision_id] = (
                manager._provenance_revisions.resolve_data(revision_id).compute()
            )
    with manager_context() as manager:
        for offset in (100, 200):
            manager.add_imagetool(
                erlab.interactive.imagetool.ImageTool(data + offset, _in_manager=True),
                show=False,
            )
        previous_uids = frozenset(manager._tool_graph.nodes)
        loader = manager._workspace_controller.loading
        load_dataset = loader._load_workspace_imagetool_dataset
        calls = 0

        def _remove_unrelated_before_registration(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == remove_before_node:
                manager.remove_imagetool(1)
                assert (
                    set(expected_revisions)
                    <= manager._provenance_revisions.revision_ids
                )
            return load_dataset(*args, **kwargs)

        monkeypatch.setattr(
            loader,
            "_load_workspace_imagetool_dataset",
            _remove_unrelated_before_registration,
        )
        assert loader._load_workspace_file(
            incoming, replace=False, associate=False, mark_dirty=True, select=False
        )
        assert calls == 2
        assert manager.ntools == 3
        assert len(frozenset(manager._tool_graph.nodes) - previous_uids) == 2
        for revision_id, expected in expected_revisions.items():
            xr.testing.assert_identical(
                manager._provenance_revisions.resolve_data(revision_id).compute(),
                expected,
            )


@pytest.mark.parametrize(
    ("replace", "memory_backup", "associated"),
    [
        (False, False, True),
        (True, False, True),
        (True, True, True),
        (True, True, False),
    ],
)
def test_workspace_failed_load_restores_revision_ownership(
    qtbot, monkeypatch, tmp_path, manager_context, replace, memory_backup, associated
) -> None:
    expected = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "y"))
    original = tmp_path / "original.itws"
    incoming = tmp_path / "incoming.itws"
    with manager_context() as manager:
        target = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(expected, _in_manager=True),
            show=False,
        )
        node = manager._node_for_target(target)
        historical_id = node.revision_id_for_role("source")
        node.slicer_area.replace_source_data(expected + 10)
        controller = manager._workspace_controller
        controller.saving._save_workspace_document(original)
        current_id = node.current_revision_id
        assert controller.loading._load_workspace_file(
            original, replace=True, associate=associated, mark_dirty=False, select=False
        )
        if memory_backup:
            controller._mark_node_state_dirty(manager._node_for_target(0).uid)
        shutil.copy2(original, incoming)
        restore_links = controller.loading._restore_workspace_link_groups
        failed = False

        def _fail_after_nodes_load(*args, **kwargs):
            nonlocal failed
            if not failed:
                failed = True
                assert any(
                    node.pending_workspace_payload is not None
                    and node.pending_workspace_payload[0] == incoming.resolve()
                    for node in manager._tool_graph.nodes.values()
                )
                raise RuntimeError("Load failed after node registration")
            return restore_links(*args, **kwargs)

        monkeypatch.setattr(
            controller.loading, "_restore_workspace_link_groups", _fail_after_nodes_load
        )
        with pytest.raises(RuntimeError, match="after node registration"):
            controller.loading._load_workspace_file(
                incoming,
                replace=replace,
                associate=replace,
                mark_dirty=False,
                select=False,
            )
        assert manager.ntools == 1
        assert manager._node_for_target(0).current_revision_id == current_id
        assert manager._workspace_state.path == (
            original.resolve() if associated else None
        )
        if not associated:
            assert original.resolve() in controller._workspace_sources
        for record in manager._provenance_revisions.reachable([current_id]):
            assert record.checkpoint.source.file_path == str(original)
        with pytest.raises(BlockingIOError):
            workspace_storage._acquire_workspace_document_lock(original)
        lock = workspace_storage._acquire_workspace_document_lock(incoming)
        lock.unlock()
        incoming.unlink()
        xr.testing.assert_identical(
            manager._provenance_revisions.resolve_data(historical_id).compute(),
            expected,
        )


@pytest.mark.parametrize("broken", [False, True])
def test_workspace_replacement_owns_interpolation_history_and_pending_auto(
    qtbot, tmp_path, manager_context, monkeypatch, broken
):
    import gc

    from erlab._provenance._operations import NormalizeOperation
    from erlab.interactive.imagetool.dialogs import InterpolationDialog
    from erlab.interactive.imagetool.manager._console import ToolsNamespace

    raw = xr.DataArray(
        np.arange(12.0).reshape(3, 4),
        coords={"x": [0.0, 1.0, 2.0], "y": [0.0, 1.0, 2.0, 3.0]},
        dims=("x", "y"),
        name="spectrum",
    )
    expected = raw.isel(x=[0, 2], y=[1, 3])
    path = tmp_path / "incoming.itws"
    with manager_context() as manager:

        def add(array):
            return manager._node_for_target(
                manager.add_imagetool(
                    itool(array, manager=False, execute=False), show=False
                )
            )

        source = add(raw)
        grid = add(xr.zeros_like(expected).rename("grid"))
        dialog = InterpolationDialog(source.slicer_area)
        dialog.target_tabs.setCurrentIndex(1)
        dialog.target_tool_selector.set_current_uid(grid.uid)
        dialog.accept()
        assert dialog.result() == QtWidgets.QDialog.DialogCode.Accepted
        child_uid = source._childtool_indices[-1]
        session = manager._operations
        graph = session.graph
        child_source = graph.source_revision(child_uid)
        if broken:
            manager._node_for_target(child_uid).slicer_area.apply_filter_operation(
                NormalizeOperation(dims=("x",), mode="min")
            )
        child_revision = graph.current_revision(child_uid)
        original = graph.current_revision(source.uid)
        loader = manager._workspace_controller.loading
        if broken:
            with h5py.File(path, "w") as document:
                document.attrs["imagetool_workspace_schema_version"] = 4
                document.create_group("0")
        else:
            manager._workspace_controller.saving._save_workspace_document(path)

        ToolsNamespace(manager)[source.index][:] = 40.0
        qtbot.wait_until(lambda: graph.is_stale(child_uid))
        graph_ids = graph.revision_ids
        current_inputs = graph.next_inputs(child_uid)
        # Queue a genuine Auto refresh on the last turn of the old document.
        # Replace drains GUI events while the incoming windows are installed.
        backup = loader._workspace_replace_backup_for_load

        def queue_auto_after_backup(path):
            result = backup(path)
            manager._node_for_target(child_uid)._set_source_auto_update(True)
            return result

        remove_all = manager.remove_all_tools

        def close_windows():
            remove_all()
            QtWidgets.QApplication.processEvents()
            assert graph.current_revision(child_uid) == child_revision

        def replace_workspace():
            with monkeypatch.context() as boundary:
                boundary.setattr(
                    loader,
                    "_workspace_replace_backup_for_load",
                    queue_auto_after_backup,
                )
                boundary.setattr(manager, "remove_all_tools", close_windows)
                return loader._load_workspace_file(
                    path, replace=True, associate=True, mark_dirty=False, select=False
                )

        if broken:
            with pytest.raises(ValueError, match="No workspace windows"):
                replace_workspace()
            assert manager._operations is session
            assert graph.revision_ids == graph_ids
            assert graph.next_inputs(child_uid) == current_inputs
            restored_source = manager._node_for_target(source.uid)
            assert restored_source.revision_id_for_role(
                "displayed", owner="graph"
            ) == graph.current_revision(source.uid)
            child = manager._node_for_target(child_uid)
            assert child.source_auto_update
            manager._set_metadata_node(child)
            assert not manager.metadata_provenance_page.sources.isHidden()
            assert child.current_revision_id == child_source
            assert (
                child.revision_id_for_role("displayed", owner="graph") == child_revision
            )
            xr.testing.assert_identical(
                ToolsNamespace(manager).checkpoint(original), raw
            )
            xr.testing.assert_identical(graph.data(child_source), expected)
            np.testing.assert_array_equal(
                graph.data(child_revision), expected - expected.min("x")
            )
            qtbot.wait_until(
                lambda: graph.current_revision(child_uid) != child_revision
            )
            np.testing.assert_array_equal(
                child.slicer_area.displayed_data, xr.zeros_like(expected)
            )
            child.slicer_area.apply_filter_operation(None)
            xr.testing.assert_identical(
                child.slicer_area.displayed_data, xr.full_like(expected, 40)
            )
            # Releasing the last follower keeps each restored source's checkpoint.
            grid_revision = graph.current_revision(grid.uid)
            manager._remove_uid_target(child_uid)
            assert grid.uid not in graph
            xr.testing.assert_identical(
                manager._provenance_revisions.resolve_data(grid_revision),
                xr.zeros_like(expected).rename("grid"),
            )
        else:
            assert replace_workspace()
            assert manager._operations is not session
            assert manager._provenance_revisions is not session.revisions
            assert not graph.entry_ids
            assert not session.revisions.revision_ids
            child = manager._node_for_target(child_uid)
            assert child.current_revision_id == child_revision
            xr.testing.assert_identical(child.data_for_role("source"), expected)
            old_graph = weakref.ref(graph)
            del session, graph
            gc.collect()
            assert old_graph() is None


def test_manager_workspace_replace_load_failure_restores_previous_workspace(
    qtbot,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(
            np.arange(25).reshape((5, 5)),
            dims=["x", "y"],
            coords={"x": np.arange(5), "y": np.arange(5)},
        )

        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)

        current_fname = tmp_path / "current.itws"
        manager._workspace_controller.saving._save_workspace_document(current_fname)
        adopt_workspace_path(manager, current_fname)
        manager._workspace_controller._mark_workspace_clean()

        broken_fname = tmp_path / "broken.itws"
        with h5py.File(broken_fname, "w") as h5_file:
            h5_file.attrs["imagetool_workspace_schema_version"] = 4
            h5_file.create_group("0")

        with pytest.raises(ValueError, match="No workspace windows") as exc_info:
            manager._workspace_controller.loading._load_workspace_file(
                broken_fname,
                replace=True,
                associate=True,
                mark_dirty=False,
                select=False,
            )
        assert isinstance(exc_info.value.__cause__, ValueError)
        assert "Workspace node" in str(exc_info.value.__cause__)

        assert manager.workspace_path == str(current_fname.resolve())
        assert manager.ntools == 1
        xarray.testing.assert_equal(manager.get_imagetool(0).slicer_area._data, data)
        assert not manager.is_workspace_modified


def test_manager_workspace_replace_load_failure_uses_clean_file_backup(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(
            np.arange(25).reshape((5, 5)),
            dims=["x", "y"],
            coords={"x": np.arange(5), "y": np.arange(5)},
        )
        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)

        original_uid = manager._node_for_target(0).uid
        current_fname = tmp_path / "current-clean.itws"
        manager._workspace_controller.saving._save_workspace_document(current_fname)
        adopt_workspace_path(manager, current_fname)
        manager._workspace_controller._mark_workspace_clean()

        def _fail_to_datatree(*_args, **_kwargs):
            raise AssertionError("clean associated replace load should use file backup")

        monkeypatch.setattr(
            manager._workspace_controller.saving, "_to_datatree", _fail_to_datatree
        )

        broken_fname = tmp_path / "broken-clean.itws"
        with h5py.File(broken_fname, "w") as h5_file:
            h5_file.attrs["imagetool_workspace_schema_version"] = 4
            h5_file.create_group("0")

        with pytest.raises(ValueError, match="No workspace windows"):
            manager._workspace_controller.loading._load_workspace_file(
                broken_fname,
                replace=True,
                associate=True,
                mark_dirty=False,
                select=False,
            )

        assert manager.workspace_path == str(current_fname.resolve())
        assert manager._node_for_target(0).uid == original_uid
        assert manager.ntools == 1
        xarray.testing.assert_equal(manager.get_imagetool(0).slicer_area._data, data)
        assert not manager.is_workspace_modified


@pytest.mark.parametrize(
    "source_state", ["available", "missing_before", "moved_during", "modified_during"]
)
def test_workspace_replace_backs_up_shared_pending_images(
    monkeypatch, tmp_path, manager_context, source_state
) -> None:
    source = tmp_path / "imported.itws"
    incoming = tmp_path / "broken.itws"
    data = xr.DataArray(
        np.arange(25.0).reshape(5, 5),
        coords={"x": np.arange(5), "y": np.arange(5)},
        name="saved",
    )
    with manager_context() as manager:
        tool = itool(data, manager=False, execute=False)
        manager.add_imagetool(tool, show=False)
        tool.hide()
        saver = manager._workspace_controller.saving
        monkeypatch.setattr(saver, "_workspace_compression_mode", lambda: "none")
        saver._save_workspace_document(source)
        manager.remove_all_tools()
        original_group = _current_workspace_payload_path(source)
        with h5py.File(source, "r+") as doc:
            alternate = doc.create_group("alias")
            for name, dataset in doc[original_group].items():
                alternate[name] = dataset
            alternate.attrs.update(doc[original_group].attrs)
            alternate.attrs["row_setting"] = "stored in alternate group"
        loader = manager._workspace_controller.loading
        for _ in range(2):
            assert loader._load_workspace_file(
                source, replace=False, associate=False, mark_dirty=True, select=False
            )
        nodes = tuple(manager._tool_graph.root_wrappers.values())
        assert len(nodes) == 2
        payload = nodes[0].pending_workspace_memory_payload
        assert payload is not None
        assert nodes[1].pending_workspace_memory_payload == payload
        expected = {}
        for idx, node in enumerate(nodes):
            node.name = f"image-{idx}"
            node.note = f"note-{idx}"
            expected[node.uid] = (
                node.index,
                node.name,
                node.note,
                node.snapshot_token,
                node.current_revision_id,
            )
        # A pending row can inherit its window settings from the stored object.
        nodes[1].set_pending_workspace_memory_payload(source, "alias")
        payloads = {node.uid: node.pending_workspace_memory_payload for node in nodes}
        with h5py.File(incoming, "w") as doc:
            doc.attrs["imagetool_workspace_schema_version"] = 4
            doc.create_group("0")
        capturing = False
        signal_reads = []
        getitem = h5py.Dataset.__getitem__

        def record_read(dataset, key, *args, **kwargs):
            if (
                capturing
                and dataset.name.rsplit("/", 1)[-1]
                == _persistence_constants.ITOOL_DATA_NAME
            ):
                signal_reads.append(dataset.name)
            return getitem(dataset, key, *args, **kwargs)

        monkeypatch.setattr(h5py.Dataset, "__getitem__", record_read)

        def reject_materialization(*args, **kwargs):
            pytest.fail(
                "Replace constructed a pending window while capturing its backup"
            )

        monkeypatch.setattr(
            loader.pending,
            "_materialize_pending_workspace_payload",
            reject_materialization,
        )
        moved = tmp_path / "moved.itws"
        if source_state == "missing_before":
            source.rename(moved)
            with pytest.raises(FileNotFoundError):
                loader._load_workspace_file(
                    incoming,
                    replace=True,
                    associate=True,
                    mark_dirty=False,
                    select=False,
                )
            assert tuple(manager._tool_graph.root_wrappers.values()) == nodes
            lock = workspace_storage._acquire_workspace_document_lock(incoming)
            lock.unlock()
            return
        recover = loader._recoverable_pending_images
        if source_state == "available":
            # Exercise the Windows content comparison on all test hosts.
            monkeypatch.setattr(
                loader,
                "_recoverable_pending_images",
                lambda backup, tree, **kwargs: recover(
                    backup, tree, compare_contents=True
                ),
            )
        capture = loader._workspace_replace_backup_for_load

        def change_after_capture(*args):
            nonlocal capturing
            capturing = True
            try:
                backup = capture(*args)
            finally:
                capturing = False
            if source_state == "moved_during":
                source.rename(moved)
            elif source_state == "modified_during":
                info = source.stat()
                with h5py.File(source) as doc:
                    signal = doc[original_group][_persistence_constants.ITOOL_DATA_NAME]
                    assert signal.id.get_create_plist().get_nfilters() == 0
                    offset = (
                        signal.id.get_offset()
                        if signal.chunks is None
                        else signal.id.get_chunk_info_by_coord((0, 0)).byte_offset
                    )
                    value = np.array(-999, dtype=signal.dtype).tobytes()
                with source.open("r+b") as stream:
                    stream.seek(offset)
                    stream.write(value)
                with h5py.File(source) as doc:
                    assert (
                        doc[original_group][_persistence_constants.ITOOL_DATA_NAME][
                            0, 0
                        ]
                        == -999
                    )
                os.utime(source, ns=(info.st_atime_ns, info.st_mtime_ns))
                changed = source.stat()
                assert (changed.st_ino, changed.st_size, changed.st_mtime_ns) == (
                    info.st_ino,
                    info.st_size,
                    info.st_mtime_ns,
                )
            return backup

        monkeypatch.setattr(
            loader, "_workspace_replace_backup_for_load", change_after_capture
        )
        with pytest.raises(ValueError, match="No workspace windows"):
            loader._load_workspace_file(
                incoming, replace=True, associate=True, mark_dirty=False, select=False
            )
        assert len(signal_reads) == 1
        assert set(manager._tool_graph.nodes) == set(expected)
        monkeypatch.undo()
        for uid, (index, name, note, token, revision) in expected.items():
            restored = manager._node_for_target(index)
            assert (
                restored.uid,
                restored.name,
                restored.note,
                restored.snapshot_token,
                restored.current_revision_id,
            ) == (uid, name, note, token, revision)
            if source_state == "available":
                assert restored.imagetool is None
                assert restored.pending_workspace_memory_payload == payloads[uid]
                if payloads[uid] == (source, "alias"):
                    assert (
                        restored.pending_workspace_payload_attrs["row_setting"]
                        == "stored in alternate group"
                    )
            else:
                assert restored.imagetool is not None
            xr.testing.assert_identical(
                manager.get_imagetool(index).slicer_area._data, data.rename(name)
            )
        if source_state != "available":
            left, right = (
                manager.get_imagetool(node.index).slicer_area._data for node in nodes
            )
            assert not np.shares_memory(left.values, right.values)
        assert manager.is_workspace_modified
    # The external document and the failed target must both release their locks.
    for path in (source, incoming):
        lock = workspace_storage._acquire_workspace_document_lock(path)
        lock.unlock()


def test_workspace_replace_skips_pending_images_below_unsavable_tool(
    monkeypatch, tmp_path, manager_context
) -> None:
    data = xr.DataArray(np.arange(9.0).reshape(3, 3), dims=("x", "y"))
    with manager_context() as manager:
        root = manager.add_imagetool(
            itool(data, manager=False, execute=False), show=False
        )
        tool = _AddedTimeChildTool(data)
        parent = add_source_childtool(manager, tool, root, show=False)
        loader = manager._workspace_controller.loading
        child = loader.pending._register_pending_workspace_imagetool(
            xr.Dataset(),
            parent_target=parent,
            node_path=None,
            kwargs={},
            pending_workspace_memory_payload=(tmp_path / "unavailable.itws", "image"),
            loaded_targets_by_uid=None,
        )
        monkeypatch.setattr(tool, "can_save_and_load", lambda: False)
        backup = loader._workspace_replace_backup_for_load(None)
        try:
            assert backup.tree is not None
            assert set(backup.tree[str(root)].children) == {"imagetool"}
            assert manager._node_for_target(child).imagetool is None
        finally:
            backup.close()


def test_manager_workspace_replace_load_failure_keeps_dirty_memory_backup(
    qtbot,
    monkeypatch,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:

    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(np.arange(25).reshape((5, 5)), dims=["x", "y"])
        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=False)
        uid = manager._tool_graph.root_wrappers[0].uid

        current_fname = tmp_path / "current-dirty.itws"
        manager._workspace_controller.saving._save_workspace_document(current_fname)
        adopt_workspace_path(manager, current_fname)
        manager._workspace_controller._mark_workspace_clean()
        manager._workspace_controller._mark_node_state_dirty(uid)
        assert manager.is_workspace_modified

        to_datatree_calls = 0
        original_to_datatree = manager._workspace_controller.saving._to_datatree

        def _record_to_datatree(*args, **kwargs):
            nonlocal to_datatree_calls
            to_datatree_calls += 1
            return original_to_datatree(*args, **kwargs)

        monkeypatch.setattr(
            manager._workspace_controller.saving, "_to_datatree", _record_to_datatree
        )

        broken_fname = tmp_path / "broken-dirty.itws"
        with h5py.File(broken_fname, "w") as h5_file:
            h5_file.attrs["imagetool_workspace_schema_version"] = 4
            h5_file.create_group("0")

        with pytest.raises(ValueError, match="No workspace windows"):
            manager._workspace_controller.loading._load_workspace_file(
                broken_fname,
                replace=True,
                associate=True,
                mark_dirty=False,
                select=False,
            )

        assert to_datatree_calls == 1
        assert manager.workspace_path == str(current_fname.resolve())
        assert manager.ntools == 1
        xarray.testing.assert_equal(manager.get_imagetool(0).slicer_area._data, data)
        assert manager.is_workspace_modified


def test_manager_workspace_load_visible_windows_stays_clean_after_events(
    qtbot,
    tmp_path,
    manager_context: Callable[
        ..., typing.ContextManager[erlab.interactive.imagetool.manager.ImageToolManager]
    ],
) -> None:
    with manager_context() as manager:
        qtbot.wait_until(erlab.interactive.imagetool.manager.is_running)
        data = xr.DataArray(np.arange(25).reshape((5, 5)), dims=["x", "y"])

        root = itool(data, manager=False, execute=False)
        assert isinstance(root, erlab.interactive.imagetool.ImageTool)
        manager.add_imagetool(root, show=True)
        qtbot.wait_until(root.isVisible)

        fname = tmp_path / "visible.itws"
        manager._workspace_controller.saving._save_workspace_document(fname)
        adopt_workspace_path(manager, fname)
        manager._workspace_controller._mark_workspace_clean()

        assert manager._workspace_controller.loading._load_workspace_file(
            fname, replace=True, associate=True, mark_dirty=False, select=False
        )
        qtbot.wait_until(lambda: manager.ntools == 1, timeout=5000)
        for _ in range(3):
            QtWidgets.QApplication.sendPostedEvents(None, 0)
            QtWidgets.QApplication.processEvents()

        assert not manager.is_workspace_modified


def _standalone_app_settings(state: dict[str, typing.Any]) -> dict[str, typing.Any]:
    if "geometry" in state:
        # Workspace manifests omit optional overlay images that are not set.
        state = AngleCalculatorState.model_validate(state).model_dump(
            mode="json", exclude_none=True
        )
    # Qt can change window geometry and aspect-locked plot ranges on show.
    return {
        key: value
        for key, value in state.items()
        if key
        not in {"window_state", "momentum_range", "angle_range", "out_of_plane_range"}
    }


def _configure_workspace_app(
    manager: ImageToolManager, key: str
) -> tuple[typing.Any, dict[str, typing.Any]]:
    widget = manager._show_standalone_app(key)
    state = widget.workspace_state_payload()
    if key == "ptable":
        state.update(
            selected_atomic_numbers=[6, 8],
            current_atomic_number=8,
            anchor_atomic_number=6,
            plot_atomic_number=6,
            plot_target_user_selected=True,
            photon_energy="80",
            work_function="4.5",
            max_harmonic=3,
            notation="iupac",
        )
    else:
        state["geometry"]["photon_energy"] = 21.2
        state["geometry"]["sample_work_function"] = 4.7
        state["geometry"]["low_energy_correction"] = True
        state.update(lattice_a=4.123456789, cutoff_visible=True)
    widget.restore_workspace_state(state)
    return widget, _standalone_app_settings(widget.workspace_state_payload())


@pytest.mark.parametrize("key", ["angle_calculator", "ptable"])
def test_manager_standalone_app_close_retains_workspace_state(
    qtbot, manager_context, tmp_path, key
):
    with manager_context() as manager:
        adopt_workspace_path(manager, tmp_path / "apps.itws")
        widget, expected = _configure_workspace_app(manager, key)
        qtbot.wait_until(widget.isVisible)
        manager._workspace_controller._mark_workspace_clean()

        assert widget.close()
        assert not widget.isVisible()
        cached = manager._standalone_app_pending_states[key]
        assert not cached["window_state"]["visible"]
        assert _standalone_app_settings(cached) == expected
        assert manager.is_workspace_modified

        reopened = manager._show_standalone_app(key)
        assert reopened is widget
        assert _standalone_app_settings(reopened.workspace_state_payload()) == expected

        manager._close_standalone_app(key)
        assert key not in manager._standalone_app_windows
        cached = manager._standalone_app_pending_states[key]
        assert not cached["window_state"]["visible"]
        assert _standalone_app_settings(cached) == expected

        recreated = manager._show_standalone_app(key)
        assert recreated is not widget
        assert recreated.isVisible()
        assert _standalone_app_settings(recreated.workspace_state_payload()) == expected


@pytest.mark.parametrize("key", ["angle_calculator", "ptable"])
def test_manager_workspace_roundtrip_closed_standalone_app(
    qtbot, manager_context, tmp_path, key
):
    with manager_context() as manager:
        widget, expected = _configure_workspace_app(manager, key)
        qtbot.wait_until(widget.isVisible)
        manager._close_standalone_app(key)
        path = tmp_path / f"closed-{key}.itws"
        manager._workspace_controller.saving._save_workspace_document(path)
        saved = _current_workspace_manifest(path)["standalone_apps"]["apps"][key]
        assert not saved["window_state"]["visible"]
        assert _standalone_app_settings(saved) == expected
        assert key not in manager._standalone_app_windows

        assert manager._workspace_controller.loading._load_workspace_file(
            path,
            replace=True,
            associate=True,
            mark_dirty=False,
            select=False,
        )
        assert key not in manager._standalone_app_windows
        assert manager._standalone_app_pending_states[key] == saved
        assert not manager.is_workspace_modified

        for index in range(2):
            resaved_path = tmp_path / f"closed-{key}-resaved-{index}.itws"
            manager._workspace_controller.saving._save_workspace_document(resaved_path)
            assert (
                _current_workspace_manifest(resaved_path)["standalone_apps"]["apps"][
                    key
                ]
                == saved
            )
            assert key not in manager._standalone_app_windows
            assert not manager.is_workspace_modified

        reopened = manager._show_standalone_app(key)
        assert reopened is not widget
        qtbot.wait_until(reopened.isVisible)
        assert _standalone_app_settings(reopened.workspace_state_payload()) == expected


def test_manager_workspace_replacement_clears_closed_standalone_app_state(
    qtbot, manager_context, tmp_path
):
    with manager_context() as manager:
        empty_path = tmp_path / "empty-app-state.itws"
        manager._workspace_controller.saving._save_workspace_document(empty_path)
        assert not _current_workspace_manifest(empty_path)["standalone_apps"]["apps"]

        for key in ("angle_calculator", "ptable"):
            widget, _expected = _configure_workspace_app(manager, key)
            qtbot.wait_until(widget.isVisible)
            manager._close_standalone_app(key)
            assert key in manager._standalone_app_pending_states

        assert manager._workspace_controller.loading._load_workspace_file(
            empty_path,
            replace=True,
            associate=True,
            mark_dirty=False,
            select=False,
        )
        assert not manager._standalone_app_pending_states
        assert not manager._standalone_app_windows
        assert not manager.is_workspace_modified

        resaved_path = tmp_path / "empty-app-state-resaved.itws"
        manager._workspace_controller.saving._save_workspace_document(resaved_path)
        assert not _current_workspace_manifest(resaved_path)["standalone_apps"]["apps"]


@pytest.mark.parametrize("manifest", [None, {}])
def test_manager_workspace_missing_standalone_app_state_clears_cache(
    manager_context, manifest
):
    with manager_context() as manager:
        manager._standalone_app_pending_states["angle_calculator"] = {}
        manager.show_ptable()
        with manager._workspace_load_context():
            manager._workspace_controller.loading._restore_standalone_apps_state(
                manifest
            )
        assert not manager._standalone_app_pending_states
        assert not manager._standalone_app_windows
        snapshot = (
            manager._workspace_controller.saving._workspace_standalone_apps_snapshot()
        )
        assert not snapshot["apps"]


def test_manager_workspace_roundtrip_angle_calculator(qtbot, manager_context, tmp_path):
    options = erlab.interactive.options.model
    options.angle_calculator.show_laser_arpes_controls = False
    erlab.interactive.options.model = options
    with manager_context() as manager:
        overrides = {
            "angle_calculator/configuration": 4,
            "angle_calculator/photon_energy": 40.0,
            "angle_calculator/analyzer_work_function": 4.5,
        }
        manager._set_workspace_option_overrides(overrides)
        manager.show_angle_calculator()
        angle_calculator = manager.angle_calculator_window
        qtbot.wait_until(angle_calculator.isVisible)
        state = angle_calculator.workspace_state_payload()
        state["geometry"]["photon_energy"] = 21.2
        state["geometry"]["sample_work_function"] = 4.7
        state["geometry"]["low_energy_correction"] = True
        state["cutoff_visible"] = True
        state["overlays"]["pockets"] = [
            {
                "uid": "workspace-pocket",
                "point_group": "3m",
                "symmetry_angle": 17.0,
                "center": [0.1, -0.05],
                "radii": [0.08, 0.04],
                "rotation": 35.0,
                "visible": True,
                "symmetry": True,
                "color": "#e69f00",
            }
        ]
        lattice_fields = {
            "lattice_a": 4.123456789,
            "lattice_b": 5.234567891,
            "lattice_c": 7.345678912,
            "lattice_alpha": 80.123456789,
            "lattice_beta": 95.234567891,
            "lattice_gamma": 110.345678912,
            "lattice_rotation": 17.123456789,
            "centering": "I",
        }
        state.update(lattice_fields)
        image = QtGui.QImage(3, 2, QtGui.QImage.Format.Format_ARGB32)
        image.fill(QtGui.QColor("red"))
        image_buffer = QtCore.QBuffer()
        image_buffer.open(QtCore.QIODevice.OpenModeFlag.WriteOnly)
        assert image.save(image_buffer, "PNG")
        state["overlays"]["image"] = {
            "png_base64": bytes(image_buffer.data().toBase64()).decode("ascii"),
            "center": [0.2, -0.1],
            "width": 0.8,
            "opacity": 0.6,
            "visible": True,
            "name": "reference.png",
        }
        angle_calculator.restore_workspace_state(state)
        # Keep ranges fixed while the restored axis labels change the plot layout.
        for plot in (angle_calculator.momentum_plot, angle_calculator.angle_plot):
            plot.setAspectLocked(False)
        expected = angle_calculator.workspace_state_payload()
        path = tmp_path / "angle_calculator.itws"
        manager._workspace_controller.saving._save_workspace_document(path)
        manifest = _current_workspace_manifest(path)
        saved = manifest["standalone_apps"]["apps"]["angle_calculator"]
        # The window manager can adjust the frame position while saving.
        assert {
            key: value for key, value in saved.items() if key != "window_state"
        } == {key: value for key, value in expected.items() if key != "window_state"}
        assert saved["window_state"]["visible"]
        manager._close_standalone_app("angle_calculator")
        manager._set_workspace_option_overrides({})
        assert manager._workspace_controller.loading._load_workspace_file(
            path,
            replace=True,
            associate=True,
            mark_dirty=False,
            select=False,
        )
        restored = manager.angle_calculator_window
        assert manager.workspace_option_overrides() == overrides
        qtbot.wait_until(restored.isVisible)
        actual = restored.workspace_state_payload()
        assert actual["geometry"] == expected["geometry"]
        assert actual["geometry"]["sample_work_function"] == 4.7
        assert actual["geometry"]["low_energy_correction"]
        assert actual["cutoff_visible"] == expected["cutoff_visible"]
        assert actual["cutoff_visible"]
        assert restored.correction_check.isChecked()
        assert restored.cutoff_check.isChecked()
        assert restored.inputs["sample_work_function"].isHidden()
        assert restored.correction_check.isHidden()
        assert restored.cutoff_check.isHidden()
        assert not restored._laser_arpes_summary.isHidden()
        assert actual["overlays"]["pockets"] == expected["overlays"]["pockets"]
        for field, value in lattice_fields.items():
            assert actual[field] == expected[field] == value
        assert actual["overlays"]["image"] == expected["overlays"]["image"]
        assert not restored.undoable
        assert not restored.redoable
        restored.inputs["photon_energy"].setValue(22.2)
        restored._flush_pending_history_write()
        manager._workspace_controller._mark_workspace_clean()
        restored.undo()
        assert restored.inputs["photon_energy"].value() == 21.2
        qtbot.wait_until(lambda: manager.is_workspace_modified)
        manager._workspace_controller._mark_workspace_clean()
        restored.redo()
        assert restored.inputs["photon_energy"].value() == 22.2
        qtbot.wait_until(lambda: manager.is_workspace_modified)
        assert manager._workspace_state.layout_modified


def test_manager_workspace_validates_angle_calculator_state(manager_context):
    with manager_context() as manager:
        validate = manager._workspace_controller._validated_standalone_app_state
        assert validate("angle_calculator", {"geometry": "invalid"}) is None
        assert validate("angle_calculator", {}) is not None


@pytest.mark.parametrize("memory_backup", [False, True])
@pytest.mark.parametrize("original_visible", [False, True])
def test_failed_workspace_replacement_restores_standalone_app_backup(
    qtbot, monkeypatch, tmp_path, manager_context, memory_backup, original_visible
) -> None:
    data = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "y"))
    original = tmp_path / "original.itws"
    incoming = tmp_path / "incoming.itws"

    def _set_metadata(manager, label, widths):
        directory = tmp_path / label
        directory.mkdir(exist_ok=True)
        manager.resize(720, 600)
        QtWidgets.QApplication.processEvents()
        manager.main_splitter.setSizes(widths)
        manager._workspace_controller.loading._restore_workspace_loader_state(
            {
                "loader_state": {
                    "recent_directory": str(directory),
                    "recent_name_filter": label,
                    "manager_loader_kwargs_by_filter": {label: {"sentinel": label}},
                }
            }
        )
        QtWidgets.QApplication.processEvents()

    with manager_context() as manager:
        manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(data + 10, _in_manager=True),
            show=False,
        )
        manager.set_workspace_option_override(
            "angle_calculator.show_laser_arpes_controls", True
        )
        _configure_workspace_app(manager, "ptable")
        _set_metadata(manager, "incoming-loader", [540, 180])
        manager._workspace_controller.saving._save_workspace_document(incoming)

    with manager_context() as manager:
        index = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(data, _in_manager=True), show=False
        )
        node = manager._node_for_target(index)
        revision_id = node.revision_id_for_role("source")
        manager.set_workspace_option_override(
            "angle_calculator.show_laser_arpes_controls", False
        )
        _configure_workspace_app(manager, "angle_calculator")
        if not original_visible:
            manager._close_standalone_app("angle_calculator")
        controller = manager._workspace_controller
        _set_metadata(manager, "original-loader", [180, 540])
        controller.saving._save_workspace_document(original)
        adopt_workspace_path(manager, original)
        _set_metadata(manager, "original-loader", [180, 540])
        controller._mark_workspace_clean()
        if memory_backup:
            # Closed app settings can differ from the last saved workspace.
            _configure_workspace_app(manager, "angle_calculator")
            widget = manager._standalone_app_windows["angle_calculator"]
            widget.inputs["photon_energy"].setValue(38.4)
            assert manager.is_workspace_modified
            if not original_visible:
                manager._close_standalone_app("angle_calculator")
        expected_metadata = controller.saving._workspace_metadata_snapshot()
        expected_apps = expected_metadata["standalone_apps"]
        expected_splitter_sizes = manager.main_splitter.sizes()
        expected_modified = manager.is_workspace_modified
        expected_node_uid = node.uid
        backup_modes = []
        create_backup = controller.loading._workspace_replace_backup_for_load

        def _record_backup(*args, **kwargs):
            backup = create_backup(*args, **kwargs)
            backup_modes.append(backup.tree is not None)
            return backup

        monkeypatch.setattr(
            controller.loading, "_workspace_replace_backup_for_load", _record_backup
        )
        apply_state = manager._apply_standalone_app_state
        failed = False

        def _fail_incoming_app(key, *args):
            nonlocal failed
            if key == "ptable" and not failed:
                failed = True
                assert key in manager._standalone_app_windows
                raise RuntimeError("Incoming app restore failed")
            return apply_state(key, *args)

        monkeypatch.setattr(manager, "_apply_standalone_app_state", _fail_incoming_app)
        with pytest.raises(RuntimeError, match="Incoming app restore failed"):
            controller.loading._load_workspace_file(
                incoming,
                replace=True,
                associate=True,
                mark_dirty=False,
                select=False,
            )
        assert backup_modes == [memory_backup]
        assert manager.ntools == 1
        restored_node = manager._node_for_target(index)
        assert restored_node.uid == expected_node_uid
        assert restored_node.current_revision_id == revision_id
        assert manager.is_workspace_modified == expected_modified
        assert manager._workspace_state.path == original.resolve()
        assert (
            controller.saving._workspace_loader_state_snapshot()
            == (expected_metadata["loader_state"])
        )
        assert manager.main_splitter.sizes() == expected_splitter_sizes
        assert (
            controller.saving._workspace_layout_snapshot()["main_splitter"]
            == (expected_metadata["manager_layout"]["main_splitter"])
        )
        assert (
            manager.workspace_option_overrides()
            == (expected_metadata["interactive_option_overrides"]["overrides"])
        )
        assert set(manager._standalone_app_windows) == (
            {"angle_calculator"} if original_visible else set()
        )
        assert set(manager._standalone_app_pending_states) == {"angle_calculator"}
        restored_apps = controller.saving._workspace_standalone_apps_snapshot()
        if original_visible:
            restored_app = restored_apps["apps"]["angle_calculator"]
            expected_app = expected_apps["apps"]["angle_calculator"]
            assert restored_app["window_state"]["visible"]
            assert _standalone_app_settings(restored_app) == _standalone_app_settings(
                expected_app
            )
        else:
            assert restored_apps == expected_apps
        xr.testing.assert_identical(
            manager._provenance_revisions.resolve_data(revision_id).compute(), data
        )
        with pytest.raises(BlockingIOError):
            workspace_storage._acquire_workspace_document_lock(original)
        lock = workspace_storage._acquire_workspace_document_lock(incoming)
        lock.unlock()
        reopened = manager._show_standalone_app("angle_calculator")
        assert not reopened._show_laser_arpes_controls
        assert _standalone_app_settings(reopened.workspace_state_payload()) == (
            _standalone_app_settings(expected_apps["apps"]["angle_calculator"])
        )


@pytest.mark.parametrize("follow_source", [False, True])
def test_workspace_import_keeps_closed_sources_detached(
    tmp_path, manager_context, follow_source
) -> None:
    data = xr.DataArray(np.arange(6.0).reshape(2, 3), dims=("x", "y"))
    offset = xr.ones_like(data)
    path = tmp_path / "closed-source.itws"
    with manager_context() as manager:
        source_index = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(data, _in_manager=True), show=False
        )
        source = manager._node_for_target(source_index)
        source_uid = source.uid
        captured = manager._lineage_controller._script_input_for_node(
            source, name="data"
        ).model_copy(update={"follow_source": follow_source})
        offset_index = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(offset, _in_manager=True), show=False
        )
        live = manager._lineage_controller._script_input_for_node(
            manager._node_for_target(offset_index), name="offset"
        )
        derived_spec = script(
            ScriptCodeOperation(label="Add offset", code="derived = data + offset"),
            start_label="Calculation",
            primary_input="data",
            active_name="derived",
            script_inputs=(captured, live),
        )
        derived_index = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(data + offset, _in_manager=True),
            show=False,
            provenance_spec=derived_spec,
        )
        derived = manager._node_for_target(derived_index)
        final_spec = script(
            ScriptCodeOperation(label="Add one", code="derived = data + 1"),
            start_label="Calculation",
            primary_input="data",
            active_name="derived",
            script_inputs=(
                manager._lineage_controller._script_input_for_node(
                    derived, name="data"
                ),
            ),
        )
        final_index = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(data + offset + 1, _in_manager=True),
            show=False,
            provenance_spec=final_spec,
        )
        manager.remove_imagetool(source_index)
        manager._workspace_controller.saving._save_workspace_document(path)

    def update_offset(manager, derived):
        xr.testing.assert_identical(derived.current_source_data(), data + offset)
        changed = offset + 4
        manager.get_imagetool(offset_index).slicer_area.replace_source_data(changed)
        assert manager._operations.update(derived.uid)
        xr.testing.assert_identical(derived.current_source_data(), data + changed)

    unrelated = tmp_path / "unrelated.itws"
    with manager_context() as manager:
        unrelated_index = manager.add_imagetool(
            erlab.interactive.imagetool.ImageTool(data + 100, _in_manager=True),
            show=False,
            uid=source_uid,
        )
        manager._workspace_controller.saving._save_workspace_document(unrelated)
        assert manager._workspace_controller.loading._load_workspace_file(
            path, replace=False, associate=False, mark_dirty=True, select=False
        )
        derived = manager._node_for_target(derived_index)
        closed = derived.provenance_spec.script_inputs[0]
        nested = (
            manager._node_for_target(final_index)
            .provenance_spec.script_inputs[0]
            .parsed_provenance_spec()
        )
        assert closed.node_uid != source_uid
        assert closed.node_uid not in manager._tool_graph.nodes
        assert nested.script_inputs[0].node_uid == closed.node_uid
        update_offset(manager, derived)
        xr.testing.assert_identical(
            manager._node_for_target(unrelated_index).current_source_data(), data + 100
        )

    # Reversing the import order must leave the original source closed, too.
    with manager_context() as manager:
        load = manager._workspace_controller.loading._load_workspace_file
        assert load(path, replace=True, associate=False, mark_dirty=False, select=False)
        derived = manager._node_for_target(derived_index)
        assert derived.provenance_spec.script_inputs[0].node_uid == source_uid
        assert load(
            unrelated, replace=False, associate=False, mark_dirty=True, select=False
        )
        assert source_uid not in manager._tool_graph.nodes
        update_offset(manager, derived)
