"""Emit notebook code from the recorded edges of a data revision."""

from __future__ import annotations

import copy
import pathlib
import typing
import unicodedata
from dataclasses import replace

from erlab._provenance import Application, FileLoad, FileVersion
from erlab._provenance._files import (
    _capture_loader_file,
    _deserialize_loader_kwargs,
    _registered_local_callable_loader,
    _resolve_load_func,
)
from erlab._provenance._model import FileLoadSource, script
from erlab._provenance._operations import ScriptCodeOperation
from erlab.interactive.imagetool._provenance._graph import (
    ReplayGraph,
    ReplayGraphError,
    _add_file_load_node,
    _compile_spec,
    _file_seed_code_parts,
    _memoized_input_provenance_resolver,
    _validate_external_input_name,
    emit_replay_code,
)
from erlab.utils.misc import _is_valid_identifier

if typing.TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    import xarray as xr

    from erlab._provenance import DataRevision
    from erlab._provenance._document import RecordedHistory
    from erlab._provenance._model import ToolProvenanceSpec


def _add_recorded_file(
    graph: ReplayGraph, revision_id: str, load: FileLoad, backing: FileVersion
) -> None:
    if graph.display:
        # This also applies when a script uses a recorded result as its input.
        try:
            backing.verify()
        except OSError as exc:
            raise ReplayGraphError(
                f"Supply a notebook name for checkpointed revision {revision_id!r} "
                f"(file {load.source.path!r})."
            ) from exc
    call = load.call
    source = FileLoadSource(
        path=load.source.path,
        replay_call=call,
        loader_text=call.target,
        loader_label="Loader",
        kwargs_text="",
    )
    setup = code = None
    if graph.display and call.kind != "extension_loader":
        loader = (
            call.target
            if call.kind == "erlab_loader"
            else _registered_local_callable_loader(call.target)
        )
        if loader is None:
            raise ReplayGraphError(f"File loader {call.target!r} is unavailable")
        resolved = _resolve_load_func(
            (loader, _deserialize_loader_kwargs(call.kwargs), call.selection)
        )
        if resolved is not None:
            code = replace(resolved, cast_float64=call.cast_float64).load_code(
                pathlib.Path(load.source.path), assign="data", backing=backing
            )
        if code is None:
            raise ReplayGraphError(
                f"File load cannot emit Python for revision {revision_id!r}. "
                "Supply a checkpoint name."
            )
        setup, code = _file_seed_code_parts(code, "data")
    _add_file_load_node(
        graph,
        source,
        setup_code=setup,
        load_code=code,
        active_name="data",
        key=revision_id,
        backing=backing,
    )


def _add_watched_source(
    replay: ReplayGraph, key: str, spec: ToolProvenanceSpec
) -> None:
    # A live watch supplies the original array, before the ImageTool cast and
    # rename. Mark the locally generated seed so Full Code imports NumPy if needed.
    if not spec.start_label or not spec.seed_code:
        raise ReplayGraphError("The watched input has no replay code.")
    seed = ScriptCodeOperation(
        label=spec.start_label,
        code=spec.seed_code,
        uses_implicit_framework_imports=True,
    )
    source_key = _compile_spec(
        replay,
        script(
            seed,
            *spec.operations,
            start_label=spec.start_label,
            active_name=spec.active_name,
        ),
        display=True,
        trusted_user_code=False,
        structured_file_replay=False,
        external_inputs=None,
        live_input_resolver=None,
        allow_unresolved_inputs=False,
        input_provenance_resolver=_memoized_input_provenance_resolver(),
    )
    replay.add_node(key, "relay", parents=(source_key,))


def _notebook_name(name: str) -> str:
    if not _is_valid_identifier(name):
        raise ValueError(f"Expected a Python identifier, got {name!r}")
    # Python normalizes identifiers before looking them up in a notebook namespace.
    normalized = unicodedata.normalize("NFKC", name)
    if not _is_valid_identifier(normalized):
        raise ValueError(f"Expected a Python identifier, got {normalized!r}")
    _validate_external_input_name(normalized)
    return normalized


def _add_application(
    replay: ReplayGraph,
    key: str,
    producer: Application,
    *,
    final: bool,
    keys: Mapping[str, str] | None = None,
) -> None:
    (_, primary), *others = producer.inputs
    if keys is not None:
        primary = keys[primary]
        others = [(slot, keys[parent]) for slot, parent in others]
    if producer.is_source_view and not final:
        replay.add_node(key, "relay", parents=(primary,))
        return
    # The code emitter takes both the receiver and its source context.
    replay.add_node(
        key,
        "operation",
        parents=(primary, primary, *(source for _, source in others)),
        payload={
            "operation": producer.operation,
            "execution_settings": producer.local_execution,
            "input_bindings": tuple(others),
        },
    )


def _compile_recorded_history(
    replay: ReplayGraph,
    history: RecordedHistory,
    *,
    external_inputs: Mapping[str, xr.DataArray] | None,
    allow_unresolved_inputs: bool,
) -> str:
    """Compile a detached table in one pass, without opening any file."""
    (root,) = history.roots
    lineage = history.lineage(root)
    names = history.source_names(lineage)
    keys: dict[str, str] = {}
    # A document supplied as a script operand has a private namespace.
    prefix = f"recorded:{len(replay.nodes)}"
    for row in lineage:
        revision = row.revision_id
        key = keys[revision] = f"{prefix}:{revision}"
        producer = row.producer
        if isinstance(producer, Application):
            _add_application(replay, key, producer, final=revision == root, keys=keys)
        elif isinstance(producer, FileLoad) and row.backing is not None:
            _add_recorded_file(replay, key, producer, row.backing)
        else:
            name = _notebook_name(names[revision])
            if external_inputs is not None and name in external_inputs:
                replay.add_node(
                    key, "live_input", payload={"data": external_inputs[name]}
                )
            elif replay.display:
                replay.add_node(key, "external_input", payload={"name": name})
            elif allow_unresolved_inputs:
                replay.add_node(key, "live_input", payload={"data": None})
            else:
                raise ReplayGraphError(f"Supply the recorded input {name!r}")
    return keys[root]


def _emit_recorded_lineage(
    lineage: tuple[DataRevision, ...],
    *,
    output_name: str,
    source_names: Mapping[str, str] | None = None,
    verify_file: Callable[[DataRevision], bool] | None = None,
    watched_sources: Mapping[str, ToolProvenanceSpec] | None = None,
) -> str:
    """Emit the recorded inputs and parameters of a retained revision.

    A checkpoint needs a notebook name unless the caller verifies that a
    recorded file can reproduce it or supplies a watched source.
    """
    revision_id = lineage[-1].revision_id
    output_name = _notebook_name(output_name)
    names = {key: _notebook_name(name) for key, name in (source_names or {}).items()}
    if len(set(names.values())) != len(names):
        raise ValueError("Distinct revisions require distinct checkpoint names")
    roots = {
        node.revision_id
        for node in lineage
        if not isinstance(node.producer, Application)
    }
    if unknown := names.keys() - roots:
        raise ValueError(
            f"Checkpoint names must identify recorded origins: {sorted(unknown)!r}"
        )

    replay = ReplayGraph(display=True)
    for node in lineage:
        key = node.revision_id
        producer = node.producer
        if key in names:
            if key == revision_id:
                return (
                    names[key]
                    if names[key] == output_name
                    else f"{output_name} = {names[key]}"
                )
            replay.add_node(key, "external_input", payload={"name": names[key]})
        elif producer is None and watched_sources and key in watched_sources:
            _add_watched_source(replay, key, watched_sources[key])
        elif isinstance(producer, Application):
            _add_application(replay, key, producer, final=key == revision_id)
        elif isinstance(producer, FileLoad):
            unavailable = (
                f"Supply a notebook name for checkpointed revision {key!r} "
                f"(file {producer.source.path!r})."
            )
            if verify_file is None:
                raise ReplayGraphError(unavailable)
            backing = node.backing
            if backing is None:
                # A caller can verify an older checkpoint by content.
                # Bind that check to the file the notebook will reopen.
                call = producer.call
                if call.kind == "callable":
                    backing = _capture_loader_file(
                        producer.source.path,
                        _registered_local_callable_loader(call.target),
                        _deserialize_loader_kwargs(call.kwargs),
                    )
            if backing is None:
                raise ReplayGraphError(unavailable)
            try:
                backing.verify()
                if not verify_file(copy.deepcopy(node)):
                    raise ReplayGraphError(unavailable)
            except OSError as exc:
                raise ReplayGraphError(unavailable) from exc
            _add_recorded_file(replay, key, producer, backing)
        else:
            raise ReplayGraphError(
                f"Supply a notebook name for checkpointed revision {key!r} "
                "(memory source)."
            )
    replay.output_key = revision_id
    return emit_replay_code(
        replay,
        output_name=output_name,
        input_name_overrides=names,
        include_framework_imports=True,
        publish_output=True,
        preserve_extension_versions=True,
    )
