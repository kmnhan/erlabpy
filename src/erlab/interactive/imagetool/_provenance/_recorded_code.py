"""Emit notebook code from the recorded edges of a data revision."""

from __future__ import annotations

import pathlib
import typing
import unicodedata
from dataclasses import replace

from erlab._provenance import Application, FileLoad, FileVersion
from erlab._provenance._files import (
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
    _ReplayInputs,
    _validate_external_input_name,
    emit_replay_code,
)
from erlab.utils.misc import _is_valid_identifier

if typing.TYPE_CHECKING:
    from collections.abc import Collection, Mapping

    import xarray as xr

    from erlab._provenance import DataRevision
    from erlab._provenance._document import RecordedHistory
    from erlab._provenance._model import ToolProvenanceSpec


def _add_recorded_file(
    graph: ReplayGraph, revision_id: str, load: FileLoad, backing: FileVersion
) -> None:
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
        replay_inputs=_ReplayInputs(),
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
    keys: Mapping[str, str],
) -> None:
    (_, primary), *others = producer.inputs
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
    root: str | None = None,
    selected: Collection[str] | None = None,
    external_inputs: Mapping[str, xr.DataArray] | None,
    allow_unresolved_inputs: bool,
) -> str:
    """Share a recorded revision across slots within its document."""
    # A view used by another calculation is an intermediate, even if it is
    # the root of the recorded input. Only a standalone view needs a copy.
    output = None
    if root is None:
        (root,) = history.roots
        output = root
    keys = replay._recorded.setdefault(id(history), {})
    if root in keys:
        return keys[root]
    # The preflight pass omits externally supplied and live inputs. Their
    # producers must not run or contribute code to the authorization request.
    roots = history.roots.keys() if selected is None else selected
    lineage = history.lineage(roots)
    keys.update(
        _add_recorded_steps(
            replay,
            lineage,
            output=output,
            names=history.source_names(lineage),
            scripts=history.scripts,
            external_inputs=external_inputs,
            allow_unresolved_inputs=allow_unresolved_inputs,
        )
    )
    return keys[root]


def _add_recorded_steps(
    replay: ReplayGraph,
    lineage: tuple[DataRevision, ...],
    *,
    output: str | None,
    names: Mapping[str, str],
    scripts: Mapping[str, ToolProvenanceSpec] | None = None,
    watched_sources: Mapping[str, ToolProvenanceSpec] | None = None,
    external_inputs: Mapping[str, xr.DataArray] | None = None,
    allow_unresolved_inputs: bool = False,
) -> dict[str, str]:
    """Compile one ordered set of accepted revisions into a replay graph."""
    keys: dict[str, str] = {}
    prefix = f"recorded:{len(replay.nodes)}:"
    for row in lineage:
        revision = row.revision_id
        key = keys[revision] = prefix + revision
        producer = row.producer
        if isinstance(producer, Application):
            _add_application(replay, key, producer, final=revision == output, keys=keys)
        elif revision in names:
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
        elif isinstance(producer, FileLoad) and row.backing is not None:
            if replay.display:
                try:
                    row.backing.verify()
                except OSError:
                    # Only a caller with the original data may name this input.
                    replay.add_node(
                        key,
                        "external_input",
                        payload={"name": "checkpoint", "checkpoint": row},
                    )
                    continue
            _add_recorded_file(replay, key, producer, row.backing)
        elif watched_sources and revision in watched_sources:
            _add_watched_source(replay, key, watched_sources[revision])
        elif scripts and (script_source := scripts.get(revision)):
            keys[revision] = _compile_spec(
                replay,
                script_source,
                display=replay.display,
                trusted_user_code=replay.trusted_user_code,
                structured_file_replay=not replay.display,
                external_inputs=external_inputs,
                live_input_resolver=None,
                allow_unresolved_inputs=allow_unresolved_inputs,
                replay_inputs=_ReplayInputs(compiled=keys),
            )
        else:
            raise ReplayGraphError(
                f"Supply a notebook name for checkpointed revision {revision!r}."
            )
    return keys


def _emit_recorded_lineage(
    lineage: tuple[DataRevision, ...],
    *,
    output_name: str,
    source_names: Mapping[str, str] | None = None,
    scripts: Mapping[str, ToolProvenanceSpec] | None = None,
    watched_sources: Mapping[str, ToolProvenanceSpec] | None = None,
) -> str:
    """Emit the recorded inputs and parameters of a retained revision.

    Only the file version accepted by the calculation can supply its data.
    The caller can give a notebook name for an independent checkpoint.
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

    if revision_id in names:
        name = names[revision_id]
        return name if name == output_name else f"{output_name} = {name}"

    replay = ReplayGraph(display=True)
    keys = _add_recorded_steps(
        replay,
        lineage,
        output=revision_id,
        names=names,
        scripts=scripts,
        watched_sources=watched_sources,
    )
    replay.output_key = keys[revision_id]
    return emit_replay_code(
        replay,
        output_name=output_name,
        input_name_overrides={keys[key]: name for key, name in names.items()},
        include_framework_imports=True,
        publish_output=True,
        preserve_extension_versions=True,
    )
