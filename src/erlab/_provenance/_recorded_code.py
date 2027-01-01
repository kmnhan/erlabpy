"""Emit notebook code from the recorded edges of a data revision."""

from __future__ import annotations

import contextlib
import pathlib
import typing
import unicodedata

from erlab._provenance import Application, FileLoad, FileVersion
from erlab._provenance._files import (
    _deserialize_loader_kwargs,
    _registered_local_callable_loader,
    _resolve_load_func,
)
from erlab._provenance._model import FileLoadSource
from erlab._provenance._replay import (
    ReplayGraph,
    ReplayGraphError,
    _add_file_load_node,
    _compile_spec,
    _file_seed_code_parts,
    _ProgramBuilder,
    _ReplayInputs,
    _validate_external_input_name,
    emit_replay_code,
)
from erlab.utils.misc import _is_valid_identifier

if typing.TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping

    import xarray as xr

    from erlab._provenance import DataRevision, ProvenanceGraph
    from erlab._provenance._document import RecordedHistory
    from erlab._provenance._model import ToolProvenanceSpec
    from erlab._provenance._records import WatchedInput
    from erlab._provenance._replay import ReplayStore


def _add_recorded_file(
    graph: _ProgramBuilder, revision_id: str, row: DataRevision, backing: FileVersion
) -> None:
    call = row.file_call()
    load = typing.cast("FileLoad", row.producer)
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
            (loader, _deserialize_loader_kwargs(call.kwargs), call.selection),
            previous=call,
        )
        if resolved is not None:
            code = resolved.load_code(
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
    replay: _ProgramBuilder,
    key: str,
    producer: Application,
    *,
    final: bool,
    keys: Mapping[str, str],
) -> None:
    (_, primary), *operands = producer.operands
    primary = keys[primary]
    others = [(origin.slot, keys[parent]) for origin, parent in operands]
    if producer.is_source_view and not final:
        replay.add_node(key, "relay", parents=(primary,))
    else:
        # The code emitter takes both the receiver and its source context.
        replay.add_node(
            key,
            "operation",
            parents=(primary, primary, *(source for _, source in others)),
            payload={
                "operation": producer.operation,
                "input_bindings": tuple(others),
            },
        )


def _compile_recorded_history(
    replay: _ProgramBuilder,
    history: RecordedHistory,
    *,
    root: str | None = None,
    selected: Collection[str] | None = None,
    store: ReplayStore | None = None,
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
    names = history.source_names(lineage)
    watches = {}
    if store is not None:
        for key in tuple(names):
            if (watch := store.watched_input(key)) is not None:
                watches[key] = watch
                del names[key]
    keys.update(
        _add_recorded_steps(
            replay,
            lineage,
            output=output,
            names=names,
            watched_sources=watches,
            scripts=history.scripts,
            external_inputs=external_inputs,
            allow_unresolved_inputs=allow_unresolved_inputs,
        )
    )
    return keys[root]


def _add_recorded_steps(
    replay: _ProgramBuilder,
    lineage: tuple[DataRevision, ...],
    *,
    output: str | None,
    names: Mapping[str, str],
    input_names: dict[str, str] | None = None,
    selected: bool = False,
    scripts: Mapping[str, ToolProvenanceSpec] | None = None,
    watched_sources: Mapping[str, WatchedInput] | None = None,
    external_inputs: Mapping[str, xr.DataArray] | None = None,
    allow_unresolved_inputs: bool = False,
) -> dict[str, str]:
    """Compile one ordered set of accepted revisions into a replay graph."""
    keys: dict[str, str] = {}
    prefix = f"recorded:{replay.size}:"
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
                if input_names is not None:
                    input_names[key] = name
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
            _add_recorded_file(replay, key, row, row.backing)
        elif watched_sources and revision in watched_sources:
            replay.add_watch(key, revision, watched_sources[revision])
        elif scripts and (script_source := scripts.get(revision)):
            key = _compile_spec(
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
        if selected and (revision == output or row.image_cast is not None):
            # Paste publishes the selected result even when it originally
            # occurred inside a longer expression. Its input dtype can change.
            key = replay.add_image(key)
        elif row.image_cast and not isinstance(producer, FileLoad):
            from erlab._provenance._operations import Float64Operation

            key = replay.add_node(
                f"{key}:image",
                "operation",
                parents=(key, key),
                payload={"operation": Float64Operation(), "input_bindings": ()},
            )
        if row.computed and revision not in names:
            key = replay.add_compute(key)
        keys[revision] = key
    return keys


def _input_name(
    graph: ProvenanceGraph,
    row: DataRevision,
    reserved: set[str],
    ask: Callable[[str, set[str]], str | None],
) -> str | None:
    """Offer a changed file as a notebook input only if a checkpoint survives."""
    key = row.revision_id
    if row.backing is not None and not (
        graph.has_revision(key)
        and graph.revision(key).backing == row.backing
        and graph.has_independent_checkpoint(key)
    ):
        raise OSError(
            f"Input {row.backing.path!r} has changed or is unavailable. "
            "Restore the original file, or reload its source from disk "
            "and update this result."
        )
    return ask(key, reserved)


def recorded_code(
    graph: ProvenanceGraph,
    uid: str,
    output_name: str,
    ask: Callable[[str, set[str]], str | None],
) -> str | None:
    """Bind the recorded sources before emitting a single retained calculation."""
    store = graph.checkpoints
    if store is None:
        raise ReplayGraphError("The recorded inputs are no longer available.")
    key = graph.current_revision(uid)
    with graph.retain(key):
        history = store.recorded_history({key: output_name})
        lineage = history.lineage()
        names = {}
        watched_sources = {}
        reserved = {output_name, "era", "xr", "np"}
        for revision in lineage:
            if isinstance(revision.producer, Application):
                continue
            if isinstance(revision.producer, FileLoad) and revision.backing:
                with contextlib.suppress(OSError):
                    revision.backing.verify()
                    continue
            if revision.producer is None:
                watched = store.watched_input(revision.revision_id)
                if watched is not None and watched.variable not in reserved:
                    watched_sources[revision.revision_id] = watched
                    reserved.add(watched.variable)
                    continue
                if history.has_recorded_script_inputs(revision.revision_id):
                    continue
            checkpoint_name = _input_name(graph, revision, reserved, ask)
            if checkpoint_name is None:
                return None
            names[revision.revision_id] = checkpoint_name
            reserved.add(checkpoint_name)
        # A prompt for another input can process a watch update.
        if names and any(
            store.watched_input(revision_id) != binding
            for revision_id, binding in watched_sources.items()
        ):
            raise ReplayGraphError(
                "The watched data changed. Copy Full Code again to select "
                "the recorded input."
            )
        return _emit_recorded_lineage(
            lineage,
            output_name=output_name,
            source_names=names,
            scripts=history.scripts,
            watched_sources=watched_sources,
        )


def exported_program_code(
    graph: ProvenanceGraph,
    program: ReplayGraph,
    output_name: str,
    ask: Callable[[str, set[str]], str | None],
    source: Callable[[], tuple[str, str | None] | None],
) -> str | None:
    """Resolve the external inputs of an authored program or explicit tool export."""
    keys = program.required_input_keys("data")
    if len(keys) > 1:
        raise ReplayGraphError("The program requires more than one external array.")
    names: dict[str, str] = {}
    load_code = None
    if keys:
        if (selected := source()) is None:
            return None
        names[keys[0]], load_code = selected
    reserved = {
        output_name,
        "era",
        "xr",
        "np",
        *program.reserved_names,
        *names.values(),
    }
    for step in program.nodes:
        if (row := step.payload.get("checkpoint")) is None:
            continue
        name = _input_name(graph, row, reserved, ask)
        if name is None:
            return None
        names[step.key] = name
        reserved.add(name)
    code = emit_replay_code(
        program, output_name=output_name, input_name_overrides=names
    )
    return "\n\n".join(part for part in (load_code, code) if part)


def _emit_recorded_lineage(
    lineage: tuple[DataRevision, ...],
    *,
    output_name: str,
    source_names: Mapping[str, str] | None = None,
    scripts: Mapping[str, ToolProvenanceSpec] | None = None,
    watched_sources: Mapping[str, WatchedInput] | None = None,
    selected: bool = False,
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

    replay = ReplayGraph(display=True)
    input_names: dict[str, str] = {}
    keys = _add_recorded_steps(
        replay,
        lineage,
        output=revision_id,
        names=names,
        input_names=input_names,
        selected=selected,
        scripts=scripts,
        watched_sources=watched_sources,
    )
    replay.output_key = keys[revision_id]
    if replay.output_key in input_names:
        name = input_names[replay.output_key]
        return name if name == output_name else f"{output_name} = {name}"
    return emit_replay_code(
        replay,
        output_name=output_name,
        input_name_overrides=input_names,
        include_framework_imports=not selected
        or sum(isinstance(row.producer, Application) for row in lineage) > 1,
        publish_output=True,
        preserve_extension_versions=True,
    )
