"""Inventory executable document content at provenance replay boundaries.

Code-generation hints, including implicit imports, do not affect this inventory.
"""

from __future__ import annotations

import base64
import functools
import itertools
import json
import typing
import uuid
from collections.abc import Mapping

from erlab._code_trust import create_entry, execution_capability_allows
from erlab._provenance._code import _FIT_DATASET_MARKER
from erlab._provenance._fit_code_trust import (
    lmfit_model_default_parameter_expressions,
    lmfit_parameter_expression_entries,
    lmfit_result_code_entry,
)
from erlab._provenance._model import (
    ToolProvenanceSpec,
    _direct_replay_source_name,
    parse_tool_provenance_spec,
)

if typing.TYPE_CHECKING:
    from collections.abc import Callable

    from erlab._provenance._document import _ToolOperand
    from erlab._provenance._model import ScriptInput, ToolProvenanceOperation
    from erlab._provenance._records import ToolInput
    from erlab._provenance._replay import LiveInputResolver, ReplayStore


def _model_fit_parameter_expressions(
    operation: typing.Any,
) -> tuple[tuple[str, str], ...]:
    parameters = getattr(operation, "parameters", None)
    if not isinstance(parameters, Mapping):
        return ()
    return tuple(
        (name, expression)
        for name, parameter in parameters.items()
        if isinstance(name, str)
        and isinstance(expression := getattr(parameter, "expr", None), str)
        and expression.strip()
    )


def _opaque_fit_dataset_payload(operation: typing.Any) -> bytes | None:
    edge_fit = getattr(operation, "edge_fit", None)
    if not isinstance(edge_fit, Mapping) or _FIT_DATASET_MARKER not in edge_fit:
        return None
    encoded = edge_fit[_FIT_DATASET_MARKER]
    if isinstance(encoded, str):
        try:
            return base64.b64decode(encoded.encode("ascii"), validate=True)
        except (UnicodeEncodeError, ValueError):
            pass
    return json.dumps(
        encoded,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()


def _row_entries(operation, location_prefix):
    return tuple(
        entry
        for row in operation.rows
        for entry in row.code_entries(f"{location_prefix}/rows/{row.index}")
    )


def _edge_entries(operation, location_prefix):
    payload = _opaque_fit_dataset_payload(operation)
    if payload is None:
        return ()
    entry = lmfit_result_code_entry(
        payload,
        feature="erlab.provenance.lmfit-result",
        location=f"{location_prefix}/edge-fit",
    )
    return () if entry is None else (entry,)


def _model_entries(operation, location_prefix):
    expressions = _model_fit_parameter_expressions(operation)
    return lmfit_parameter_expression_entries(
        expressions,
        feature="erlab.provenance.model-fit-parameter-expression",
        location_prefix=f"{location_prefix}/parameters",
        safe_expressions=(
            lmfit_model_default_parameter_expressions(operation._model())
            if expressions
            else None
        ),
    )


def _python_entries(operation, location_prefix):
    codes = (operation.code, *(code for _, _, code in operation.continuation))
    return tuple(
        create_entry(
            feature="erlab.provenance.script-code",
            location=location_prefix if not index else f"{location_prefix}/{index}",
            code=code,
            context={
                "binding_names": ["data", *operation.slots],
                "active_name": "result",
            },
        )
        for index, code in enumerate(codes)
        if code
    )


_CODE_INSPECTORS = {
    "python": _python_entries,
    "fit_rows": _row_entries,
    "correct_with_edge": _edge_entries,
    "model_fit": _model_entries,
}


def can_store_code(operation: ToolProvenanceOperation) -> bool:
    """Use the same operations for assigning owners and inspecting code."""
    return getattr(operation, "op", None) in _CODE_INSPECTORS


def code_owner_id(
    operation: ToolProvenanceOperation, owner: str | None = None
) -> str | None:
    """Allocate an owner only for calculations that can contain user code."""
    if can_store_code(operation):
        return owner or uuid.uuid4().hex
    return None


def code_location(owner: str) -> str:
    return f"operation-graph/calculations/{owner}"


def provenance_operation_code_trust_entries(
    operation: typing.Any,
    *,
    location_prefix: str = "operation",
):
    """Return the executable content stored by one operation."""
    inspect = _CODE_INSPECTORS.get(getattr(operation, "op", ""))
    return () if inspect is None else inspect(operation, location_prefix)


def program_location(owner: str) -> str:
    """Identify a stored program independently of the window that runs it."""
    return f"revisions/{owner}/provenance"


def calculation_code_trust_entries(
    operation: ToolProvenanceOperation, owner: str | None
):
    """Inspect the calculation under its saved owner in every execution path."""
    if owner is None:
        return ()
    return provenance_operation_code_trust_entries(
        operation, location_prefix=code_location(owner)
    )


def selection_code_trust_entries(item: ToolInput | _ToolOperand):
    """Use the same calculation owners before and after a tool has a result."""
    return tuple(
        entry
        for step, owner in zip(item.selection, item.code_owners, strict=True)
        for entry in calculation_code_trust_entries(step, owner)
    )


def provenance_operation_requires_code_trust(operation: typing.Any) -> bool:
    """Return whether one operation can execute user code."""
    return bool(provenance_operation_code_trust_entries(operation))


def provenance_code_payload_normalizer(
    *, authorization: object | None
) -> Callable[[typing.Any], typing.Any]:
    """Normalize approved fit metadata with one cache for all document owners."""
    if authorization is None:
        return lambda value: value
    import numpy as np

    from erlab.analysis.fit import _serialization as fit_serialization

    @functools.cache
    def normalize_fit(encoded: str) -> str:
        blob = base64.b64decode(encoded.encode("ascii"), validate=True)
        entry = lmfit_result_code_entry(
            blob,
            feature="erlab.provenance.lmfit-result",
            location="fit-result",
        )
        if entry is None or not execution_capability_allows(authorization, (entry,)):
            return encoded
        original = np.frombuffer(blob, dtype=np.uint8)
        try:
            normalized = fit_serialization.normalize_dataset(original)
        except (OSError, ValueError, TypeError, KeyError):
            # Opaque content can be approved and retained without being replayable.
            return encoded
        return (
            encoded
            if np.array_equal(original, normalized)
            else base64.b64encode(normalized.tobytes()).decode("ascii")
        )

    def normalize(item: typing.Any) -> typing.Any:
        if isinstance(item, dict):
            return {
                key: normalize_fit(part)
                if key == _FIT_DATASET_MARKER
                else normalize(part)
                for key, part in item.items()
            }
        if isinstance(item, list):
            return [normalize(part) for part in item]
        return item

    return normalize


def provenance_spec_normalizer(
    *, authorization: object | None
) -> Callable[[ToolProvenanceSpec], ToolProvenanceSpec]:
    """Normalize approved fit metadata in typed provenance values."""
    normalize_payload = provenance_code_payload_normalizer(authorization=authorization)

    def normalize(spec: ToolProvenanceSpec) -> ToolProvenanceSpec:
        encoded = spec.model_dump(mode="json")
        normalized = normalize_payload(encoded)
        return (
            spec
            if normalized == encoded
            else typing.cast(
                "ToolProvenanceSpec", parse_tool_provenance_spec(normalized)
            )
        )

    return normalize


def remap_script_input_provenance(
    script_input: ScriptInput,
    remap: Callable[[ToolProvenanceSpec], ToolProvenanceSpec],
    *,
    revision_ids: Mapping[str, str] | None = None,
    retire_changed_revisions: bool = False,
) -> ScriptInput:
    """Remap one input and optionally retire changed captures outside a store."""
    updates: dict[str, typing.Any] = {}
    for name, spec in (
        ("source_spec", script_input.parsed_source_spec()),
        ("provenance_spec", script_input.parsed_provenance_spec()),
    ):
        remapped = None if spec is None else remap(spec)
        if remapped != spec:
            updates[name] = (
                None if remapped is None else remapped.model_dump(mode="json")
            )
    if revision_ids is not None:
        for name in ("revision_id", "resolved_revision_id"):
            current = getattr(script_input, name)
            if (
                current is not None
                and current in revision_ids
                and revision_ids[current] != current
            ):
                updates[name] = revision_ids[current]
    if retire_changed_revisions:
        changed = {"source_spec", "provenance_spec"} & updates.keys()
        for name, required in (
            ("revision_id", "provenance_spec" in changed),
            ("resolved_revision_id", bool(changed)),
        ):
            current = getattr(script_input, name)
            if (
                required
                and current is not None
                and (revision_ids is None or current not in revision_ids)
            ):
                updates[name] = None
    return script_input.model_copy(update=updates) if updates else script_input


def provenance_replay_node_code_trust_entries(
    node: typing.Any,
    *,
    location_prefix: str,
):
    """Return entries attached to one executable replay node."""
    if node.kind == "operation":
        return provenance_operation_code_trust_entries(
            node.payload["operation"],
            location_prefix=location_prefix,
        )
    if node.kind != "script":
        return ()
    context = {
        "active_name": node.payload.get("active_name"),
        "binding_names": sorted(
            {name for name, _key in node.payload.get("bindings", ())}
        ),
    }
    return tuple(
        create_entry(
            feature="erlab.provenance.script-code",
            location=f"{location_prefix}/{index}",
            code=code,
            context=context,
        )
        for index, code in enumerate(node.payload.get("document_codes", ()))
        if isinstance(code, str) and code.strip()
    )


def provenance_replay_graph_code_trust_entries(
    graph: typing.Any,
    *,
    location_prefix: str,
    include_inputs: bool | Callable[[ScriptInput], bool] = True,
):
    """Return entries attached to all executable nodes in a replay graph."""
    inherited_keys: set[str] = set()
    if include_inputs is not True:
        nodes_by_key = {node.key: node for node in graph.nodes}
        pending = [
            boundary.output_key
            for boundary in graph.input_boundaries
            if not callable(include_inputs) or not include_inputs(boundary.original)
        ]
        while pending:
            key = pending.pop()
            if key not in inherited_keys:
                inherited_keys.add(key)
                pending.extend(nodes_by_key[key].parents)
    # A dtype conversion at an image boundary has no position in the signed
    # program. Adding one must not renumber the code of a later calculation.
    recorded = (node for node in graph.nodes if node.kind != "image")
    return tuple(
        entry
        for index, node in enumerate(recorded)
        if node.key not in inherited_keys
        for entry in provenance_replay_node_code_trust_entries(
            node,
            location_prefix=f"{location_prefix}/nodes/{index}",
        )
    )


def _stored_spec_code_trust_entries(
    spec: typing.Any,
    *,
    location_prefix: str,
    include_inputs: bool | Callable[[ScriptInput], bool] = True,
    input_store: ReplayStore | None = None,
    visited_revisions: set[str] | None = None,
):
    """Conservatively inventory stored code when a graph cannot compile."""
    parsed = parse_tool_provenance_spec(spec)
    if parsed is None:
        return ()
    context = {
        "active_name": parsed.active_name if parsed.kind == "script" else "derived",
        "binding_names": (
            sorted({item.name for item in parsed.replay_inputs})
            if parsed.kind == "script"
            else ["data", "derived", "parent_data"]
        ),
    }
    entries = []
    if parsed.kind == "script" and parsed.seed_code and parsed.seed_code.strip():
        entries.append(
            create_entry(
                feature="erlab.provenance.script-code",
                location=f"{location_prefix}/seed",
                code=parsed.seed_code,
                context=context,
            )
        )
    for index, operation in enumerate(parsed.operations):
        operation_location = f"{location_prefix}/operations/{index}"
        entries.extend(
            provenance_operation_code_trust_entries(
                operation,
                location_prefix=operation_location,
            )
        )
        code = getattr(operation, "code", None)
        if (
            getattr(operation, "op", None) == "script_code"
            and bool(getattr(operation, "copyable", False))
            and isinstance(code, str)
            and code.strip()
        ):
            entries.append(
                create_entry(
                    feature="erlab.provenance.script-code",
                    location=operation_location,
                    code=code,
                    context=context,
                )
            )
    if visited_revisions is None:
        visited_revisions = set()
    for index, script_input in enumerate(parsed.replay_inputs):
        if not (
            include_inputs(script_input) if callable(include_inputs) else include_inputs
        ):
            continue
        revision = script_input.producer_revision_id
        if revision is None or revision not in visited_revisions:
            if revision is not None:
                visited_revisions.add(revision)
            producer = (
                script_input.parsed_provenance_spec()
                if input_store is None
                else input_store.input_producer(script_input)
            )
            entries.extend(
                _stored_spec_code_trust_entries(
                    producer,
                    location_prefix=f"{location_prefix}/inputs/{index}:{script_input.name}",
                    include_inputs=include_inputs,
                    input_store=input_store,
                    visited_revisions=visited_revisions,
                )
            )
        entries.extend(
            _stored_spec_code_trust_entries(
                script_input.parsed_source_spec(),
                location_prefix=(
                    f"{location_prefix}/inputs/{index}:{script_input.name}/source"
                ),
                include_inputs=include_inputs,
                input_store=input_store,
                visited_revisions=visited_revisions,
            )
        )
    return tuple(entries)


def script_replay_source_input_names(spec: typing.Any) -> tuple[str, ...]:
    """Return the smallest live-source namespace that makes a script replayable."""
    from erlab._provenance._replay import ReplayGraphError, compile_replay_graph

    parsed = parse_tool_provenance_spec(spec)
    if parsed is None or parsed.kind != "script" or parsed.replay_inputs:
        return ()

    candidates = ["data", "derived", "parent_data"]
    source_name = _direct_replay_source_name(parsed)
    if source_name is not None and source_name not in candidates:
        candidates.insert(0, source_name)
    for count in range(len(candidates) + 1):
        for names in itertools.combinations(candidates, count):
            external_inputs = {name: typing.cast("typing.Any", None) for name in names}
            try:
                compile_replay_graph(
                    parsed,
                    trusted_user_code=True,
                    structured_file_replay=True,
                    external_inputs=external_inputs or None,
                )
            except (ReplayGraphError, TypeError, ValueError):
                continue
            return names
    return ()


def provenance_code_trust_entries(
    spec: typing.Any,
    *,
    location_prefix: str,
    external_input_names: set[str] | None = None,
    live_input_resolver: LiveInputResolver | None = None,
    input_store: ReplayStore | None = None,
    include_inputs: bool | Callable[[ScriptInput], bool] = True,
):
    """Return stored code that can reach a provenance execution boundary."""
    from erlab._provenance._replay import ReplayGraphError, compile_replay_graph

    parsed = parse_tool_provenance_spec(spec)
    if parsed is None:
        return ()
    if (
        parsed.kind == "file"
        and not parsed.steps
        and not parsed.replay_inputs
        and parsed._recording is None
    ):
        # A bare file load has no script or operation boundary. Its loader
        # metadata is never an executable Python contribution.
        return ()
    if external_input_names is None:
        external_input_names = set(script_replay_source_input_names(parsed))
    external_inputs = {
        name: typing.cast("typing.Any", None) for name in external_input_names or ()
    }
    try:
        graph = compile_replay_graph(
            parsed,
            trusted_user_code=True,
            structured_file_replay=True,
            external_inputs=external_inputs or None,
            live_input_resolver=live_input_resolver,
            input_store=input_store,
            allow_unresolved_inputs=True,
        )
    except (ReplayGraphError, TypeError, ValueError):
        return _stored_spec_code_trust_entries(
            parsed,
            location_prefix=location_prefix,
            include_inputs=include_inputs,
            input_store=input_store,
        )
    return provenance_replay_graph_code_trust_entries(
        graph,
        location_prefix=location_prefix,
        include_inputs=include_inputs,
    )


def provenance_requires_code_trust(
    spec: typing.Any,
    *,
    external_input_names: set[str] | None = None,
) -> bool:
    """Return whether provenance contains code at a replay boundary."""
    return bool(
        provenance_code_trust_entries(
            spec,
            location_prefix="provenance",
            external_input_names=external_input_names,
        )
    )
