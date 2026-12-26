"""Workspace adapter for durable executable-code trust."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import pathlib
import typing
from collections.abc import Mapping

import erlab
import erlab.interactive.imagetool.manager._workspace._arrays as workspace_arrays
import erlab.interactive.imagetool.manager._workspace._format as workspace_format
import erlab.interactive.imagetool.manager._workspace._revisions as workspace_revisions
from erlab._code_trust import CodeTrustReason
from erlab._provenance import Application
from erlab._provenance._document import GraphDocument
from erlab._provenance._model import (
    ToolProvenanceOperation,
    ToolProvenanceSpec,
    parse_tool_provenance_spec,
)
from erlab._provenance._trust import (
    code_location,
    provenance_code_trust_entries,
    provenance_operation_code_trust_entries,
)
from erlab.interactive import _persistence_constants
from erlab.interactive._code_trust import (
    create_manifest,
    document_path_is_trusted,
    issue_complete_execution_capability,
    relocate_manifest_entries,
)
from erlab.interactive._code_trust._api import _document_trust
from erlab.interactive._code_trust._application import (
    load_document_trust,
    load_imported_document_trust,
)
from erlab.interactive._code_trust._payloads import store_code_payload_entries
from erlab.interactive._saved_tools import resolve_saved_tool_class

if typing.TYPE_CHECKING:
    import os
    from collections.abc import Callable, Iterable, Iterator

    from erlab._code_trust import CodeTrustEntry, CodeTrustManifest
    from erlab._provenance._model import ScriptInput
    from erlab.interactive._code_trust._api import _DocumentTrust
    from erlab.interactive.imagetool.manager._mainwindow import ImageToolManager
    from erlab.interactive.imagetool.manager._revisions import _ProvenanceRevisionStore
    from erlab.interactive.utils import ToolWindow

    _Program = ToolProvenanceSpec | Mapping[str, typing.Any] | None

WORKSPACE_CODE_TRUST_DOMAIN = "erlab.workspace"
WORKSPACE_CODE_TRUST_POLICY_VERSION = 8
_MANIFEST_ID = (WORKSPACE_CODE_TRUST_DOMAIN, WORKSPACE_CODE_TRUST_POLICY_VERSION)


_PROVENANCE_ATTRS = (
    _persistence_constants.MANAGER_PROVENANCE_SPEC_ATTR,
    _persistence_constants.ITOOL_PROVENANCE_SPEC_ATTR,
)
_SOURCE_ATTRS = {
    _persistence_constants.MANAGER_LIVE_SOURCE_SPEC_ATTR: "source",
    _persistence_constants.TOOL_SOURCE_SPEC_ATTR: "tool-source",
}
_ALL_SOURCE_ATTRS = tuple(_SOURCE_ATTRS.items())
_CODE_TRUST_ATTRS = frozenset(
    (
        *_PROVENANCE_ATTRS,
        *_SOURCE_ATTRS,
        _persistence_constants.CODE_PAYLOAD_ENTRIES_ATTR,
        "tool_cls_qualname",
        "tool_state",
        _persistence_constants.TOOL_SCRIPT_INPUTS_ATTR,
        _persistence_constants.TOOL_PRIMARY_INPUT_ATTR,
        _persistence_constants.TOOL_DATA_REFERENCES_ATTR,
    )
)


def workspace_path_is_trusted(path: str | os.PathLike[str]) -> bool:
    """Return whether an ``.itws`` path matches the user trusted-folder policy."""
    document = pathlib.Path(path)
    if document.suffix.lower() != ".itws":
        return False
    security = erlab.interactive.options.model.security
    return document_path_is_trusted(
        WORKSPACE_CODE_TRUST_DOMAIN,
        document,
        (
            (WORKSPACE_CODE_TRUST_DOMAIN, folder)
            for folder in security.trusted_workspace_folders
        ),
    )


def _decoded_json_mapping(value: typing.Any) -> Mapping[str, typing.Any] | None:
    if not isinstance(value, str):
        return None
    try:
        payload = json.loads(value)
    except ValueError:
        return None
    return payload if isinstance(payload, dict) else None


def _entry_attrs(entry: Mapping[str, typing.Any]) -> dict[str, typing.Any]:
    payload = entry.get("payload_attrs")
    if isinstance(payload, dict):
        return {key: payload[key] for key in _CODE_TRUST_ATTRS if key in payload}
    if not isinstance(payload, list):
        raise TypeError("Workspace node manifest must contain payload attributes")
    attrs: dict[str, typing.Any] = {}
    for item in payload:
        if not isinstance(item, list) or len(item) != 2:
            raise TypeError("Workspace manifest attribute entry is invalid")
        encoded_key, encoded_value = item
        if not isinstance(encoded_key, Mapping) or encoded_key.get("kind") != "str":
            continue
        key = encoded_key.get("value")
        if key not in _CODE_TRUST_ATTRS:
            continue
        if (
            not isinstance(encoded_value, Mapping)
            or encoded_value.get("kind") != "str"
            or not isinstance(encoded_value.get("value"), str)
        ):
            raise TypeError(f"Workspace code trust attribute {key!r} must be a string")
        attrs[typing.cast("str", key)] = encoded_value["value"]
    return attrs


def _tool_code_trust_from_attrs(
    attrs: Mapping[str, typing.Any],
    *,
    graph_inputs: bool = False,
):
    identifier = attrs.get("tool_cls_qualname")
    if identifier is None:
        return None
    if not isinstance(identifier, str):
        raise TypeError("Workspace tool class identifier must be a string")
    tool_state = attrs.get("tool_state")
    if not isinstance(tool_state, str):
        raise TypeError("Workspace tool state must be JSON text")
    try:
        tool_cls = typing.cast("type[ToolWindow]", resolve_saved_tool_class(identifier))
        status = tool_cls.StateModel.model_validate_json(tool_state)
        manifest_attrs = dict(attrs)
        manifest_attrs.pop(_persistence_constants.TOOL_SOURCE_SPEC_ATTR, None)
        return tool_cls._code_trust_manifest_from_saved_metadata(
            status, manifest_attrs, graph_inputs=graph_inputs
        )
    except Exception as exc:
        raise TypeError("Workspace tool trust metadata could not be inspected") from exc


class _InspectedProgram(typing.NamedTuple):
    saved: bytes | None
    parsed: bytes
    entries: tuple[CodeTrustEntry, ...]


ProvenanceInspections = dict[str, _InspectedProgram]


class _CodeInventory:
    """Reuse inspected programs for one document. Never cache an approval."""

    def __init__(self, previous: ProvenanceInspections | None = None) -> None:
        self._previous = previous
        self._current: ProvenanceInspections = {}
        self.programs: list[tuple[str, _Program | ToolProvenanceOperation]] = []

    def _remember(
        self, location: str, inspection: _InspectedProgram
    ) -> tuple[CodeTrustEntry, ...]:
        self._current[location] = inspection
        # Each new entry validates and copies its own nested JSON context.
        return tuple(dataclasses.replace(entry) for entry in inspection.entries)

    def inspect(
        self, program: _Program | ToolProvenanceOperation, location: str
    ) -> tuple[CodeTrustEntry, ...]:
        if program is None:
            return ()
        inspector = (
            provenance_operation_code_trust_entries
            if isinstance(program, ToolProvenanceOperation)
            else provenance_code_trust_entries
        )
        if self._previous is None:
            return inspector(program, location_prefix=location)
        previous = self._previous.get(location)
        # Preserve mapping order. It determines the signed order of fit
        # expressions, including those inside a nested recorded history.
        saved = None
        if isinstance(program, Mapping):
            saved = hashlib.sha256(json.dumps(program).encode()).digest()
            if previous is not None and saved == previous.saved:
                return self._remember(location, previous)

        # A released program can normalize on load. Only the typed result can
        # match a live program. Include all nested scripts and bindings.
        spec = (
            program
            if isinstance(program, ToolProvenanceOperation)
            else parse_tool_provenance_spec(program)
        )
        if spec is None:
            return ()
        parsed = hashlib.sha256(spec.model_dump_json().encode()).digest()
        if previous is not None and parsed == previous.parsed:
            entries = previous.entries
            if saved is None:
                saved = previous.saved
        else:
            entries = inspector(spec, location_prefix=location)
        return self._remember(location, _InspectedProgram(saved, parsed, entries))

    def manifest(self, entries: Iterable[CodeTrustEntry]):
        manifest = create_manifest(*_MANIFEST_ID, entries)
        if self._previous is not None:
            # Evict removed programs only after a complete inventory succeeds.
            self._previous.clear()
            self._previous.update(self._current)
        return manifest


def _node_code_trust_entries(
    inventory: _CodeInventory,
    path: str,
    attrs: Mapping[str, typing.Any],
    tool_manifest,
    *,
    document: GraphDocument | None,
    uid: str | None,
    provenance_specs=(),
    source_specs=(),
    saved_provenance_attrs=_PROVENANCE_ATTRS,
    saved_source_attrs=_ALL_SOURCE_ATTRS,
):
    """Return deduplicated provenance and relocated tool entries for one node."""
    entries = []
    entry_identities: set[bytes] = set()
    # A released ImageTool can repeat the same JSON in both history attributes.
    saved_programs = dict.fromkeys(
        value
        for attr in saved_provenance_attrs
        if isinstance(value := attrs.get(attr), str)
    )
    specs = [*provenance_specs, *map(_decoded_json_mapping, saved_programs)]
    if document is not None and uid is not None and uid in document.entries:
        revision = document.revisions[document.entries[uid].source]
        if revision.calculation is None:
            # A program can be both displayed and retained by a subsequent step.
            # Inspect both representations under the same owner.
            inventory.programs.extend(
                (_revision_location(revision.producer_id), spec) for spec in specs
            )
            specs = []
    located_specs = [
        *((f"{path}/provenance", spec) for spec in specs),
        *source_specs,
    ]
    located_specs.extend(
        (
            f"{path}/{segment}/provenance",
            _decoded_json_mapping(attrs.get(attr)),
        )
        for attr, segment in saved_source_attrs
    )
    for location, provenance_spec in located_specs:
        for entry in inventory.inspect(provenance_spec, location):
            identity = entry.document_identity()
            if identity in entry_identities:
                continue
            entry_identities.add(identity)
            entries.append(entry)
    if tool_manifest is not None:
        entries.extend(relocate_manifest_entries(tool_manifest, location_prefix=path))
    return entries


def node_location(uid: str) -> str:
    return f"nodes/{uid}"


def _revision_location(revision_id: str) -> str:
    return f"revisions/{revision_id}/provenance"


def displayed_program(manager: ImageToolManager, uid: str) -> str | None:
    """Get the owner of a recorded program while its result is displayed."""
    graph = manager._operations.graph
    if uid in graph:
        source = graph.source_revision(uid)
        if not graph.has_producer(source):
            return graph.producer_id(source)
    return None


def provenance_location(manager: ImageToolManager, uid: str) -> str:
    program = displayed_program(manager, uid)
    return (
        _revision_location(program)
        if program is not None
        else f"{node_location(uid)}/provenance"
    )


def locate_replay_code_entries(
    store: _ProvenanceRevisionStore,
    spec: ToolProvenanceSpec,
    entries: Iterable[CodeTrustEntry],
    *,
    location_prefix: str,
    skip_producer: Callable[[ScriptInput], bool] | None = None,
) -> tuple[CodeTrustEntry, ...]:
    """Match executed code to the signed locations of its recorded producers."""
    requested = {entry.execution_identity() for entry in entries}
    if not requested:
        return ()
    programs = []
    calculations = []
    for revision, step in store.walk_history(spec, skip_producer=skip_producer):
        if revision is None:
            continue
        if isinstance(step, ToolProvenanceSpec):
            programs.append((store.program_owner(revision), step))
        elif isinstance(step, Application) and step.code_owner is not None:
            calculations.append((step.code_owner, step.operation))

    return tuple(
        entry
        for entry in (
            *provenance_code_trust_entries(spec, location_prefix=location_prefix),
            *_history_code_trust_entries(_CodeInventory(), programs, calculations),
        )
        if entry.execution_identity() in requested
    )


def _saved_revision_specs(
    workspace_manifest: Mapping[str, typing.Any],
) -> Iterator[tuple[str, _Program]]:
    for entry in workspace_manifest.get("provenance_revisions", ()):
        if not isinstance(entry, Mapping):
            raise TypeError("Workspace provenance revision must be an object")
        revision_id = entry.get("revision_id")
        if not isinstance(revision_id, str) or not revision_id:
            raise ValueError("Workspace provenance revision has no ID")
        yield entry.get("program_id", revision_id), entry.get("provenance_spec")


def _history_code_trust_entries(
    inventory: _CodeInventory,
    revisions: Iterable[tuple[str, _Program]],
    calculations: Iterable[tuple[str, ToolProvenanceOperation]],
    document: GraphDocument | None = None,
) -> Iterator[CodeTrustEntry]:
    """Keep the same signed owners and order on save, review and reopen."""
    owned: list[tuple[str, _Program | ToolProvenanceOperation]] = [
        *inventory.programs,
        *((code_location(owner), operation) for owner, operation in calculations),
    ]
    for revision_id, spec in revisions:
        if spec is None:
            continue
        if document is None:
            yield from inventory.inspect(spec, _revision_location(revision_id))
        else:
            revision = document.revisions.get(revision_id)
            owner = revision_id if revision is None else revision.producer_id
            owned.append((_revision_location(owner), spec))
    # A stale window can still retain another revision of the same program.
    # Sign each owner's code once, in a stable order, without merging copies.
    seen: set[bytes] = set()
    for location, program in sorted(owned, key=lambda item: item[0]):
        for entry in inventory.inspect(program, location):
            identity = entry.document_identity()
            if identity not in seen:
                seen.add(identity)
                yield entry


def workspace_code_trust_manifest(
    workspace_manifest: Mapping[str, typing.Any],
    *,
    selected_paths: set[str] | None = None,
    inspections: ProvenanceInspections | None = None,
):
    """Build the signed executable manifest from workspace metadata only."""
    inventory = _CodeInventory(inspections)
    entries = []
    document = workspace_format._workspace_operation_graph(workspace_manifest)
    for node_entry in workspace_format._iter_workspace_manifest_node_entries(
        workspace_manifest
    ):
        path = node_entry.get("path")
        if not isinstance(path, str) or (
            selected_paths is not None and path not in selected_paths
        ):
            continue
        attrs = _entry_attrs(node_entry)
        is_imagetool = (
            node_entry.get("kind") == "imagetool" and "tool_cls_qualname" not in attrs
        )
        if not is_imagetool:
            attrs.pop(_persistence_constants.MANAGER_PROVENANCE_SPEC_ATTR, None)
        uid = node_entry.get("uid")
        entry = (
            document.entries.get(uid)
            if document is not None and isinstance(uid, str)
            else None
        )
        tool_manifest = _tool_code_trust_from_attrs(
            attrs, graph_inputs=entry is not None and bool(entry.tracked_inputs)
        )
        entries += _node_code_trust_entries(
            inventory,
            node_location(uid) if uid is not None else path,
            attrs,
            tool_manifest,
            document=document,
            uid=uid,
            saved_provenance_attrs=(
                _PROVENANCE_ATTRS
                if is_imagetool
                else (_persistence_constants.ITOOL_PROVENANCE_SPEC_ATTR,)
            ),
        )
    entries.extend(
        _history_code_trust_entries(
            inventory,
            _saved_revision_specs(workspace_manifest),
            () if document is None else document.code_operations(),
            document,
        )
    )
    return inventory.manifest(entries)


def load_workspace_code_trust(
    workspace: Mapping[str, typing.Any],
    selected: CodeTrustManifest,
    complete: CodeTrustManifest | None,
) -> _DocumentTrust:
    """Verify the saved addresses before using stable window IDs in memory."""
    if int(workspace.get("schema_version", 1)) >= 8:
        return (
            load_document_trust(selected)
            if complete is None
            else load_imported_document_trust(complete, selected)
        )

    # The released format signed storage paths. Substitute only the prefix
    # of each window in that file. Keep entry order, context and code intact.
    paths = {
        node["uid"]: node["path"]
        for node in workspace_format._iter_workspace_manifest_node_entries(workspace)
        if "uid" in node and "path" in node
    }

    def saved(manifest: CodeTrustManifest) -> CodeTrustManifest:
        entries = []
        for entry in manifest.entries:
            match entry.location.split("/", 2):
                case ["nodes", uid, suffix] if uid in paths:
                    entry = dataclasses.replace(
                        entry, location=f"{paths[uid]}/{suffix}"
                    )
            entries.append(entry)
        return dataclasses.replace(manifest, entries=tuple(entries))

    trust = (
        load_document_trust(saved(selected))
        if complete is None
        else load_imported_document_trust(saved(complete), saved(selected))
    )
    return _document_trust(trust.reason, selected)


def current_workspace_code_trust_manifest(
    manager: ImageToolManager,
):
    """Build a review manifest from current metadata without reading data arrays."""
    inventory = _CodeInventory(manager._workspace_controller._provenance_inspections)
    entries = []
    saving = manager._workspace_controller.saving
    graph = manager._operations.graph
    document = GraphDocument.capture(graph)
    for uid in saving._workspace_node_uids():
        node = manager._tool_graph.nodes[uid]
        path = node_location(uid)
        tool = node.tool_window
        # A proposed entry can already have graph inputs while the editor
        # still belongs to its standalone document.
        tool_manifest = None
        if tool is not None:
            tool_manifest = tool._current_code_trust_manifest(
                inputs=() if graph.owns_inputs(uid) else None
            )
        attrs = node.pending_workspace_payload_attrs or {}
        if tool is None and not node.is_imagetool:
            tool_manifest = _tool_code_trust_from_attrs(
                attrs, graph_inputs=graph.owns_inputs(uid)
            )
        source_spec = node.source_spec
        source_attr, source_segment = (
            (_persistence_constants.MANAGER_LIVE_SOURCE_SPEC_ATTR, "source")
            if node.is_imagetool
            else (_persistence_constants.TOOL_SOURCE_SPEC_ATTR, "tool-source")
        )
        include_source = node.is_imagetool or tool is None or tool_manifest is None
        entries += _node_code_trust_entries(
            inventory,
            path,
            attrs,
            tool_manifest,
            document=document,
            uid=uid,
            provenance_specs=(
                (node.persistence_provenance_spec,) if node.is_imagetool else ()
            ),
            saved_provenance_attrs=_PROVENANCE_ATTRS if node.is_imagetool else (),
            source_specs=(
                ((f"{path}/{source_segment}/provenance", source_spec),)
                if include_source
                else ()
            ),
            saved_source_attrs=(
                ((source_attr, source_segment),)
                if tool is None and source_spec is None
                else ()
            ),
        )
    # A closed script can still feed a graph result without a displayed description.
    records = workspace_revisions.workspace_records(manager, document.revisions)
    entries.extend(
        _history_code_trust_entries(
            inventory,
            (
                (record.program_id or record.revision_id, record.provenance_spec)
                for record in records
            ),
            document.code_operations(),
            document,
        )
    )
    return inventory.manifest(entries)


def owned_provenance_code_trust_entries(
    manager: ImageToolManager,
    *,
    previous_revision_ids: frozenset[str],
    previous_programs: Mapping[str, str],
    previous_entries: Iterable[CodeTrustEntry],
    execution_entries: Iterable[CodeTrustEntry],
    edited_entries: Iterable[CodeTrustEntry],
    previous_trust: _DocumentTrust,
    manifest_entries: Iterable[CodeTrustEntry],
    source_owners: Mapping[str, Iterable[str]],
) -> tuple[CodeTrustEntry, ...]:
    authored: dict[str, set[bytes]] = {}
    for entry in edited_entries:
        match entry.location.split("/", 2):
            case ["nodes", uid, _]:
                authored.setdefault(uid, set()).add(entry.execution_identity())
    approved: dict[str, set[bytes]] = {}
    approved_programs: dict[str, set[bytes]] = {}
    for entry in (*previous_entries, *execution_entries):
        match entry.location.split("/", 3):
            case ["revisions", program_id, "provenance", _]:
                owners, key = approved_programs, program_id
            case ["nodes", uid, *_]:
                owners, key = approved, uid
            case _:
                continue
        if (
            previous_trust.reason == CodeTrustReason.SIGNATURE
            and entry.document_identity() not in previous_trust.document_identities
        ):
            continue
        _trust, capability = issue_complete_execution_capability(
            previous_trust, (entry,)
        )
        if capability is not None:
            owners.setdefault(key, set()).add(entry.execution_identity())

    def allowed_identities(uid: str) -> set[bytes]:
        identities: set[bytes] = set()
        pending = [uid]
        seen: set[str] = set()
        while pending:
            current = pending.pop()
            if current not in seen:
                seen.add(current)
                identities.update(approved.get(current, ()))
                # Carry the visible calculation's unchanged steps into a new
                # revision. An older program in the same window has no such grant.
                if (program := previous_programs.get(current)) is not None:
                    identities.update(approved_programs.get(program, ()))
                pending.extend(source_owners.get(current, ()))
        return identities

    # The manifest already identified every reachable code owner. Only look up
    # new revisions with signed entries, without walking the history a second time.
    new_revisions: dict[str, list[CodeTrustEntry]] = {}
    entries: list[CodeTrustEntry] = []
    for entry in manifest_entries:
        match entry.location.split("/", 3):
            case ["operation-graph", *_]:
                continue
            case ["revisions", program_id, "provenance", _]:
                # Storing an inline input by reference can renumber replay nodes.
                # Carry approval only within the same recorded program.
                if entry.execution_identity() in approved_programs.get(program_id, ()):
                    entries.append(entry)
                elif program_id not in previous_revision_ids:
                    new_revisions.setdefault(program_id, []).append(entry)
                continue
            case ["nodes", uid, *_]:
                if entry.execution_identity() in allowed_identities(uid):
                    entries.append(entry)
    for revision_id, revision_entries in new_revisions.items():
        record = manager._provenance_revisions.get(revision_id)
        if (
            record is None
            or record.source_owner_uid is None
            or record.provenance_spec is None
        ):
            continue
        allowed = allowed_identities(record.source_owner_uid)
        authored_entries = {
            entry.document_identity()
            for entry in provenance_code_trust_entries(
                record.provenance_spec,
                location_prefix=_revision_location(record.revision_id),
                include_inputs=False,
            )
            if entry.execution_identity() in authored.get(record.source_owner_uid, ())
        }
        entries.extend(
            entry
            for entry in revision_entries
            if entry.execution_identity() in allowed
            or entry.document_identity() in authored_entries
        )
    return tuple(entries)


def inspect_pending_workspace_code_payloads(manager: ImageToolManager) -> None:
    """Inspect legacy opaque payloads when the user requests trust review."""
    updates = []
    for node in manager._tool_graph.nodes.values():
        pending = node.pending_workspace_tool_payload
        attrs = node.pending_workspace_payload_attrs
        if pending is None:
            continue
        if attrs is None:
            raise TypeError("Workspace tool payload metadata is missing")
        if _persistence_constants.CODE_PAYLOAD_ENTRIES_ATTR in attrs:
            continue
        identifier = attrs.get("tool_cls_qualname")
        if not isinstance(identifier, str):
            raise TypeError("Workspace tool class identifier must be a string")
        tool_cls = resolve_saved_tool_class(identifier)
        current_tool_base = erlab.interactive.utils.ToolWindow
        # Match the reload-aware subclass check, but retain the inherited base:
        # its default hooks can predate the current utils module.
        base_tool_cls = next(
            (
                base
                for base in tool_cls.__mro__
                if (base.__module__, base.__qualname__)
                == (current_tool_base.__module__, current_tool_base.__qualname__)
            ),
            None,
        )
        if base_tool_cls is None:
            raise TypeError("Workspace tool class is not a ToolWindow subclass")
        tool_cls = typing.cast("type[ToolWindow]", tool_cls)
        base_tool_cls = typing.cast("type[ToolWindow]", base_tool_cls)
        saved_inspector = tool_cls._code_trust_payload_entries_from_saved_dataset
        base_saved_inspector = (
            base_tool_cls._code_trust_payload_entries_from_saved_dataset
        )
        if getattr(saved_inspector, "__func__", saved_inspector) is getattr(
            base_saved_inspector, "__func__", base_saved_inspector
        ):
            if (
                tool_cls._code_trust_payload_entries
                is not base_tool_cls._code_trust_payload_entries
                or tool_cls._code_trust_payload_entries_from_dataset
                is not base_tool_cls._code_trust_payload_entries_from_dataset
            ):
                raise TypeError(
                    "Workspace tool opaque payload cannot be inspected without "
                    "loading the tool"
                )
            continue
        workspace_path, payload_path = pending
        opened = workspace_arrays.open_workspace_dataset(
            workspace_path,
            payload_path,
            chunks={},
        )
        try:
            inspected_entries = saved_inspector(opened)
            if inspected_entries is None:
                raise TypeError(
                    "Workspace tool saved-payload inspector did not return entries"
                )
            entries = tuple(inspected_entries)
        finally:
            opened.close()
        updated_attrs = dict(attrs)
        store_code_payload_entries(updated_attrs, entries)
        updates.append((node, updated_attrs))

    for node, attrs in updates:
        node.update_pending_workspace_payload_attrs(attrs)
