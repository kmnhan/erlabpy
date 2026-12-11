from __future__ import annotations

import pathlib
import typing
from collections import deque
from collections.abc import Callable, Mapping

from erlab._provenance._model import ScriptInput

if typing.TYPE_CHECKING:
    from erlab.interactive.imagetool.manager import ImageToolManager


def _recorded_file_basename(
    manager: ImageToolManager, script_input: ScriptInput
) -> str | None:
    revisions: set[str] = set()
    if (revision := script_input.producer_revision_id) is not None:
        revisions.add(revision)
        script_input = manager._provenance_revisions.resolve_input(script_input)
    pending = deque((script_input.provenance_spec, script_input.source_spec))
    seen: dict[int, Mapping] = {}
    while pending:
        payload = pending.popleft()
        if not isinstance(payload, Mapping) or id(payload) in seen:
            continue
        seen[id(payload)] = payload
        file_source = payload.get("file_load_source")
        if isinstance(file_source, Mapping):
            path = file_source.get("path")
            if isinstance(path, str) and path:
                basename = pathlib.PurePath(path).name
                if basename:
                    return basename
        inputs = payload.get("script_inputs", ())
        primary = payload.get("primary_input")
        nested = payload.get("root_input")
        if not isinstance(nested, Mapping):
            nested = (
                next((item for item in inputs if item.get("name") == primary), None)
                if primary is not None
                else inputs[0]
                if len(inputs) == 1
                else None
            )
        if isinstance(nested, Mapping):
            revision = nested.get("revision_id")
            if nested.get("provenance_from_revision") and isinstance(revision, str):
                if revision in revisions:
                    continue
                revisions.add(revision)
                item = manager._provenance_revisions.resolve_input(
                    ScriptInput.model_validate(nested)
                )
                pending.extend((item.provenance_spec, item.source_spec))
            else:
                pending.extend(
                    (nested.get("provenance_spec"), nested.get("source_spec"))
                )
    return None


def script_input_source_label(
    manager: ImageToolManager,
    script_input: ScriptInput,
    *,
    retained_input_resolver: Callable[[ScriptInput], bool] | None = None,
) -> str:
    # Import here because managed wrappers use this resolver when rendering rows.
    from erlab.interactive.imagetool.manager._wrapper import _ImageToolWrapper

    node = (
        None
        if script_input.node_uid is None
        else manager._tool_graph.nodes.get(script_input.node_uid)
    )
    if node is not None:
        if isinstance(node, _ImageToolWrapper):
            return f"ImageTool {node.index}"
        if node.is_imagetool:
            return "ImageTool child"
        return node.type_badge_text or node.name or "Tool"
    basename = _recorded_file_basename(manager, script_input)
    if basename is not None:
        return basename
    if retained_input_resolver is not None and retained_input_resolver(script_input):
        return "Saved"
    return "Missing"
