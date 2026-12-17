from __future__ import annotations

import pathlib
import typing

if typing.TYPE_CHECKING:
    from collections.abc import Callable

    from erlab._provenance._model import ScriptInput
    from erlab.interactive.imagetool.manager import ImageToolManager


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
    if script_input.provenance_spec is not None or script_input.revision_id is not None:
        for path in manager._provenance_revisions.file_paths(
            (script_input,), primary_only=True
        ):
            if basename := pathlib.PurePath(path).name:
                return basename
    if retained_input_resolver is not None and retained_input_resolver(script_input):
        return "Saved"
    return "Missing"
