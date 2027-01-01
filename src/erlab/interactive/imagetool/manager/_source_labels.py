from __future__ import annotations

import pathlib
import typing

if typing.TYPE_CHECKING:
    from collections.abc import Callable

    from erlab._provenance._model import ScriptInput
    from erlab.interactive.imagetool.manager import ImageToolManager
    from erlab.interactive.imagetool.manager._wrapper import _ManagedWindowNode


def window_source_label(manager: ImageToolManager, node: _ManagedWindowNode) -> str:
    """Identify an open source by its public index or its tool name."""
    from erlab.interactive.imagetool.manager._wrapper import _ImageToolWrapper

    if isinstance(node, _ImageToolWrapper):
        return f"ImageTool {node.index}"
    if node.is_imagetool:
        if path := manager._tool_graph.node_path(node):
            return "ImageTool " + ".".join(map(str, path))
        return "ImageTool child"
    return node.type_badge_text or node.name or "Tool"


def script_input_source_label(
    manager: ImageToolManager,
    script_input: ScriptInput,
    *,
    retained_input_resolver: Callable[[ScriptInput], bool] | None = None,
) -> str:
    node = (
        None
        if script_input.node_uid is None
        else manager._tool_graph.nodes.get(script_input.node_uid)
    )
    if node is not None:
        return window_source_label(manager, node)
    if script_input.provenance_spec is not None or script_input.revision_id is not None:
        for path in manager._provenance_revisions.file_paths(
            (script_input,), primary_only=True
        ):
            if basename := pathlib.PurePath(path).name:
                return basename
    if retained_input_resolver is not None and retained_input_resolver(script_input):
        return "Saved"
    return "Missing"
