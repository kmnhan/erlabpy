from __future__ import annotations

import hashlib
import sys
import traceback
import types
import typing

import numpy as np
import pytest
import xarray as xr

import erlab
import erlab.extensions._api as extension_api
from erlab.extensions import (
    ExtensionExecutionError,
    ExtensionSignatureError,
    LoaderDescriptor,
    ParameterDescriptor,
    ParameterKind,
    RoutineDescriptor,
    load_script,
    loader,
    routine,
    run_loader,
    run_routine,
)
from erlab.extensions._api import _coerce_call_parameters

if typing.TYPE_CHECKING:
    import importlib.machinery
    import pathlib


def test_routine_decorator_preserves_normal_call_behavior() -> None:
    def normalize(data: xr.DataArray, scale: float = 2.0) -> xr.DataArray:
        return data / scale

    decorated = routine(name="Normalize", category="Lab")(normalize)

    assert decorated is normalize
    xr.testing.assert_identical(
        decorated(xr.DataArray([2.0, 4.0])), xr.DataArray([1.0, 2.0])
    )


def test_loader_decorator_preserves_normal_call_behavior(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "values.txt"
    path.write_text("1 2 3")

    @loader(name="Text")
    def load_text(path: pathlib.Path) -> xr.DataArray:
        return xr.DataArray([float(value) for value in path.read_text().split()])

    xr.testing.assert_identical(load_text(path), xr.DataArray([1.0, 2.0, 3.0]))


def test_loader_decorator_accepts_one_extension_as_a_string(
    tmp_path: pathlib.Path,
) -> None:
    source = tmp_path / "loader_extension.py"
    source.write_text(
        "from pathlib import Path\n"
        "import xarray as xr\n"
        "from erlab.extensions import loader\n\n"
        "@loader(extensions='TXT')\n"
        "def load_text(path: Path) -> xr.DataArray:\n"
        "    return xr.DataArray([1.0])\n"
    )

    descriptor = load_script(source).erlab.loaders["load_text"][0]

    assert descriptor.extensions == (".txt",)


def test_loader_decorator_rejects_invalid_extensions() -> None:
    with pytest.raises(ValueError, match="must contain a suffix"):
        loader(extensions="")
    with pytest.raises(TypeError, match="must be strings"):
        loader(extensions=typing.cast("typing.Any", (1,)))


def test_load_script_validates_parameters_and_exact_source(
    tmp_path: pathlib.Path,
) -> None:
    script = tmp_path / "extension.py"
    script.write_text(
        """from __future__ import annotations
import enum
import pathlib
import typing
import xarray as xr
from erlab.extensions import routine

class Mode(enum.Enum):
    ADD = "add"
    MULTIPLY = "multiply"

@routine(name="Adjust", id="stable-adjust", category="Lab")
def adjust(
    data: xr.DataArray,
    mode: Mode = Mode.ADD,
    amount: float = 1.0,
    label: str | None = None,
    choice: typing.Literal[1, 2] = 1,
    output: pathlib.Path | None = None,
) -> xr.DataArray:
    result = data + amount if mode is Mode.ADD else data * amount
    return result.assign_attrs(label=label, choice=choice, output=str(output))
"""
    )
    loaded = load_script(script)
    descriptor = loaded.erlab.routines["stable-adjust"][0]

    assert descriptor.function_name == "adjust"
    assert tuple(parameter.kind for parameter in descriptor.parameters) == (
        ParameterKind.ENUM,
        ParameterKind.NUMBER,
        ParameterKind.STRING,
        ParameterKind.LITERAL,
        ParameterKind.PATH,
    )
    xr.testing.assert_identical(
        loaded.adjust(
            xr.DataArray([2.0]),
            mode="multiply",
            amount=3.0,
            output="result.nc",
        ),
        xr.DataArray([6.0], attrs={"label": None, "choice": 1, "output": "result.nc"}),
    )
    result = run_routine(
        xr.DataArray([2.0]),
        script=script,
        source_hash=loaded.erlab.source_hash,
        routine_id="stable-adjust",
        parameters={
            "mode": "multiply",
            "amount": 3.0,
            "label": "test",
            "choice": 2,
            "output": "result.nc",
        },
    )
    assert result.item() == 6.0
    assert result.attrs == {"label": "test", "choice": 2, "output": "result.nc"}

    with pytest.raises(ExtensionExecutionError, match="must be one of"):
        run_routine(
            xr.DataArray([2.0]),
            script=script,
            routine_id="stable-adjust",
            parameters={"choice": 3},
        )
    bool_script = tmp_path / "bool_extension.py"
    bool_script.write_text(
        """import xarray as xr
from erlab.extensions import routine

@routine()
def choose(data: xr.DataArray, enabled: bool) -> xr.DataArray:
    return data if enabled else -data
"""
    )
    with pytest.raises(ExtensionExecutionError, match="must be a bool"):
        run_routine(
            xr.DataArray([2.0]),
            script=bool_script,
            routine_id="choose",
            parameters={"enabled": 1},
        )
    with pytest.raises(ExtensionExecutionError, match="must be finite"):
        run_routine(
            xr.DataArray([2.0]),
            script=script,
            routine_id="stable-adjust",
            parameters={"amount": float("nan")},
        )

    script.write_text(script.read_text() + "\n# changed\n")
    with pytest.raises(erlab.extensions.ExtensionImportError, match="does not match"):
        load_script(script, expected_source_hash=loaded.erlab.source_hash)


def test_loaded_script_preserves_natural_function_call_forms(
    tmp_path: pathlib.Path,
) -> None:
    script = tmp_path / "natural_calls.py"
    script.write_text(
        """import enum
import xarray as xr
from erlab.extensions import routine

class Mode(enum.Enum):
    ADD = "add"
    MULTIPLY = "multiply"

@routine()
def adjust(
    data: xr.DataArray,
    amount: float = 1.0,
    mode: Mode = Mode.ADD,
) -> xr.DataArray:
    return data + amount if mode is Mode.ADD else data * amount
"""
    )
    loaded = load_script(script)
    data = xr.DataArray([2.0])

    xr.testing.assert_identical(
        loaded.adjust(data, 3.0, "multiply"), xr.DataArray([6.0])
    )
    xr.testing.assert_identical(
        loaded.adjust(data=data, amount=3.0, mode="multiply"),
        xr.DataArray([6.0]),
    )


def test_load_script_registers_module_during_import(tmp_path: pathlib.Path) -> None:
    script = tmp_path / "dataclass_extension.py"
    script.write_text(
        """from __future__ import annotations
from dataclasses import dataclass
import xarray as xr
from erlab.extensions import routine

@dataclass
class Settings:
    scale: float = 2.0

@routine()
def scale(data: xr.DataArray) -> xr.DataArray:
    return data * Settings().scale
"""
    )
    module_name = "_erlab_test_dataclass_extension"
    try:
        loaded = load_script(script, module_name=module_name)
        assert sys.modules[module_name] is loaded.erlab.module
        xr.testing.assert_identical(
            loaded.erlab.routines["scale"][1](xr.DataArray([1.0, 2.0])),
            xr.DataArray([2.0, 4.0]),
        )
    finally:
        sys.modules.pop(module_name, None)


def test_load_script_executes_verified_source_snapshot(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = tmp_path / "extension.py"
    script.write_text(
        """import xarray as xr
from erlab.extensions import routine

@routine()
def value(data: xr.DataArray) -> xr.DataArray:
    return data + 1
"""
    )
    source_hash = hashlib.sha256(script.read_bytes()).hexdigest()
    spec_from_file_location = extension_api.importlib.util.spec_from_file_location

    def replace_source_during_import(
        name: str, location: pathlib.Path
    ) -> importlib.machinery.ModuleSpec | None:
        script.write_text(script.read_text().replace("data + 1", "data + 9"))
        return spec_from_file_location(name, location)

    monkeypatch.setattr(
        extension_api.importlib.util,
        "spec_from_file_location",
        replace_source_during_import,
    )

    loaded = load_script(script, expected_source_hash=source_hash)

    xr.testing.assert_identical(
        loaded.erlab.routines["value"][1](xr.DataArray([1])), xr.DataArray([2])
    )


def test_pinned_script_bytes_keep_the_registered_source_origin(
    tmp_path: pathlib.Path,
) -> None:
    source_path = (tmp_path / "removed" / "lab_tools.py").resolve()
    source = b"""import xarray as xr
from erlab.extensions import routine

@routine()
def report_source(data: xr.DataArray) -> xr.DataArray:
    return data.assign_attrs(source=__file__)

@routine()
def fail(data: xr.DataArray) -> xr.DataArray:
    raise RuntimeError("failed")
"""

    loaded = extension_api._load_script_bytes(source, source_path)

    assert loaded.erlab.module.__file__ == str(source_path)
    assert loaded.erlab.module.__spec__.origin == str(source_path)
    assert loaded.report_source(xr.DataArray([1])).attrs["source"] == str(source_path)
    with pytest.raises(RuntimeError, match="failed") as exc_info:
        loaded.fail(xr.DataArray([1]))
    formatted = "".join(
        traceback.format_exception(
            exc_info.type,
            exc_info.value,
            exc_info.tb,
        )
    )
    assert str(source_path) in formatted


@pytest.mark.parametrize("annotation", ["list[float]", "int | str | None"])
def test_load_script_rejects_unsupported_signature(
    tmp_path: pathlib.Path,
    annotation: str,
) -> None:
    script = tmp_path / "bad.py"
    script.write_text(
        f"""import xarray as xr
from erlab.extensions import routine

@routine()
def bad(data: xr.DataArray, values: {annotation}) -> xr.DataArray:
    return data
"""
    )
    with pytest.raises(ExtensionSignatureError, match="unsupported annotation"):
        load_script(script)


@pytest.mark.parametrize(
    ("declaration", "message"),
    [
        (
            "def bad() -> xr.DataArray:\n    return xr.DataArray()",
            "must have an input parameter",
        ),
        (
            "def bad(data: xr.DataArray, *values: float) -> xr.DataArray:\n"
            "    return data",
            "cannot use .*args",
        ),
        (
            "def bad(data: xr.DataArray = xr.DataArray()) -> xr.DataArray:\n"
            "    return data",
            "must require its input",
        ),
        (
            "def bad(data: xr.DataArray, value: float, /) -> xr.DataArray:\n"
            "    return data",
            "cannot use positional-only user parameters",
        ),
        (
            "def bad(data: xr.Dataset) -> xr.DataArray:\n    return xr.DataArray()",
            "first parameter as xarray.DataArray",
        ),
        (
            "def bad(data: xr.DataArray) -> xr.Dataset:\n    return xr.Dataset()",
            "must return xarray.DataArray",
        ),
        (
            "def bad(data: 'MissingType') -> xr.DataArray:\n    return xr.DataArray()",
            "Could not resolve annotations",
        ),
        (
            "async def bad(data: xr.DataArray) -> xr.DataArray:\n    return data",
            "must be a synchronous function",
        ),
        (
            "def bad(data: xr.DataArray) -> xr.DataArray:\n    yield data",
            "must be a synchronous function",
        ),
        (
            "async def bad(data: xr.DataArray) -> xr.DataArray:\n    yield data",
            "must be a synchronous function",
        ),
    ],
)
def test_load_script_rejects_invalid_routine_signatures(
    tmp_path: pathlib.Path,
    declaration: str,
    message: str,
) -> None:
    script = tmp_path / "invalid_routine.py"
    script.write_text(
        "import xarray as xr\n"
        "from erlab.extensions import routine\n\n"
        "@routine()\n"
        f"{declaration}\n"
    )

    with pytest.raises(ExtensionSignatureError, match=message):
        load_script(script)


@pytest.mark.parametrize(
    ("supporting_code", "annotation", "default", "message"),
    [
        ("", "typing.Literal[()]", None, "Literal values"),
        (
            "class Mode(enum.Enum):\n    VALUE = object()\n",
            "Mode",
            None,
            "Enum values",
        ),
        (
            "class Mode(enum.Enum):\n    VALUE = 'value'\n",
            "Mode",
            "'value'",
            "not a Mode member",
        ),
        ("", "pathlib.Path", "'value'", "pathlib.Path default"),
        ("", "bool", "1", "bool default"),
        ("", "float", "'value'", "numeric default"),
        ("", "str", "1", "string default"),
    ],
)
def test_load_script_rejects_other_invalid_parameter_defaults(
    tmp_path: pathlib.Path,
    supporting_code: str,
    annotation: str,
    default: str | None,
    message: str,
) -> None:
    script = tmp_path / "invalid_parameter.py"
    default_clause = "" if default is None else f" = {default}"
    script.write_text(
        "import enum\n"
        "import pathlib\n"
        "import typing\n"
        "import xarray as xr\n"
        "from erlab.extensions import routine\n\n"
        f"{supporting_code}\n"
        "@routine()\n"
        "def invalid_parameter(\n"
        "    data: xr.DataArray,\n"
        f"    value: {annotation}{default_clause},\n"
        ") -> xr.DataArray:\n"
        "    return data\n"
    )

    with pytest.raises(ExtensionSignatureError, match=message):
        load_script(script)


def test_load_script_rejects_invalid_loader_input_and_duplicate_ids(
    tmp_path: pathlib.Path,
) -> None:
    invalid_loader = tmp_path / "invalid_loader_input.py"
    invalid_loader.write_text(
        "import xarray as xr\n"
        "from erlab.extensions import loader\n\n"
        "@loader()\n"
        "def invalid(path: str) -> xr.DataArray:\n"
        "    return xr.DataArray()\n"
    )
    with pytest.raises(
        ExtensionSignatureError, match=r"first parameter as pathlib\.Path"
    ):
        load_script(invalid_loader)

    duplicate = tmp_path / "duplicate.py"
    duplicate.write_text(
        "import xarray as xr\n"
        "from erlab.extensions import routine\n\n"
        "@routine(id='same')\n"
        "def first(data: xr.DataArray) -> xr.DataArray:\n"
        "    return data\n\n"
        "@routine(id='same')\n"
        "def second(data: xr.DataArray) -> xr.DataArray:\n"
        "    return data\n"
    )
    with pytest.raises(ExtensionSignatureError, match="defined more than once"):
        load_script(duplicate)


def test_load_script_accepts_aliases_of_one_decorated_function(
    tmp_path: pathlib.Path,
) -> None:
    source = tmp_path / "aliased.py"
    source.write_text(
        "import xarray as xr\n"
        "from erlab.extensions import routine\n\n"
        "@routine(id='stable-scale')\n"
        "def scale(data: xr.DataArray) -> xr.DataArray:\n"
        "    return data * 2\n\n"
        "legacy_scale = scale\n"
    )

    loaded = load_script(source)
    data = xr.DataArray([1.0, 2.0])

    assert tuple(loaded.erlab.routines) == ("stable-scale",)
    xr.testing.assert_identical(loaded.scale(data), data * 2)
    xr.testing.assert_identical(loaded.legacy_scale(data), data * 2)


@pytest.mark.parametrize(
    "metadata",
    [
        '@routine(category="")',
        '@loader(extensions=("txt", "txt"))',
    ],
)
def test_load_script_normalizes_descriptor_validation_errors(
    tmp_path: pathlib.Path,
    metadata: str,
) -> None:
    source = tmp_path / "invalid_metadata.py"
    if metadata.startswith("@routine"):
        first_annotation = "xr.DataArray"
        return_annotation = "xr.DataArray"
        imports = ""
        result = "value"
    else:
        first_annotation = "Path"
        return_annotation = "xr.DataArray"
        imports = "from pathlib import Path\n"
        result = "xr.DataArray()"
    source.write_text(
        f"{imports}import xarray as xr\n"
        "from erlab.extensions import loader, routine\n\n"
        f"{metadata}\n"
        f"def invalid(value: {first_annotation}) -> {return_annotation}:\n"
        f"    return {result}\n"
    )

    with pytest.raises(ExtensionSignatureError, match="invalid metadata"):
        load_script(source)


@pytest.mark.parametrize("parameter_name", ["loader_extensions", "without_values"])
def test_load_script_rejects_manager_reserved_loader_parameters(
    tmp_path: pathlib.Path,
    parameter_name: str,
) -> None:
    source = tmp_path / "reserved_loader_parameter.py"
    source.write_text(
        "from pathlib import Path\n"
        "import xarray as xr\n"
        "from erlab.extensions import loader\n\n"
        "@loader()\n"
        f"def load_data(path: Path, {parameter_name}: str = 'value') "
        "-> xr.DataArray:\n"
        "    return xr.DataArray()\n"
    )

    with pytest.raises(ExtensionSignatureError, match="reserved by ERLab"):
        load_script(source)


def test_load_script_reports_source_and_import_failures(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    missing = tmp_path / "missing.py"
    with pytest.raises(erlab.extensions.ExtensionImportError, match="Could not read"):
        load_script(missing)

    source = tmp_path / "empty.py"
    source.write_text("VALUE = 1\n")
    with pytest.raises(ExtensionSignatureError, match="no decorated capabilities"):
        load_script(source)

    monkeypatch.setattr(
        extension_api.importlib.util, "spec_from_file_location", lambda *_: None
    )
    with pytest.raises(erlab.extensions.ExtensionImportError, match="import spec"):
        load_script(source)


def test_load_script_rejects_an_existing_module_name(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "extension.py"
    source.write_text(
        "from erlab.extensions import routine\n"
        "@routine()\n"
        "def identity(data):\n"
        "    return data\n"
    )
    module_name = "_erlab_test_existing_extension"
    previous = types.ModuleType(module_name)
    monkeypatch.setitem(sys.modules, module_name, previous)

    with pytest.raises(erlab.extensions.ExtensionImportError, match="already in use"):
        load_script(source, module_name=module_name)

    assert sys.modules[module_name] is previous


def test_load_script_removes_a_new_module_after_import_failure(
    tmp_path: pathlib.Path,
) -> None:
    source = tmp_path / "broken.py"
    source.write_text("raise RuntimeError('broken import')\n")
    module_name = "_erlab_test_broken_extension"

    with pytest.raises(erlab.extensions.ExtensionImportError, match="broken import"):
        load_script(source, module_name=module_name)

    assert module_name not in sys.modules


@pytest.mark.parametrize(
    ("annotation", "default", "message"),
    [
        ("int", "'two'", "int default"),
        ("int", "None", "not optional"),
        ("float", "float('nan')", "must be finite"),
        ("typing.Literal['a', 'b']", "'c'", "outside its Literal choices"),
    ],
)
def test_load_script_rejects_invalid_parameter_defaults(
    tmp_path: pathlib.Path,
    annotation: str,
    default: str,
    message: str,
) -> None:
    script = tmp_path / "bad_default.py"
    script.write_text(
        f"""import typing
import xarray as xr
from erlab.extensions import routine

@routine()
def bad_default(
    data: xr.DataArray,
    value: {annotation} = {default},
) -> xr.DataArray:
    return data
"""
    )

    with pytest.raises(ExtensionSignatureError, match=message):
        load_script(script)


def test_run_routine_validates_result(tmp_path: pathlib.Path) -> None:
    script = tmp_path / "bad_result.py"
    script.write_text(
        """import typing
import xarray as xr
from erlab.extensions import routine

@routine()
def bad(data: xr.DataArray) -> xr.DataArray:
    return typing.cast(xr.DataArray, data.values)
"""
    )
    with pytest.raises(ExtensionExecutionError, match="expected DataArray"):
        run_routine(xr.DataArray(np.arange(3)), script=script, routine_id="bad")


def test_load_script_runs_a_decorated_loader(tmp_path: pathlib.Path) -> None:
    source = tmp_path / "loader_extension.py"
    source.write_text(
        """from pathlib import Path
import xarray as xr
from erlab.extensions import loader

@loader(name="Text Values", extensions=("txt",))
def text_values(path: Path, scale: float = 1.0) -> xr.DataArray | xr.Dataset:
    return xr.DataArray([float(value) * scale for value in path.read_text().split()])
"""
    )
    values = tmp_path / "values.txt"
    values.write_text("1 2 3")

    loaded = load_script(source)
    descriptor = loaded.erlab.loaders["text_values"][0]
    result = run_loader(
        values,
        script=source,
        source_hash=loaded.erlab.source_hash,
        loader_id="text_values",
        parameters={"scale": 2.0},
    )

    assert descriptor.extensions == (".txt",)
    xr.testing.assert_identical(result, xr.DataArray([2.0, 4.0, 6.0]))


def test_load_script_rejects_invalid_loader_return_annotation(
    tmp_path: pathlib.Path,
) -> None:
    source = tmp_path / "invalid_loader.py"
    source.write_text(
        """from pathlib import Path
from erlab.extensions import loader

@loader()
def invalid(path: Path) -> list[float]:
    return []
"""
    )

    with pytest.raises(ExtensionSignatureError, match="must return"):
        load_script(source)


def test_script_can_use_an_installed_dependency(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "lab_dependency.py").write_text(
        "def scale(values, factor):\n    return values * factor\n"
    )
    source = tmp_path / "lab_extension.py"
    source.write_text(
        "import xarray as xr\n"
        "from erlab.extensions import routine\n"
        "from lab_dependency import scale\n\n"
        "@routine()\n"
        "def apply_scale(data: xr.DataArray, factor: float = 2.0) -> xr.DataArray:\n"
        "    return scale(data, factor)\n"
    )
    monkeypatch.syspath_prepend(tmp_path)

    loaded = load_script(source)

    xr.testing.assert_identical(
        loaded.apply_scale(xr.DataArray([1.0, 2.0]), factor=3.0),
        xr.DataArray([3.0, 6.0]),
    )


def test_registered_backend_lookup_survives_manager_removal(
    tmp_path: pathlib.Path,
) -> None:
    source_path = tmp_path / "source.py"
    source_path.write_text("value = 1\n")
    descriptor = RoutineDescriptor(
        id="value",
        name="Value",
        category="Lab",
        summary="",
        function_name="value",
    )

    class Backend:
        def __init__(self, *, closing: bool = False) -> None:
            self.closing = closing

        def resolve_registered_capability(
            self,
            script_name: str,
            kind: str,
            capability_id: str,
            *,
            source_hash: str | None = None,
            require_enabled: bool = True,
        ) -> extension_api._RegisteredScriptCapability:
            del kind, source_hash, require_enabled
            if self.closing:
                extension_api._remove_registered_script_backend("first")
                raise KeyError
            if (script_name, capability_id) != ("source.py", "value"):
                raise KeyError
            return extension_api._RegisteredScriptCapability(
                registered_path=source_path,
                script_name=script_name,
                source_hash="a" * 64,
                descriptor=descriptor,
                source_bytes=source_path.read_bytes(),
            )

    extension_api._set_registered_script_backend("first", Backend())
    extension_api._set_registered_script_backend("closing", Backend(closing=True))
    try:
        resolved = extension_api._resolve_registered_script_capability(
            "source.py", "routine", "value"
        )
        assert resolved.registered_path == source_path
        assert resolved.descriptor == descriptor
    finally:
        extension_api._remove_registered_script_backend("first")
        extension_api._remove_registered_script_backend("closing")


def test_registered_backend_lookup_uses_an_older_exact_source(
    tmp_path: pathlib.Path,
) -> None:
    source_path = tmp_path / "source.py"
    source_path.write_text("value = 1\n")
    source_bytes = source_path.read_bytes()
    source_hash = hashlib.sha256(source_bytes).hexdigest()
    descriptor = RoutineDescriptor(
        id="value",
        name="Value",
        category="Lab",
        summary="",
        function_name="value",
    )
    capability = extension_api._RegisteredScriptCapability(
        registered_path=source_path,
        script_name=source_path.name,
        source_hash=source_hash,
        descriptor=descriptor,
        source_bytes=source_bytes,
    )

    class ExactBackend:
        def resolve_registered_capability(
            self,
            script_name: str,
            kind: str,
            capability_id: str,
            *,
            source_hash: str | None = None,
            require_enabled: bool = True,
        ) -> extension_api._RegisteredScriptCapability:
            del kind, require_enabled
            if (script_name, source_hash, capability_id) != (
                "source.py",
                capability.source_hash,
                "value",
            ):
                raise KeyError
            return capability

    class UnavailableBackend:
        def __init__(self, status: extension_api._CapabilityStatus) -> None:
            self.status = status

        def resolve_registered_capability(
            self,
            script_name: str,
            kind: str,
            capability_id: str,
            *,
            source_hash: str | None = None,
            require_enabled: bool = True,
        ) -> extension_api._RegisteredScriptCapability:
            del script_name, kind, capability_id, source_hash, require_enabled
            raise extension_api._RegisteredScriptUnavailable(self.status)

    extension_api._set_registered_script_backend("exact", ExactBackend())
    extension_api._set_registered_script_backend(
        "older-unavailable", UnavailableBackend("missing-source")
    )
    extension_api._set_registered_script_backend(
        "newer", UnavailableBackend("hash-mismatch")
    )
    try:
        assert (
            extension_api._resolve_from_registered_backends(
                "source.py",
                "routine",
                "value",
                source_hash=source_hash,
            )
            == capability
        )
        extension_api._remove_registered_script_backend("exact")
        assert (
            extension_api._registered_script_capability_status(
                "source.py",
                source_hash,
                "routine",
                "value",
            )
            == "hash-mismatch"
        )
    finally:
        extension_api._remove_registered_script_backend("exact")
        extension_api._remove_registered_script_backend("older-unavailable")
        extension_api._remove_registered_script_backend("newer")


@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        ({"unknown": 1}, "Unknown extension parameters"),
        (
            {
                "path": "value.txt",
                "mode": "add",
                "scale": 1.0,
                "label": "value",
                "note": None,
            },
            "Missing extension parameters: count",
        ),
        (
            {
                "count": None,
                "path": "value.txt",
                "mode": "add",
                "scale": 1.0,
                "label": "value",
                "note": None,
            },
            "does not accept None",
        ),
        (
            {
                "count": 1,
                "path": 3,
                "mode": "add",
                "scale": 1.0,
                "label": "value",
                "note": None,
            },
            "must be a path",
        ),
        (
            {
                "count": 1,
                "path": "value.txt",
                "mode": "missing",
                "scale": 1.0,
                "label": "value",
                "note": None,
            },
            "not a valid Mode value",
        ),
        (
            {
                "count": True,
                "path": "value.txt",
                "mode": "add",
                "scale": 1.0,
                "label": "value",
                "note": None,
            },
            "must be an int",
        ),
        (
            {
                "count": 1,
                "path": "value.txt",
                "mode": "add",
                "scale": "one",
                "label": "value",
                "note": None,
            },
            "must be a number",
        ),
        (
            {
                "count": 1,
                "path": "value.txt",
                "mode": "add",
                "scale": 1.0,
                "label": 2,
                "note": None,
            },
            "must be a string",
        ),
    ],
)
def test_run_routine_rejects_invalid_parameter_values(
    tmp_path: pathlib.Path,
    parameters: dict[str, typing.Any],
    message: str,
) -> None:
    source = tmp_path / "parameters.py"
    source.write_text(
        "import enum\n"
        "import pathlib\n"
        "import xarray as xr\n"
        "from erlab.extensions import routine\n\n"
        "class Mode(enum.Enum):\n"
        "    ADD = 'add'\n"
        "    SUBTRACT = 'subtract'\n\n"
        "@routine()\n"
        "def calculate(\n"
        "    data: xr.DataArray,\n"
        "    count: int,\n"
        "    path: pathlib.Path,\n"
        "    mode: Mode,\n"
        "    scale: float,\n"
        "    label: str,\n"
        "    note: str | None,\n"
        ") -> xr.DataArray:\n"
        "    return data\n"
    )

    with pytest.raises(ExtensionExecutionError, match=message):
        run_routine(
            xr.DataArray([1.0]),
            script=source,
            routine_id="calculate",
            parameters=parameters,
        )


def test_coerce_call_parameters_rejects_an_unvalidated_annotation() -> None:
    def invalid(data: xr.DataArray, values: list[int]) -> xr.DataArray:
        return data

    with pytest.raises(ExtensionSignatureError, match="unsupported annotation"):
        _coerce_call_parameters(invalid, {"values": [1]})


def test_public_models_validate_persisted_values() -> None:
    with pytest.raises(ValueError, match="parameter ID cannot be empty"):
        ParameterDescriptor(
            id=" ", kind=ParameterKind.STRING, required=False, default="value"
        )
    with pytest.raises(ValueError, match=r"nested\.value"):
        extension_api._require_finite_parameter_values(
            {"nested": {"value": float("inf")}}
        )
    with pytest.raises(ValueError, match=r"nested\[1\]"):
        extension_api._require_finite_parameter_values({"nested": [0.0, float("nan")]})
    extension_api._require_finite_parameter_values({"mapping": {}, "sequence": []})

    descriptor_arguments = {
        "id": " ",
        "name": "Name",
        "category": "Other",
        "summary": "",
        "function_name": "function",
    }
    with pytest.raises(ValueError, match="descriptor text cannot be empty"):
        RoutineDescriptor(**descriptor_arguments)
    with pytest.raises(ValueError, match="descriptor text cannot be empty"):
        LoaderDescriptor(**descriptor_arguments)
    valid_loader_arguments = {
        **descriptor_arguments,
        "id": "loader",
    }
    with pytest.raises(ValueError, match="contain a suffix"):
        LoaderDescriptor(**valid_loader_arguments, extensions=(".",))
    with pytest.raises(ValueError, match="must be unique"):
        LoaderDescriptor(**valid_loader_arguments, extensions=(".txt", ".TXT"))


def test_loaded_script_exposes_capabilities_and_module_attributes(
    tmp_path: pathlib.Path,
) -> None:
    source = tmp_path / "mixed.py"
    source.write_text(
        "import pathlib\n"
        "import xarray as xr\n"
        "from erlab.extensions import loader, routine\n\n"
        "VALUE = 3\n\n"
        "@routine()\n"
        "def calculate(data: xr.DataArray) -> xr.DataArray:\n"
        "    return data\n\n"
        "@loader()\n"
        "def load_data(path: pathlib.Path) -> xr.Dataset:\n"
        "    return xr.Dataset()\n"
    )

    loaded = load_script(source)

    assert [descriptor.id for descriptor in loaded.erlab.capabilities] == [
        "calculate",
        "load_data",
    ]
    assert loaded.VALUE == 3


@pytest.mark.parametrize(
    "function_name",
    ["path", "source_hash", "module", "routines", "loaders", "capabilities"],
)
def test_loaded_script_capability_names_override_erlab_information_fields(
    tmp_path: pathlib.Path,
    function_name: str,
) -> None:
    source = tmp_path / "field_name.py"
    source.write_text(
        "import xarray as xr\n"
        "from erlab.extensions import routine\n\n"
        "@routine()\n"
        f"def {function_name}(data: xr.DataArray) -> xr.DataArray:\n"
        "    return data + 1\n"
    )

    loaded = load_script(source)

    xr.testing.assert_identical(
        getattr(loaded, function_name)(xr.DataArray([1])),
        xr.DataArray([2]),
    )
    assert loaded.erlab.path == source.resolve()


def test_load_script_reserves_one_erlab_information_namespace(
    tmp_path: pathlib.Path,
) -> None:
    source = tmp_path / "reserved_function.py"
    source.write_text(
        "import xarray as xr\n"
        "from erlab.extensions import routine\n\n"
        "@routine()\n"
        "def erlab(data: xr.DataArray) -> xr.DataArray:\n"
        "    return data\n"
    )

    with pytest.raises(ExtensionSignatureError, match="name 'erlab' is reserved"):
        load_script(source)


def test_run_functions_validate_lookup_and_results(
    tmp_path: pathlib.Path,
) -> None:
    source = tmp_path / "mixed.py"
    source.write_text(
        "import pathlib\n"
        "import typing\n"
        "import xarray as xr\n"
        "from erlab.extensions import loader, routine\n\n"
        "@routine()\n"
        "def calculate(data: xr.DataArray) -> xr.DataArray:\n"
        "    return data\n\n"
        "@loader()\n"
        "def load_data(path: pathlib.Path) -> xr.DataArray:\n"
        "    return typing.cast(xr.DataArray, path.name)\n\n"
        "@loader()\n"
        "def fail_load(path: pathlib.Path) -> xr.DataArray:\n"
        "    raise RuntimeError(path.name)\n"
    )

    with pytest.raises(TypeError, match="data must be"):
        run_routine(typing.cast("xr.DataArray", np.arange(2)), routine_id="calculate")
    with pytest.raises(erlab.extensions.ExtensionNotFoundError, match="script or both"):
        run_routine(xr.DataArray([1]), routine_id="calculate")
    with pytest.raises(
        erlab.extensions.ExtensionNotFoundError, match="Routine 'missing'"
    ):
        run_routine(xr.DataArray([1]), script=source, routine_id="missing")
    with pytest.raises(erlab.extensions.ExtensionNotFoundError, match="script or both"):
        run_loader("data.txt", loader_id="load_data")
    with pytest.raises(
        erlab.extensions.ExtensionNotFoundError, match="Loader 'missing'"
    ):
        run_loader("data.txt", script=source, loader_id="missing")
    with pytest.raises(ExtensionExecutionError, match="expected an xarray object"):
        run_loader("data.txt", script=source, loader_id="load_data")
    with pytest.raises(ExtensionExecutionError, match=r"fail_load.*data\.txt"):
        run_loader("data.txt", script=source, loader_id="fail_load")


def test_registered_backend_runs_pinned_source_and_reports_absence(
    tmp_path: pathlib.Path,
) -> None:
    from erlab._provenance._operations import ExtensionRoutineOperation
    from erlab._provenance._records import DisplayFilter

    owner = "test-public-capability-resolver"
    source_path = tmp_path / "lab.py"
    source_path.write_text(
        """import pathlib
import xarray as xr
from erlab.extensions import loader, routine

xr.set_options(arithmetic_join="outer")

@routine(id="value")
def value(data: xr.DataArray) -> xr.DataArray:
    return data + 1

@loader(id="value")
def load_value(path: pathlib.Path) -> xr.DataArray:
    return xr.DataArray([len(path.name)])
"""
    )
    source_bytes = source_path.read_bytes()
    expected_source_hash = hashlib.sha256(source_bytes).hexdigest()
    descriptors = {
        "routine": RoutineDescriptor(
            id="value",
            name="Value",
            category="Lab",
            summary="",
            function_name="value",
        ),
        "loader": LoaderDescriptor(
            id="value",
            name="Value",
            category="Lab",
            summary="",
            function_name="load_value",
        ),
    }

    class Backend:
        def resolve_registered_capability(
            self,
            script_name: str,
            kind: str,
            capability_id: str,
            *,
            source_hash: str | None = None,
            require_enabled: bool = True,
        ) -> extension_api._RegisteredScriptCapability:
            del require_enabled
            if (script_name, source_hash, capability_id) != (
                "lab.py",
                expected_source_hash,
                "value",
            ):
                raise KeyError
            return extension_api._RegisteredScriptCapability(
                registered_path=source_path,
                script_name=script_name,
                source_hash=expected_source_hash,
                descriptor=descriptors[kind],
                source_bytes=source_bytes,
            )

    extension_api._set_registered_script_backend(owner, Backend())
    try:
        with xr.set_options(arithmetic_join="inner"):
            xr.testing.assert_identical(
                run_routine(
                    xr.DataArray([1]),
                    registered_script="lab.py",
                    source_hash=expected_source_hash,
                    routine_id="value",
                ),
                xr.DataArray([2]),
            )
            assert xr.get_options()["arithmetic_join"] == "inner"
            result = run_loader(
                "value.txt",
                registered_script="lab.py",
                source_hash=expected_source_hash,
                loader_id="value",
            )
            xr.testing.assert_identical(result, xr.DataArray([9]))
            assert xr.get_options()["arithmetic_join"] == "inner"

        # Only this process owns the catalog. Replacing the data must use the
        # filter's recorded options while the registered source is still available.
        data = xr.DataArray([1], dims="x", attrs={"sample": "Au"})
        operation = ExtensionRoutineOperation(
            script_name="lab.py",
            source_hash=expected_source_hash,
            routine_id="value",
            routine_name="Value",
            parameters={},
        )
        with xr.set_options(keep_attrs=True):
            view = DisplayFilter(operation=operation, input_dims=data.dims)
        with xr.set_options(keep_attrs=False):
            xr.testing.assert_identical(
                view.apply(data), xr.DataArray([2], dims="x", attrs=data.attrs)
            )
            assert xr.get_options()["keep_attrs"] is False
    finally:
        extension_api._remove_registered_script_backend(owner)

    with pytest.raises(
        erlab.extensions.ExtensionNotFoundError,
        match="Registered script capability",
    ):
        run_loader(
            "value.txt",
            registered_script="lab.py",
            source_hash=expected_source_hash,
            loader_id="value",
        )


def test_parameter_coercion_preserves_optional_none_and_boolean_values() -> None:
    def configure(data: xr.DataArray, label: str | None, enabled: bool) -> xr.DataArray:
        return data

    assert _coerce_call_parameters(configure, {"label": None, "enabled": True}) == {
        "label": None,
        "enabled": True,
    }
    with pytest.raises(TypeError, match="does not accept None"):
        _coerce_call_parameters(configure, {"label": "ok", "enabled": None})


def test_run_functions_reject_ambiguous_script_sources(tmp_path: pathlib.Path) -> None:
    script_path = tmp_path / "extension.py"
    script_path.write_text("from erlab.extensions import loader, routine\n")
    for runner, kwargs in (
        (run_routine, {"data": xr.DataArray(), "routine_id": "value"}),
        (run_loader, {"path": script_path, "loader_id": "load"}),
    ):
        with pytest.raises(ValueError, match="cannot both"):
            runner(script=script_path, registered_script="extension.py", **kwargs)


def test_path_parameter_default_is_serialized_for_public_descriptors(
    tmp_path: pathlib.Path,
) -> None:
    script = tmp_path / "path_default.py"
    script.write_text(
        """import pathlib
import xarray as xr
from erlab.extensions import routine

@routine()
def label(
    data: xr.DataArray,
    output: pathlib.Path = pathlib.Path("result.nc"),
) -> xr.DataArray:
    return data.assign_attrs(output=str(output))
"""
    )

    loaded = load_script(script)
    descriptor = loaded.erlab.routines["label"][0]

    assert descriptor.parameters[0].default == "result.nc"
    xr.testing.assert_identical(
        run_routine(xr.DataArray([1]), script=script, routine_id="label"),
        xr.DataArray([1], attrs={"output": "result.nc"}),
    )


def test_recorded_extension_culls_chunks_and_shares_reductions(
    tmp_path: pathlib.Path,
) -> None:
    source = tmp_path / "blocks.py"
    source.write_text(
        """import dask.array as da
from dask import delayed
import numpy as np
import xarray as xr
from erlab.extensions import routine

def read(log, index):
    with open(log, "a") as stream:
        print(index, file=stream)
    return np.array([index], dtype=np.float32)

@routine()
def make(data: xr.DataArray, log: str, center: bool) -> xr.DataArray:
    blocks = [
        da.from_delayed(delayed(read)(log, i), (1,), dtype="f4") for i in range(4)
    ]
    values = da.concatenate(blocks)
    return xr.DataArray(values - values.mean() if center else values, name="signal")
"""
    )
    data = xr.DataArray(0)
    log = tmp_path / "reads"
    for center in (False, True):
        result = run_routine(
            data,
            script=source,
            routine_id="make",
            execution_options={"keep_attrs": True},
            parameters={"log": str(log), "center": center},
        )
        assert not log.exists()
        if center:
            xr.testing.assert_identical(
                result.compute(),
                xr.DataArray(np.arange(4, dtype="f4") - 1.5, name="signal"),
            )
            assert sorted(log.read_text().splitlines()) == ["0", "1", "2", "3"]
        else:
            assert result[2].compute().item() == 2
            assert log.read_text().splitlines() == ["2"]
        log.unlink()


@pytest.fixture
def recorded_worker_owner(monkeypatch):
    from erlab.extensions import _routine

    owner = _routine.RoutineProcesses()
    monkeypatch.setattr(_routine, "routine_processes", owner)
    owner.acquire()
    try:
        yield owner
    finally:
        owner.release()


@pytest.fixture
def recorded_echo_script(tmp_path):
    path = tmp_path / "stop.py"
    path.write_text(
        "import os\nimport xarray as xr\nfrom erlab.extensions import routine\n"
        "@routine()\n"
        "def echo(data: xr.DataArray, stop: bool = False) -> xr.DataArray:\n"
        "    if stop:\n        os._exit(1)\n"
        "    keep = xr.get_options()['keep_attrs']\n"
        "    return data.assign_attrs(pid=os.getpid(), keep=keep)\n"
    )
    return path


def _use_packaged_worker_entry(monkeypatch):
    from erlab.extensions import _subprocess

    # A source interpreter needs -m to enter the same module that is the
    # executable's entry point. Keep the actual frozen command and arguments.
    with monkeypatch.context() as patch:
        patch.setattr(sys, "frozen", True, raising=False)
        executable, *args = _subprocess._worker_command()
    monkeypatch.setattr(
        _subprocess,
        "_worker_command",
        lambda: [executable, "-P", "-m", "erlab.interactive.imagetool.manager", *args],
    )


@pytest.mark.parametrize("packaged", [False, True])
def test_recorded_routine_recovers_after_worker_exit(
    recorded_echo_script, monkeypatch, recorded_worker_owner, packaged
) -> None:
    from erlab.extensions._subprocess import WorkerStopped

    if packaged:
        _use_packaged_worker_entry(monkeypatch)
    data = xr.DataArray([0.0], attrs={"sample": "A"})

    def submit(stop=False):
        return run_routine(
            data,
            script=recorded_echo_script,
            routine_id="echo",
            execution_options={"keep_attrs": True},
            parameters={"stop": stop},
        )

    with xr.set_options(keep_attrs=False):
        first = submit()
        assert submit().attrs["pid"] == first.attrs["pid"]
        with pytest.raises(WorkerStopped):
            submit(stop=True)
        recovered = submit()
        assert xr.get_options()["keep_attrs"] is False
    assert recovered.attrs.pop("pid") != first.attrs["pid"]
    assert recovered.attrs.pop("keep") is True
    xr.testing.assert_identical(recovered, data)


@pytest.mark.parametrize("packaged", [False, True])
def test_worker_installs_import_context_before_loading_operands(
    tmp_path, monkeypatch, recorded_worker_owner, packaged
):
    import dask.array as da

    selected = tmp_path / "selected"
    selected.mkdir()
    for directory, scale in ((selected, 2), (tmp_path, 7)):
        (directory / "operand_calibration.py").write_text(
            "import xarray as xr\n"
            "KEEP = xr.get_options()['keep_attrs']\n"
            f"def calibrate(block):\n    return block * {scale}\n"
        )
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend("")
    monkeypatch.syspath_prepend(str(selected))
    if packaged:
        import multiprocessing.process

        # Match PyInstaller's multiprocessing runtime hook.
        monkeypatch.setattr(multiprocessing.process, "ORIGINAL_DIR", None)
        _use_packaged_worker_entry(monkeypatch)
    script = tmp_path / "routine.py"
    script.write_text(
        "import xarray as xr\nfrom erlab.extensions import routine\n"
        "import operand_calibration\n"
        "@routine()\ndef observe(data: xr.DataArray) -> xr.DataArray:\n"
        "    return data.compute().assign_attrs(keep=operand_calibration.KEEP)\n"
    )
    with xr.set_options(keep_attrs=True):
        import operand_calibration

        try:
            values = da.ones(1, chunks=1).map_blocks(operand_calibration.calibrate)
            result = run_routine(
                xr.DataArray(values, name="signal"),
                script=script,
                routine_id="observe",
                execution_options={"keep_attrs": False},
            )
            xr.testing.assert_identical(
                result, xr.DataArray([2.0], name="signal", attrs={"keep": False})
            )
        finally:
            sys.modules.pop("operand_calibration", None)


def test_deferred_routine_keeps_original_import_path_and_directory(
    tmp_path, monkeypatch, recorded_worker_owner
):
    script = tmp_path / "routine.py"
    script.write_text(
        """import xarray as xr
from erlab.extensions import routine
from lab_gain import calibrate

@routine()
def apply_gain(data: xr.DataArray) -> xr.DataArray:
    chunks = data.chunk({"x": 1})
    return chunks.copy(data=chunks.data.map_blocks(calibrate, dtype=chunks.dtype))

@routine()
def read(data: xr.DataArray) -> xr.DataArray:
    return data.compute()
"""
    )
    signal = xr.DataArray([2, 3], dims="x", name="signal")

    def submit(data, routine_id):
        return run_routine(
            data, script=script, routine_id=routine_id, execution_options={}
        )

    results = []
    for directory, gain, offset in (("first", 2, 1), ("second", 7, 10)):
        location = tmp_path / directory
        location.mkdir()
        helpers = location / "helpers"
        helpers.mkdir()
        (helpers / "lab_gain.py").write_text(
            "from pathlib import Path\n"
            "def calibrate(block):\n"
            f"    return block * {gain} + int(Path('offset').read_text())\n"
        )
        (location / "offset").write_text(str(offset))
        monkeypatch.chdir(location)
        monkeypatch.syspath_prepend(str(helpers))
        result = submit(signal, "apply_gain")
        expected = signal * gain + offset
        xr.testing.assert_identical(result.compute(), expected)
        results.append((result, expected))

    first, expected = results[0]
    # The cached call and a nested request must both use the original helper.
    xr.testing.assert_identical(first.compute(), expected)
    xr.testing.assert_identical(submit(first, "read"), expected)


def test_forked_process_starts_its_own_worker(recorded_worker_owner):
    import multiprocessing
    import os
    import socket
    from concurrent.futures import ThreadPoolExecutor

    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("requires POSIX fork")

    from erlab._provenance._settings import ExecutionSettings
    from erlab.extensions import _routine

    context = _routine.WorkerContext.capture(ExecutionSettings.capture())

    def wait_for_release(port):
        import os
        import socket

        with socket.create_connection(("127.0.0.1", port), timeout=20) as connection:
            connection.recv(1)
        return os.getpid()

    def run_child(result_pipe):
        result_pipe.send(_routine.routine_processes.run(context, os.getpid))
        _routine.routine_processes._close_unowned()

    fork = multiprocessing.get_context("fork")
    with socket.socket() as listener, ThreadPoolExecutor(1) as pool:
        listener.bind(("127.0.0.1", 0))
        listener.settimeout(20)
        listener.listen()
        parent = pool.submit(
            recorded_worker_owner.run,
            context,
            wait_for_release,
            listener.getsockname()[1],
        )
        with listener.accept()[0] as connection:
            receive, send = fork.Pipe(duplex=False)
            child = fork.Process(target=run_child, args=(send,))
            child.start()
            send.close()
            try:
                connection.sendall(b"x")
                parent_pid = parent.result(timeout=20)
                assert receive.poll(20)
                assert receive.recv() != parent_pid
                child.join(10)
                assert child.exitcode == 0
                assert recorded_worker_owner.run(context, os.getpid) == parent_pid
            finally:
                if child.is_alive():
                    child.terminate()
                    child.join(10)
                receive.close()


def test_recorded_extension_computes_on_distributed_workers(
    tmp_path: pathlib.Path,
) -> None:
    from distributed import Client, LocalCluster

    script = tmp_path / "distributed_routine.py"
    script.write_text(
        """import numpy as np
import xarray as xr
from erlab.extensions import routine

def offset(block):
    print("computing block")
    return block + int(xr.get_options()["keep_attrs"])

@routine()
def calculate(data: xr.DataArray) -> xr.DataArray:
    chunks = data.chunk({"x": 2})
    return chunks.copy(data=chunks.data.map_blocks(offset, dtype=chunks.dtype))
"""
    )
    data = xr.DataArray(np.arange(4), dims="x")
    result = run_routine(
        data,
        script=script,
        routine_id="calculate",
        execution_options={"keep_attrs": True},
    )
    with (
        LocalCluster(
            n_workers=1,
            threads_per_worker=2,
            dashboard_address=":0",
            scheduler_kwargs={"dashboard": False},
        ) as cluster,
        Client(cluster),
        xr.set_options(keep_attrs=False),
    ):
        xr.testing.assert_identical(result.compute(), data + 1)


def test_recorded_extension_preserves_distributed_task_annotations(tmp_path):
    from distributed import Client, LocalCluster

    script = tmp_path / "retry.py"
    script.write_text(
        """from pathlib import Path
import dask
import dask.array as da
import numpy as np
import xarray as xr
from erlab.extensions import routine

def transient(log):
    path = Path(log)
    if not path.exists():
        path.touch()
        raise OSError("temporary read failure")
    return np.array([42])

@routine()
def read(data: xr.DataArray, log: str) -> xr.DataArray:
    with dask.annotate(retries=lambda key: int(key.startswith("transient-"))):
        task = dask.delayed(transient)(log)
    with dask.annotate(priority=7):
        values = da.from_delayed(task, shape=(1,), dtype=int)
    return xr.DataArray(values, name="counts")
"""
    )
    with (
        LocalCluster(
            n_workers=1,
            threads_per_worker=1,
            processes=False,
            dashboard_address=":0",
            scheduler_kwargs={"dashboard": False},
        ) as cluster,
        Client(cluster) as client,
    ):
        for label, options in (("direct", None), ("recorded", {})):
            marker = tmp_path / label
            result = run_routine(
                xr.DataArray(0),
                script=script,
                routine_id="read",
                parameters={"log": str(marker)},
                execution_options=options,
            )
            graph = result.data.dask
            culled = graph.cull(result.data.__dask_keys__())
            assert not marker.exists()
            for candidate in (graph, culled):
                assert sorted(
                    sorted(layer.annotations)
                    for layer in candidate.layers.values()
                    if layer.annotations
                ) == [["priority"], ["retries"]]
                retried = next(
                    layer
                    for layer in candidate.layers.values()
                    if "retries" in layer.annotations
                )
                assert [retried.annotations["retries"](key) for key in retried] == [1]
            actual = client.compute(result, optimize_graph=False).result(timeout=30)
            xr.testing.assert_identical(actual, xr.DataArray([42], name="counts"))
            assert marker.exists()


def test_partial_settings_do_not_leak_between_routine_calls(
    tmp_path, recorded_worker_owner
):
    script = tmp_path / "options.py"
    script.write_text(
        """import os
import xarray as xr
from erlab.extensions import routine

join = xr.get_options()["arithmetic_join"]

@routine()
def measure(data: xr.DataArray) -> xr.DataArray:
    xr.set_options(arithmetic_join="outer")
    return data.assign_attrs(pid=os.getpid(), join=join)
"""
    )

    def measure():
        return run_routine(
            xr.DataArray([1]),
            script=script,
            routine_id="measure",
            execution_options={"keep_attrs": True},
        )

    with xr.set_options(arithmetic_join="inner"):
        first, second = measure(), measure()
        assert first.attrs["pid"] == second.attrs["pid"]
        assert first.attrs["join"] == second.attrs["join"] == "inner"
    with xr.set_options(arithmetic_join="exact"):
        assert measure().attrs["join"] == "exact"
        assert xr.get_options()["arithmetic_join"] == "exact"


def test_recorded_options_apply_to_imported_extension_helpers(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "lab_keep_attrs.py").write_text(
        'import xarray as xr\nKEEP = xr.get_options()["keep_attrs"]\n'
        "def offset(block):\n    return block + int(KEEP)\n"
    )
    script = tmp_path / "settings.py"
    script.write_text(
        "import xarray as xr\nfrom erlab.extensions import routine\n"
        "from lab_keep_attrs import KEEP, offset\n"
        "@routine()\ndef calculate(data: xr.DataArray) -> xr.DataArray:\n"
        "    chunks = data.chunk({'x': 1})\n"
        "    values = chunks.data.map_blocks(offset, dtype=chunks.dtype)\n"
        "    return chunks.copy(data=values).assign_attrs(imported=KEEP)\n"
    )
    data = xr.DataArray([0], dims="x")
    results = []
    for keep_attrs in (True, False):
        result = run_routine(
            data,
            script=script,
            routine_id="calculate",
            execution_options={"keep_attrs": keep_attrs},
        )
        assert result.attrs["imported"] is keep_attrs
        assert "lab_keep_attrs" not in sys.modules
        results.append(result)
    # A new interpreter must import the deferred helper with its original settings.
    from erlab.extensions import _routine

    _routine.routine_processes._close_unowned()
    for keep_attrs, result in zip((True, False), results, strict=True):
        with xr.set_options(keep_attrs=not keep_attrs):
            assert result.compute().item() == int(keep_attrs)
            assert "lab_keep_attrs" not in sys.modules


def test_combined_deferred_routines_reuse_each_context(
    tmp_path, monkeypatch, recorded_worker_owner
):
    from erlab.extensions._subprocess import SubprocessWorker

    script = tmp_path / "combine.py"
    script.write_text(
        """import xarray as xr
from erlab.extensions import routine

def offset(block):
    return block + int(xr.get_options()["keep_attrs"])

@routine()
def process(data: xr.DataArray) -> xr.DataArray:
    return data.copy(data=data.data.map_blocks(offset, dtype=data.dtype))
"""
    )
    starts = []
    start = SubprocessWorker._start

    def record(worker):
        starts.append(worker)
        start(worker)

    monkeypatch.setattr(SubprocessWorker, "_start", record)
    data = xr.DataArray(np.arange(32), dims="x")
    for chunks in (8, 2):
        left, right = (
            run_routine(
                data.chunk(x=chunks),
                script=script,
                routine_id="process",
                execution_options={"keep_attrs": keep},
            )
            for keep in (False, True)
        )
        combined = (left + right).compute(scheduler="threads", num_workers=2)
        xr.testing.assert_equal(combined, 2 * data + 1)
        assert len(starts) == 2


def test_interleaved_settings_evict_only_the_idle_least_recent_worker(
    recorded_worker_owner,
):
    import os

    import psutil

    from erlab._provenance._settings import ExecutionSettings
    from erlab.extensions._subprocess import WorkerContext

    def pid(join):
        context = WorkerContext.capture(
            ExecutionSettings.from_options({"arithmetic_join": join})
        )
        return recorded_worker_owner.run(context, os.getpid)

    first, second = pid("inner"), pid("outer")
    assert first != second
    assert pid("inner") == first
    third = pid("exact")
    assert not psutil.pid_exists(second)
    assert pid("inner") == first
    assert pid("outer") != second
    assert not psutil.pid_exists(third)


@pytest.mark.parametrize("interrupted", [False, True], ids=["short-write", "error"])
def test_worker_partial_transfer(
    recorded_worker_owner, tmp_path, monkeypatch, interrupted
):
    import errno
    import os
    import socket

    from erlab._provenance._settings import ExecutionSettings
    from erlab.extensions._subprocess import WorkerContext

    context = WorkerContext.capture(ExecutionSettings.capture())
    if sys.platform == "darwin":
        # Start at the high water mark of a busy connection.
        accept = socket.socket.accept

        def large_buffer(listener):
            channel, address = accept(listener)
            channel.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 2 * 1024 * 1024)
            return channel, address

        monkeypatch.setattr(socket.socket, "accept", large_buffer)
    pid = recorded_worker_owner.run(context, os.getpid)
    send = socket.socket.send
    writes = []

    def limited(sock, buffer, *args):
        size = memoryview(buffer).nbytes
        if size >= 8192:
            writes.append(size)
            if sys.platform == "darwin":
                assert (
                    sock.getsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF) <= 1024 * 1024
                )
            if len(writes) == 1:
                sent = send(sock, buffer[:4093], *args)
                if interrupted:
                    # The sender does not know how many bytes arrived.
                    raise OSError(errno.ENOBUFS, "No buffer space available")
                return sent
        return send(sock, buffer, *args)

    calls = tmp_path / "calls"

    def calculate(data):
        with calls.open("a") as stream:
            stream.write("called\n")
        return -data

    source = np.arange(512 * 1024, dtype="f8").reshape(512, -1).T
    with monkeypatch.context() as patch:
        patch.setattr(socket.socket, "send", limited)
        if interrupted:
            with pytest.raises(
                OSError, check=lambda error: error.errno == errno.ENOBUFS
            ):
                recorded_worker_owner.run(context, calculate, source)
            assert not calls.exists()
            assert len(writes) == 1
        else:
            result = recorded_worker_owner.run(context, calculate, source)
            np.testing.assert_array_equal(result, -source)
            assert calls.read_text().splitlines() == ["called"]
            assert len(writes) > 1
    assert max(writes) <= 1024 * 1024
    next_pid = recorded_worker_owner.run(context, os.getpid)
    assert (next_pid != pid) is interrupted


def test_cancellable_worker_with_high_socket_number(recorded_worker_owner, monkeypatch):
    import os
    import socket

    from erlab._provenance._settings import ExecutionSettings
    from erlab.extensions._subprocess import WorkerContext

    fcntl = pytest.importorskip("fcntl")
    resource = pytest.importorskip("resource")
    limit, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    if limit != resource.RLIM_INFINITY and limit <= 1024:
        pytest.skip("The process cannot open a descriptor above 1023")

    accept = socket.socket.accept

    def accept_high_socket(listener):
        # Reproduce a busy Manager without opening a thousand files.
        channel, address = accept(listener)
        with channel:
            fd = fcntl.fcntl(channel, fcntl.F_DUPFD, 1024)
        return socket.socket(fileno=fd), address

    monkeypatch.setattr(socket.socket, "accept", accept_high_socket)
    context = WorkerContext.capture(ExecutionSettings.capture())
    pid = recorded_worker_owner.run(context, os.getpid, cancelled=lambda: False)
    assert pid != os.getpid()
    assert recorded_worker_owner.run(context, os.getpid) == pid


def test_worker_start_timeout_retires_child_and_allows_retry(tmp_path, monkeypatch):
    import os

    import psutil

    from erlab._provenance._settings import ExecutionSettings
    from erlab.extensions import _routine, _subprocess

    marker = tmp_path / "pid"
    command = [
        sys.executable,
        "-S",
        "-c",
        "import os, pathlib, sys, time\n"
        "pathlib.Path(sys.argv[1]).write_text(str(os.getpid()))\n"
        "time.sleep(60)",
        str(marker),
    ]
    context = _subprocess.WorkerContext.capture(ExecutionSettings.capture())
    owner = _routine.RoutineProcesses()
    try:
        with monkeypatch.context() as patch:
            patch.setattr(_subprocess, "_STARTUP_SECONDS", 1)
            patch.setattr(_subprocess, "_worker_command", lambda: command)
            with pytest.raises(ExtensionExecutionError, match="startup timeout"):
                owner.run(context, os.getpid)
        assert not psutil.pid_exists(int(marker.read_text()))
        assert owner.run(context, os.getpid) != os.getpid()
    finally:
        owner._close_unowned()


def test_recorded_worker_expires_after_the_last_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os
    import time

    import psutil

    from erlab._provenance._settings import ExecutionSettings
    from erlab.extensions import _subprocess

    monkeypatch.setattr(_subprocess, "_IDLE_SECONDS", 0.5)
    context = _subprocess.WorkerContext.capture(ExecutionSettings.capture())
    worker = _subprocess.SubprocessWorker(context)
    try:
        pid = worker.run(os.getpid)
        child = psutil.Process(pid)
        # The first idle deadline passes during a calculation.
        worker.run(time.sleep, 0.75)
        assert worker.run(os.getpid) == pid
        child.wait(timeout=10)
        assert worker.run(os.getpid) != pid
    finally:
        worker.close()


@pytest.mark.parametrize(
    ("at_import", "error"),
    [(True, erlab.extensions.ExtensionImportError), (False, ExtensionExecutionError)],
)
def test_recorded_script_can_stop_without_exiting_the_caller(
    tmp_path, at_import, error
):
    path = tmp_path / "stop.py"
    path.write_text(
        "import xarray as xr\nfrom erlab.extensions import routine\n"
        + ("raise SystemExit(3)\n" if at_import else "")
        + "@routine()\ndef stop(data: xr.DataArray) -> xr.DataArray:\n"
        "    raise KeyboardInterrupt\n"
    )
    with pytest.raises(error, match="stopped"):
        run_routine(
            xr.DataArray([1]), script=path, routine_id="stop", execution_options={}
        )


def test_nested_recorded_call_computes_deferred_input_in_same_interpreter(tmp_path):
    path = tmp_path / "nested.py"
    path.write_text(
        "import os\nimport xarray as xr\n"
        "from erlab.extensions import routine, run_routine\n"
        "@routine()\ndef child(data: xr.DataArray) -> xr.DataArray:\n"
        "    value = data + int(xr.get_options()['keep_attrs'])\n"
        "    return value.assign_attrs(child=os.getpid())\n"
        "@routine()\ndef parent(data: xr.DataArray) -> xr.DataArray:\n"
        "    answer = run_routine(data.chunk({'x': 2}), script=__file__, "
        "routine_id='child', "
        "execution_options={'keep_attrs': True})\n"
        "    return answer.compute().assign_attrs(parent=os.getpid())\n"
    )
    data = xr.DataArray(np.arange(4), dims="x")
    with xr.set_options(keep_attrs=False):
        result = run_routine(
            data,
            script=path,
            routine_id="parent",
            execution_options={"keep_attrs": True},
        )
    assert result.attrs.pop("child") == result.attrs.pop("parent")
    xr.testing.assert_identical(result, data + 1)


def test_unserializable_input_retires_worker_and_next_request_succeeds(
    recorded_echo_script, recorded_worker_owner
):
    import threading

    def run(data):
        return run_routine(
            data,
            script=recorded_echo_script,
            routine_id="echo",
            execution_options={"keep_attrs": True},
        )

    data = xr.DataArray([1, 2])
    first = run(data)
    with pytest.raises(TypeError, match="pickle"):
        run(data.assign_attrs(lock=threading.Lock()))
    recovered = run(data)
    assert recovered.attrs.pop("pid") != first.attrs["pid"]
    assert recovered.attrs.pop("keep") is True
    xr.testing.assert_identical(recovered, data)


def test_packaged_daemon_runs_a_recorded_routine(recorded_echo_script, monkeypatch):
    import multiprocessing
    import os

    from joblib.externals.loky import wrap_non_picklable_objects

    from erlab.extensions import _subprocess

    _use_packaged_worker_entry(monkeypatch)
    command = _subprocess._worker_command()

    @wrap_non_picklable_objects
    def run_in_packaged_daemon(path, worker_command):
        # A spawned daemon imports the installed library independently of pytest.
        assert multiprocessing.current_process().daemon
        with pytest.MonkeyPatch.context() as context:
            context.setattr(_subprocess, "_worker_command", lambda: worker_command)
            result = run_routine(
                xr.DataArray([2]), script=path, routine_id="echo", execution_options={}
            )
            return os.getpid(), result.attrs["pid"], result.item()

    with multiprocessing.get_context("spawn").Pool(1) as pool:
        caller, worker, value = pool.apply_async(
            run_in_packaged_daemon, (recorded_echo_script, command)
        ).get(timeout=30)
    assert worker != caller
    assert value == 2


def test_manager_can_acquire_worker_while_last_owner_closes(tmp_path, monkeypatch):
    import os
    import socket
    import threading
    from concurrent.futures import CancelledError, ThreadPoolExecutor

    import psutil

    from erlab.extensions import _routine

    path = tmp_path / "background.py"
    path.write_text(
        """import os
import socket
import threading
import xarray as xr
from erlab.extensions import routine

@routine()
def background(data: xr.DataArray, port: int = 0) -> xr.DataArray:
    if port:
        with socket.create_connection(("127.0.0.1", port), timeout=20) as peer:
            peer.recv(1)
        event = threading.Event()
        threading.Thread(target=event.wait, args=(30,), daemon=False).start()
    return data.assign_attrs(pid=os.getpid())
"""
    )
    owner = _routine.RoutineProcesses()
    monkeypatch.setattr(_routine, "routine_processes", owner)
    finished = threading.Event()
    close_unowned = owner._close_unowned

    def observe_close():
        close_unowned()
        finished.set()

    monkeypatch.setattr(owner, "_close_unowned", observe_close)

    def submit(port=0):
        return run_routine(
            xr.DataArray([3]),
            script=path,
            routine_id="background",
            execution_options={},
            parameters={"port": port},
        )

    from erlab._provenance._settings import ExecutionSettings

    owner.acquire()
    try:
        with socket.socket() as listener, ThreadPoolExecutor(max_workers=2) as executor:
            listener.bind(("127.0.0.1", 0))
            listener.settimeout(20)
            listener.listen()
            job = executor.submit(submit, listener.getsockname()[1])
            with listener.accept()[0] as peer:
                # A queued cancellation must not stop the running request.
                context = _routine.WorkerContext.capture(ExecutionSettings.capture())
                with pytest.raises(CancelledError):
                    executor.submit(
                        owner.run, context, os.getpid, cancelled=lambda: True
                    ).result(timeout=5)
                # The foreground command must finish before it can release
                # the background job, even with identical recorded options.
                foreground = executor.submit(
                    _routine.run_stored_python, context.settings, os.getpid
                ).result(timeout=10)
                with xr.set_options(keep_attrs=not xr.get_options()["keep_attrs"]):
                    other = executor.submit(submit).result(timeout=10)
                owner.release()
                owner.acquire()
                peer.sendall(b"x")
            result = job.result(timeout=20)
        assert finished.wait(10)
        child = psutil.Process(result.attrs["pid"])
        other_child = psutil.Process(other.attrs["pid"])
        assert other_child.pid != child.pid
        assert foreground != child.pid
        assert submit().attrs["pid"] == child.pid
        assert result.item() == 3
    finally:
        owner.release()
    # The final release must also stop a user thread that outlives the routine.
    for process in (child, other_child):
        process.wait(timeout=10)
        assert not process.is_running()


def test_deferred_extension_graph_can_be_saved_and_run_without_its_script(tmp_path):
    import pickle

    import dask
    from dask.highlevelgraph import HighLevelGraph

    path = tmp_path / "deferred.py"
    path.write_text(
        """import dask.array as da
import xarray as xr
from erlab.extensions import routine

def counts(values):
    return values + int(xr.get_options()["keep_attrs"])

@routine()
def spectrum(data: xr.DataArray) -> xr.DataArray:
    graph = {}
    for index, values in enumerate((data.values[:2], data.values[2:])):
        seed = (17, index)
        graph[seed] = values
        graph["signal", index] = (counts, seed)
    result = da.Array(graph, "signal", ((2, 2),), dtype=data.dtype)
    return data.copy(data=result)
"""
    )
    data = xr.DataArray([1, 3, 5, 7], dims="x")
    recorded = run_routine(
        data, script=path, routine_id="spectrum", execution_options={"keep_attrs": True}
    )
    path.unlink()
    graph = recorded.data.__dask_graph__()
    (layer,) = graph.layers.values()
    assert len(graph) == 4
    assert not layer.is_materialized()
    output = recorded.data.__dask_keys__()[0]
    # A scheduler may request only keys from its merged graph, then serialize
    # the materialized tasks for later execution.
    unrelated = ("other", 0)
    merged = HighLevelGraph.merge(
        graph, HighLevelGraph({"other": {unrelated: 99}}, {"other": set()})
    )
    selected = merged.cull({unrelated, output})
    tasks = pickle.loads(pickle.dumps(selected.to_dict()))
    assert not layer.is_materialized()
    assert len(tasks) == 3  # One source, the selected chunk and the unrelated value.
    with xr.set_options(keep_attrs=False):
        values, other = dask.get(tasks, [output, unrelated])
    np.testing.assert_array_equal(values, [2, 4])
    assert other == 99
