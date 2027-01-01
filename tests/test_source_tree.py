"""import-linter reads each module that Python can import from under src, and sees what each imports from the package."""

from __future__ import annotations

import ast
import contextlib
import inspect
import os
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path

SRC = Path(__file__).parents[1] / "src"


def _unread(src: Path) -> list[str]:
    """Return the modules under ``src`` that import-linter does not read, though Python imports them.

    It reads the ``.py`` files of gwmock_signal, but neither a compiled module nor anything in or below a folder
    without ``__init__.py``. Of a module and a package of the same name it reads the module, and Python imports the package.
    A module beside gwmock_signal could replace import-linter itself, since the commit hook runs it in ``src``.
    """
    unread = []
    for folder, _, names in os.walk(src, followlinks=True):
        parts = Path(folder).relative_to(src).parts
        packages = [src.joinpath(*parts[: end + 1]) for end in range(len(parts))]
        is_read = parts[:1] == ("gwmock_signal",) and all((package / "__init__.py").is_file() for package in packages)
        for name in names:
            # None for a data file. The files that Python caches in __pycache__, such as a.cpython-313.pyc, have a dot
            # left in the name, so no import statement reaches them.
            module = inspect.getmodulename(name)
            if not module or not module.isidentifier():
                continue
            is_hidden_by_module = name == "__init__.py" and Path(f"{folder}.py").is_file()
            if not is_read or not name.endswith(".py") or is_hidden_by_module:
                unread.append("/".join((*parts, name)))
    return sorted(unread)


def test_import_linter_reads_each_module_under_src():
    """Neither a folder without ``__init__.py``, nor a compiled module, nor a name used twice hides a module from it."""
    assert _unread(SRC) == []


def test_modules_that_import_linter_does_not_read_are_found(tmp_path):
    """Whatever Python can import and import-linter does not read is found, and nothing else is."""
    src = tmp_path / "src"
    compiled = f"gwmock_signal/compiled{EXTENSION_SUFFIXES[0]}"
    unread = [
        "gwmock_signal/__pycache__/source.py",
        "gwmock_signal/bytecode.pyc",
        compiled,
        "gwmock_signal/linked/module.py",
        "gwmock_signal/outer/inner/__init__.py",
        "gwmock_signal/part/bytecode.pyc",
        "gwmock_signal/part/module.py",
        "gwmock_signal/seen/nested/module.py",
        "gwmock_signal/twin/__init__.py",
        "importlinter/__init__.py",
        "sitecustomize.py",
    ]
    read_or_no_module = [
        "gwmock_signal/__init__.py",
        "gwmock_signal/__pycache__/module.cpython-313.pyc",
        "gwmock_signal/data_files/table.txt",
        "gwmock_signal/module.py",
        "gwmock_signal/seen/__init__.py",
        "gwmock_signal/seen/module.py",
        "gwmock_signal/twin.py",
        "gwmock_signal/twin/module.py",
        "gwmock_signal.egg-info/PKG-INFO",
    ]
    (tmp_path / "elsewhere").mkdir()
    (src / "gwmock_signal").mkdir(parents=True)
    # Windows may refuse to make the link. The loop below then makes a plain folder, which is unread as well.
    with contextlib.suppress(OSError):
        (src / "gwmock_signal/linked").symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    for name in unread + read_or_no_module:
        (src / name).parent.mkdir(parents=True, exist_ok=True)
        (src / name).touch()

    assert _unread(src) == sorted(unread)


def _imports_from_the_package_itself(src: Path) -> list[str]:
    """Return the import statements that take something other than a module from ``gwmock_signal`` itself.

    Its ``__init__.py`` finds the public names when they are used, so import-linter sees no import of the part that
    defines them.
    """
    package = src / "gwmock_signal"
    found = []
    for path in sorted(package.rglob("*.py", recurse_symlinks=True)):
        depth = len(path.relative_to(package).parts)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names if alias.name == "gwmock_signal" or alias.asname is None]
                names = [name for name in names if name.split(".")[0] == "gwmock_signal"]
            elif isinstance(node, ast.ImportFrom) and (
                (node.level == 0 and node.module == "gwmock_signal") or (node.level == depth and node.module is None)
            ):
                modules = {entry.stem for entry in package.iterdir() if entry.is_dir() or entry.suffix == ".py"}
                names = [alias.name for alias in node.names if alias.name not in modules]
            found += [f"{path.relative_to(src).as_posix()}:{node.lineno} {name}" for name in names]
    return found


def test_no_module_imports_a_public_name_from_the_package_itself():
    """Each import inside the package names the module that defines what it takes, so that import-linter sees it."""
    assert _imports_from_the_package_itself(SRC) == []


def test_imports_from_the_package_itself_are_found(tmp_path):
    """Each form that reaches a public name through the package is found, and the import of a module is not."""
    (tmp_path / "gwmock_signal/part").mkdir(parents=True)
    (tmp_path / "gwmock_signal/module.py").write_text("from . import Name, part\nfrom .part import Name\n")
    (tmp_path / "gwmock_signal/part/__init__.py").write_text(
        "import gwmock_signal\nimport gwmock_signal.module\nimport gwmock_signal.module as other\n"
        "from gwmock_signal import Name, module\nfrom gwmock_signal.module import Name\n"
    )
    (tmp_path / "gwmock_signal/part/deep.py").write_text("from .. import Name, module\nfrom . import Other\n")
    (tmp_path / "gwmock_signal/star.py").write_text("from gwmock_signal import *\n")
    (tmp_path / "elsewhere").mkdir()
    # Windows may refuse to make the link. The module is then in a plain folder, where it is found as well.
    with contextlib.suppress(OSError):
        (tmp_path / "gwmock_signal/linked").symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    (tmp_path / "gwmock_signal/linked").mkdir(exist_ok=True)
    (tmp_path / "gwmock_signal/linked/module.py").write_text("from gwmock_signal import Name\n")

    assert _imports_from_the_package_itself(tmp_path) == [
        "gwmock_signal/linked/module.py:1 Name",
        "gwmock_signal/module.py:1 Name",
        "gwmock_signal/part/__init__.py:1 gwmock_signal",
        "gwmock_signal/part/__init__.py:2 gwmock_signal.module",
        "gwmock_signal/part/__init__.py:4 Name",
        "gwmock_signal/part/deep.py:1 Name",
        "gwmock_signal/star.py:1 *",
    ]
