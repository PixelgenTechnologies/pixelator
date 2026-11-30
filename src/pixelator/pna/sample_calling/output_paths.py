"""Keep sample calling outputs inside their output directory.

Sample names come from the samplesheet and become file names, so they are
restricted to a single path component. Every output file is written into a
private temporary directory inside the output directory and then renamed
onto its final name. A rename replaces the name itself and never follows a
symlink at the destination, so a write cannot land outside the directory.

Copyright © 2025 Pixelgen Technologies AB.
"""

from __future__ import annotations

import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable, Iterator

_FORBIDDEN_CHARACTERS = ("/", "\\", "\0")


def _is_single_path_component(name: str) -> bool:
    return name not in ("", ".", "..") and not any(
        char in name for char in _FORBIDDEN_CHARACTERS
    )


def check_sample_name(name: object) -> str:
    """Return ``name`` as a string if it is safe to use in an output file name.

    Args:
        name: A sample name, typically read from the samplesheet.

    Returns:
        The sample name as a string.

    Raises:
        ValueError: If the name is empty, ``.`` or ``..``, absolute, or
            contains a path separator or a NUL character.
    """
    text = str(name)
    if not _is_single_path_component(text):
        raise ValueError(
            f"The sample name {text!r} is not allowed. Sample names are used as "
            "file names and must not be empty, '.' or '..', be an absolute path, "
            "or contain '/', '\\' or NUL characters. Please edit your samplesheet "
            "to use a different sample name."
        )
    return text


def check_sample_names(names: Iterable[object]) -> None:
    """Raise if any of ``names`` is not a safe sample name.

    Args:
        names: Sample names, typically the samplesheet ``sample`` column.

    Raises:
        ValueError: If any name is rejected by :func:`check_sample_name`.
    """
    for name in names:
        check_sample_name(name)


class SampleCallingOutputDir:
    """An existing output directory that sample calling writes files into.

    The directory is resolved once when the object is created. File names
    are checked to be a single path component, and a name that already
    exists as a symlink, or that resolves outside the directory, is refused.
    """

    def __init__(self, path: Path | str):
        """Resolve and remember the output directory.

        Args:
            path: An existing directory.

        Raises:
            NotADirectoryError: If ``path`` is not a directory.
        """
        root = Path(path).resolve(strict=True)
        if not root.is_dir():
            raise NotADirectoryError(f"{root} is not a directory.")
        self.root = root

    def path_for(self, file_name: str) -> Path:
        """Return the path of ``file_name`` inside the output directory.

        Args:
            file_name: Name of the output file.

        Returns:
            The path of the file inside the output directory.

        Raises:
            ValueError: If ``file_name`` is not a single path component, is a
                symlink, or resolves outside the output directory.
        """
        if not _is_single_path_component(file_name):
            raise ValueError(f"{file_name!r} is not a valid output file name.")
        target = self.root / file_name
        if target.is_symlink():
            raise ValueError(
                f"Refusing to write {target}: it is a symlink. Remove it or "
                "choose a different output directory."
            )
        if target.resolve().parent != self.root:
            raise ValueError(
                f"Refusing to write {target}: it resolves outside {self.root}."
            )
        return target

    def check_writable(self, file_names: Iterable[str]) -> None:
        """Raise if any of ``file_names`` would be refused by :meth:`path_for`.

        Args:
            file_names: Names of the output files that will be written.
        """
        for file_name in file_names:
            self.path_for(file_name)

    @contextmanager
    def write(self, file_name: str) -> Iterator[Path]:
        """Yield a fresh path to write to, then move it onto ``file_name``.

        The yielded path is inside a temporary directory that only this
        process created. When the block finishes without an exception the
        file is renamed onto its final name in the output directory, replacing
        a regular file of the same name. Nothing is moved if the block raises.

        Args:
            file_name: Name of the output file.

        Yields:
            The temporary path to write the file to.

        Raises:
            ValueError: If :meth:`path_for` refuses ``file_name``.
        """
        target = self.path_for(file_name)
        with tempfile.TemporaryDirectory(dir=self.root, prefix=".tmp-") as tmp:
            staging = Path(tmp) / file_name
            yield staging
            os.replace(staging, target)
