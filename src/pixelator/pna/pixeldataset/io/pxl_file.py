"""Pxl file abstraction for pixeldatasets.

A null pxl file is a valid pxl file that represents an empty sample produced
by a recoverable, data-caused failure. Its ``metadata`` JSON sets ``null`` to
true and stores a ``null_reason`` string. Downstream steps copy that file
instead of treating the empty sample as a software bug.

Copyright © 2025 Pixelgen Technologies AB.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import TYPE_CHECKING

import duckdb

from pixelator.common.duckdb_utils import connect_duckdb, duckdb_escape_literal
from pixelator.common.exceptions import PixelatorBaseException
from pixelator.pna.config.panel import PNAAntibodyPanel
from pixelator.pna.config.panel.tables import read_panel_table_frames

if TYPE_CHECKING:
    from collections.abc import Mapping

PXL_FILE_MANDATOR_TABLES = [
    "__adata__X",
    "__adata__var",
    "__adata__obs",
    "edgelist",
]

# Should this be a "metadata" be a mandatory table?
PXL_FILE_ADATA_TABLES = ["__adata__X", "__adata__var", "__adata__obs", "__adata__uns"]
PXL_FILE_OTHER_TABLES = ["edgelist", "metadata", "layouts", "proximity"]

# obsm keys computed from X on read. They are never stored, as they would go stale
# whenever X is rebuilt.
DERIVED_OBSM_KEYS = frozenset({"clr", "log1p"})

# The name a pxl file is attached under by connect_pxl_file.
_PXL_DATABASE = "pxl"


class NullPxlFileError(PixelatorBaseException):
    """Raised when a reader is asked to open a null pxl file.

    A null file means an upstream step produced no usable data for the sample.
    The stored reason is included in the message and on ``reason``.

    Attributes:
        path: Path of the null pxl file.
        reason: Why the upstream step produced no usable data.
    """

    def __init__(self, path: Path, reason: str) -> None:
        """Initialize the error.

        Args:
            path: Path of the null pxl file.
            reason: Why the file is null.
        """
        self.path = Path(path)
        self.reason = reason
        super().__init__(
            f"{self.path} is a null pxl file: an upstream step produced no usable "
            f"data for this sample. Reason: {reason}"
        )


class UnsafePxlFileError(PixelatorBaseException, ValueError):
    """Raised when a pxl file defines views, macros or triggers.

    A pxl file stores its data in tables. A view, macro or trigger in it is SQL
    written by whoever made the file, and DuckDB would run it with the user's
    access to local files, so such a file is refused before any of its objects is
    used.

    Attributes:
        path: Path of the refused pxl file.
        objects: The views, macros and triggers found in it.
    """

    def __init__(self, path: Path, objects: list[str]) -> None:
        """Initialize the error.

        Args:
            path: Path of the refused pxl file.
            objects: The views, macros and triggers found in it.
        """
        self.path = Path(path)
        self.objects = objects
        super().__init__(
            f"{self.path} is not a valid pxl file: it defines views, macros "
            f"or triggers ({', '.join(objects)}). Pxl files may only store tables."
        )


def check_pxl_catalogs(
    connection: duckdb.DuckDBPyConnection,
    databases: Mapping[str, Path],
) -> None:
    """Refuse attached pxl files whose catalogs define views, macros or triggers.

    Checks all attached ``databases`` (``database_name -> path``) in a single
    scan of DuckDB's schema-qualified system catalog functions, avoiding one
    full built-in function catalog scan per attached file.

    Args:
        connection: The connection the files are attached on.
        databases: Mapping from attached DuckDB database name to file path.

    Raises:
        UnsafePxlFileError: If any attached file defines a view, a macro or a
            trigger, reporting that offending file's path and objects.
    """
    if not databases:
        return
    # Catalog functions are schema-qualified so a macro in a database cannot
    # shadow them.
    params = {"databases": list(databases)}
    views = connection.execute(
        "SELECT database_name, schema_name, view_name "
        "FROM system.main.duckdb_views() "
        "WHERE database_name IN (SELECT UNNEST($databases))",
        params,
    ).fetchall()
    macros = connection.execute(
        "SELECT DISTINCT database_name, schema_name, function_name "
        "FROM system.main.duckdb_functions() "
        "WHERE database_name IN (SELECT UNNEST($databases))",
        params,
    ).fetchall()
    triggers = connection.execute(
        "SELECT database_name, schema_name, trigger_name "
        "FROM system.main.duckdb_triggers() "
        "WHERE database_name IN (SELECT UNNEST($databases))",
        params,
    ).fetchall()
    if not views and not macros and not triggers:
        return
    offending: dict[str, list[str]] = {}
    for db_name, schema, name in views:
        offending.setdefault(db_name, []).append(f"view {schema}.{name}")
    for db_name, schema, name in macros:
        offending.setdefault(db_name, []).append(f"macro {schema}.{name}")
    for db_name, schema, name in triggers:
        offending.setdefault(db_name, []).append(f"trigger {schema}.{name}")
    for db_name, path in databases.items():
        if db_name in offending:
            raise UnsafePxlFileError(path, sorted(offending[db_name]))


def check_pxl_catalog(
    connection: duckdb.DuckDBPyConnection,
    path: Path,
    database: str | None = None,
) -> None:
    """Refuse a pxl file whose catalog defines views, macros or triggers.

    Call it on the connection that will query the file, right after the file is
    opened or attached and before any of its objects is read. DuckDB loads the
    catalog when the file is opened, so the objects checked are the ones later
    queries use.

    Args:
        connection: The connection the file is opened or attached on.
        path: Path of the file, for the error message.
        database: The name the file is attached under. Defaults to the
            connection's main database, for a file opened directly.

    Raises:
        UnsafePxlFileError: If the file defines a view, a macro or a trigger.
    """
    if database is not None:
        check_pxl_catalogs(connection, {database: path})
        return
    # Catalog functions are schema-qualified: a macro in the file's own schema
    # would otherwise shadow them when the file is the main database.
    views = connection.execute(
        "SELECT schema_name, view_name FROM system.main.duckdb_views() "
        "WHERE database_name = system.main.current_database()"
    ).fetchall()
    macros = connection.execute(
        "SELECT DISTINCT schema_name, function_name "
        "FROM system.main.duckdb_functions() "
        "WHERE database_name = system.main.current_database()"
    ).fetchall()
    triggers = connection.execute(
        "SELECT schema_name, trigger_name FROM system.main.duckdb_triggers() "
        "WHERE database_name = system.main.current_database()"
    ).fetchall()
    objects = [f"view {schema}.{name}" for schema, name in views]
    objects += [f"macro {schema}.{name}" for schema, name in macros]
    objects += [f"trigger {schema}.{name}" for schema, name in triggers]
    if objects:
        raise UnsafePxlFileError(path, sorted(objects))


def connect_pxl_file(
    path: Path, *, read_only: bool = True
) -> duckdb.DuckDBPyConnection:
    """Open ``path`` with access to other files and the network turned off.

    The file is attached to a private in-memory database instead of being opened
    directly. Connections that open the same file directly share one DuckDB
    instance within a process, and turning off external access applies to the
    whole instance: it would also lock the caller's own connections to the file,
    and make the next connection fail when it sets the spill directory.

    Args:
        path: The pxl file.
        read_only: Whether to open the file in read-only mode.

    Returns:
        A connection with ``path`` as its default database. DuckDB can still
        access files in the spill directory.

    Raises:
        UnsafePxlFileError: If the file defines a view, a macro or a trigger.
    """
    connection = connect_duckdb()
    try:
        options = " (READ_ONLY)" if read_only else ""
        connection.execute(
            f"ATTACH '{duckdb_escape_literal(path)}' AS {_PXL_DATABASE}{options}"
        )
        # After attaching: no file can be attached once this is off.
        connection.execute("SET enable_external_access = false")
        check_pxl_catalog(connection, path, database=_PXL_DATABASE)
        connection.execute(f"USE {_PXL_DATABASE}.main")
    except BaseException:
        connection.close()
        raise
    return connection


class PxlFile:
    """PxlFile represents a a pxl file on disk and provides basic utility methods."""

    def __init__(self, path: Path, sample_name: str | None = None):
        """Initialize the PxlFile."""
        if not path.exists():
            raise FileNotFoundError(f"File {path} does not exist.")

        self.path = path
        self._sample_name = sample_name

    @property
    def sample_name(self) -> str:
        """Return the sample name of the PxlFile."""
        if self._sample_name:
            return self._sample_name
        try:
            return self.metadata()["sample_name"]
        except KeyError:
            raise ValueError(
                f"Could not determine sample name from {self.path} - please provide a sample name."
            )

    def is_pxl_file(self) -> bool:
        """Check if the file is a PXL file.

        Raises:
            UnsafePxlFileError: If the file defines a view, a macro or a trigger.
        """
        with connect_pxl_file(self.path) as con:
            tables = con.sql("SHOW ALL TABLES").to_df()
            return len(
                set(PXL_FILE_MANDATOR_TABLES).intersection(
                    set(tables["name"].to_list())
                )
            ) == len(PXL_FILE_MANDATOR_TABLES)

    def metadata(self) -> dict:
        """Read the metadata from the PXL file."""
        try:
            with connect_pxl_file(self.path) as con:
                metadata = con.execute("SELECT * FROM metadata").fetchone()
                return json.loads(metadata[0]) if metadata else {}
        except duckdb.CatalogException:
            return {}

    def read_panel(self) -> PNAAntibodyPanel | None:
        """Load the antibody panel stored in this file.

        New files are read from the ``panels`` and ``panel_sources`` tables.
        Older files go through
        :class:`~pixelator.pna.pixeldataset.legacy.LegacyPanelAdapter`.

        Returns:
            The panel, or None when the file does not store one.
        """
        # imported here because the legacy package imports this module
        from pixelator.pna.pixeldataset.legacy import LegacyPanelAdapter

        with connect_pxl_file(self.path) as connection:
            frames = read_panel_table_frames(connection)
            if frames is None:
                # Files written before the panel tables existed.
                return LegacyPanelAdapter(connection, file_name=self.path.name).read()
            return PNAAntibodyPanel.from_panel_tables(*frames)

    def is_null_file(self) -> bool:
        """Return True when this file is a null pxl file."""
        return self.metadata().get("null") is True

    def null_reason(self) -> str | None:
        """Return why this file is null, or None when it is not null.

        Returns:
            The stripped reason string, or None.
        """
        if not self.is_null_file():
            return None
        reason = self.metadata().get("null_reason")
        if reason is None:
            return None
        text = str(reason).strip()
        return text or None

    def __repr__(self) -> str:
        """Return a string representation of the PxlFile."""
        return f"PxlFile({self.path})"

    def __str__(self) -> str:
        """Return a string representation of the PxlFile."""
        return f"{self.path}"

    @staticmethod
    def copy_pxl_file(src: PxlFile, target: Path) -> PxlFile:
        """Copy a PxlFile to a new location.

        Args:
            src: The source PxlFile.
            target: The target path.

        Returns:
            The new PxlFile.
        """
        shutil.copy(src.path, target)
        return PxlFile(target)


_EMPTY_NULL_TABLES_SQL = """
CREATE TABLE edgelist (
    umi1 UBIGINT,
    umi2 UBIGINT,
    read_count UINTEGER,
    marker_1 VARCHAR,
    marker_2 VARCHAR,
    component VARCHAR
);
CREATE TABLE "__adata__X" ("index" VARCHAR);
CREATE TABLE "__adata__var" ("index" VARCHAR);
CREATE TABLE "__adata__obs" ("index" VARCHAR);
CREATE TABLE "__adata__uns" (value JSON);
"""


# Fields that identify this null file. A copied source must not overwrite them.
_NULL_PXL_IDENTITY_KEYS = frozenset(
    {"sample_name", "version", "technology", "null", "null_reason"}
)


def write_null_pxl(
    path: Path,
    *,
    sample_name: str,
    reason: str,
    panel_name: str | None = None,
    panel_version: str | None = None,
    source_metadata: dict | None = None,
) -> PxlFile:
    """Write a null pxl file that records why a sample is empty.

    The file contains the mandatory pxl tables (empty) and metadata with
    ``null`` set and a non-empty ``null_reason``. Keys from ``source_metadata``
    other than the file's own identity (sample name, null flag, reason,
    version, technology) are copied through, so panel fields and any other
    reader-facing metadata survive a pass-through.

    Args:
        path: Destination ``.pxl`` path.
        sample_name: Sample the file stands in for.
        reason: Why the sample is null. Must be non-empty.
        panel_name: Antibody panel name, when known. Overrides a copied value.
        panel_version: Antibody panel version, when known. Overrides a copied value.
        source_metadata: Metadata from an upstream null file to carry forward.

    Returns:
        The written null pxl file.

    Raises:
        ValueError: If ``reason`` is empty.
    """
    cleaned_reason = reason.strip()
    if not cleaned_reason:
        raise ValueError("A null pxl file requires a non-empty reason.")

    from pixelator import __version__
    from pixelator.pna.pixeldataset.io.pixel_file_writer import PixelFileWriter

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata: dict[str, object] = {
        "sample_name": sample_name,
        "version": __version__,
        "technology": "single-cell-pna",
        "null": True,
        "null_reason": cleaned_reason,
    }
    if source_metadata:
        for key, value in source_metadata.items():
            if key not in _NULL_PXL_IDENTITY_KEYS and value is not None:
                metadata[key] = value
    if panel_name is not None:
        metadata["panel_name"] = panel_name
    if panel_version is not None:
        metadata["panel_version"] = panel_version

    with PixelFileWriter(path, exits_ok=True) as writer:
        writer.get_connection().execute(_EMPTY_NULL_TABLES_SQL)
        writer.write_metadata(metadata)
    return PxlFile(path, sample_name=sample_name)


def reject_null_pxl(pxl_file: PxlFile) -> None:
    """Raise if ``pxl_file`` is a null pxl file.

    A null file with a reason raises :class:`NullPxlFileError`. A null file
    with no reason is a broken file and raises ``ValueError`` instead, so
    callers cannot treat it as a recoverable data failure.

    Args:
        pxl_file: Pxl file being opened.

    Raises:
        NullPxlFileError: If the file is null and stores a reason.
        ValueError: If the file is null but has no reason.
    """
    if not pxl_file.is_null_file():
        return
    reason = pxl_file.null_reason()
    if not reason:
        raise ValueError(
            f"{pxl_file.path} is a null pxl file but has no reason. "
            "This is not a recoverable data error."
        )
    raise NullPxlFileError(pxl_file.path, reason)
