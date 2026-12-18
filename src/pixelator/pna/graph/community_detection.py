"""Community detection and refinement functions for graph analysis.

Copyright © 2025 Pixelgen Technologies AB.
"""

import multiprocessing
import shutil
import tempfile
import time
from concurrent.futures import as_completed
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import NoReturn

import networkx as nx
import numpy as np
import pandas as pd
import polars as pl
from pixelator_core import run_hybrid_community_detection, run_leiden

from pixelator.common.duckdb_utils import connect_duckdb, duckdb_escape_literal
from pixelator.common.utils import get_process_pool_executor
from pixelator.pna.cli.common import logger
from pixelator.pna.graph.component_recovery_utils import (
    ConnectedComponentException,
    absorb_core1_layer,
    filter_connected_components_by_size,
    filter_edgelist_by_read_count,
    initialize_graph_statistics,
    name_components_with_umi_hashes,
    name_components_with_umi_hashes_from_parquet,
    peel_core1_nodes,
    populate_component_stats_from_hybrid_detection,
    remove_clashing_umis,
    write_hive_partitioned_edgelist_without_out_of_size_bound_components,
)
from pixelator.pna.graph.constants import (
    LEIDEN_RANDOM_SEED,
    MIN_PNA_COMPONENT_SIZE,
)
from pixelator.pna.graph.cycle_analysis import remove_no_cycle_edges
from pixelator.pna.graph.report import GraphStatistics
from pixelator.pna.utils.duckdb_utils import (
    DuckdbPerThreadMemoryError,
    get_single_thread_duckdb_config,
)


@dataclass
class RefinementOptions:
    """Options for refining components."""

    max_edges_to_remove: int | None = 20
    max_edges_to_remove_relative: float | None = None
    leiden_resolution: float = 1.0
    min_component_size_to_prune: int = 1000


@dataclass
class StagedRefinementOptions:
    """Options for refining components at each stage."""

    initial_stage_options: RefinementOptions = field(
        default_factory=lambda: RefinementOptions(
            max_edges_to_remove=None,
            max_edges_to_remove_relative=None,
            leiden_resolution=1.0,
        )
    )
    refinement_stage_options: RefinementOptions = field(
        default_factory=lambda: RefinementOptions(
            max_edges_to_remove=None,
            max_edges_to_remove_relative=None,
            leiden_resolution=0.01,
            min_component_size_to_prune=1000,
        )
    )
    max_component_refinement_depth: int = 1


@dataclass(slots=True)
class MultipletRecoveryStats:
    """Statistics from multiplet recovery."""

    crossing_edges_removed: int = 0
    crossing_edges_removed_in_initial_stage: int = 0
    max_recursion_depth: int = 0


def calculate_post_recovery_component_statistics(
    edgelist_with_components_path: Path,
    component_stats: GraphStatistics,
    discarded_large_components: pl.DataFrame | None = None,
) -> GraphStatistics:
    """Calculate and update graph statistics after multiplet recovery.

    Args:
        edgelist_with_components_path: Path to the edgelist with components in Parquet format.
        component_stats: Graph statistics to be updated.
        discarded_large_components: Components already discarded for being above the upper size
            bound before this point.

    Returns:
        GraphStatistics: Updated graph statistics.
    """
    edgelist = pl.scan_parquet(
        edgelist_with_components_path,
        hive_schema={"component": pl.String},
    )
    node_comp_stats = (
        edgelist.group_by("component").agg(
            (pl.n_unique("umi1") + pl.n_unique("umi2")).alias("n_umi"),
            pl.len().alias("n_edges"),
        )
    ).collect()

    all_component_sizes = node_comp_stats.select(["n_umi", "n_edges"])
    n_discarded_large_components = 0
    if discarded_large_components is not None and discarded_large_components.height > 0:
        n_discarded_large_components = discarded_large_components.height
        all_component_sizes = pl.concat(
            [
                all_component_sizes,
                discarded_large_components.select(["n_umi", "n_edges"]),
            ],
            how="vertical",
        )

    component_stats.fraction_nodes_in_largest_component_post_recovery = (
        all_component_sizes.select(pl.col("n_umi")).max()[0]
        / all_component_sizes.select(pl.col("n_umi")).sum()[0]
    )[0, 0]
    component_stats.component_count_post_recovery = (
        node_comp_stats.height + n_discarded_large_components
    )
    component_stats.edge_count_post_recovery = all_component_sizes.select(
        pl.sum("n_edges")
    )[0, 0]
    component_stats.node_count_post_recovery = all_component_sizes.select(
        pl.sum("n_umi")
    )[0, 0]

    return component_stats


def list_hive_partitions(hive_partitioned_edgelist_path: Path) -> list[Path]:
    """List the component partitions of a hive-partitioned edgelist.

    Args:
        hive_partitioned_edgelist_path: Path to the edgelist partitioned by ``component``.

    Returns:
        The ``component=<id>`` partition directories, or an empty list if there are none or
        the path does not exist.
    """
    if not hive_partitioned_edgelist_path.exists():
        return []
    return list(hive_partitioned_edgelist_path.glob("component=*"))


def _raise_no_components_left(
    msg: str,
    component_stats: GraphStatistics,
    discard_sizes: pl.DataFrame,
    min_component_size: int,
    max_component_size: int,
) -> NoReturn:
    """Record the size filtering statistics and raise a ``ConnectedComponentException``.

    Args:
        msg: Message for the exception.
        component_stats: Graph statistics to update and attach to the exception.
        discard_sizes: Sizes (``n_umi``) of every component discarded so far.
        min_component_size: Lower component size bound in use.
        max_component_size: Upper component size bound in use.

    Raises:
        ConnectedComponentException: Always.
    """
    if discard_sizes.height > 0:
        unique, counts = np.unique(
            discard_sizes["n_umi"].cast(pl.Int32).to_numpy(),
            return_counts=True,
        )
        component_stats.pre_filtering_component_sizes = {
            int(size): int(count) for size, count in zip(unique, counts)
        }
        component_stats.component_count_pre_component_size_filtering = int(
            discard_sizes.height
        )
    component_stats.component_count_post_component_size_filtering = 0
    component_stats.component_size_min_filtering_threshold = min_component_size
    component_stats.component_size_max_filtering_threshold = int(max_component_size)
    raise ConnectedComponentException(msg, statistics=component_stats)


def merge_communities_with_many_crossing_edges(
    edgelist: pl.DataFrame,
    node_community_dict: dict,
    max_edges_to_remove: int | None = None,
    max_edges_to_remove_relative: float | None = None,
) -> pd.Series:
    """Merge communities what have many crossing edges between them in an edge list.

    This function takes an edge list and a dictionary with the community mapping
    for each node. It then computes the number of edges between communities and
    if they are higher than the given a threshold. It assigns the same community
    id to the nodes in the highly connected communities. The
    threshold is determined by an absolute count and/or relative to the number
    of nodes in the smaller of the two communities, whichever is higher.
    If one of them is None, only the other one is considered and if they are
    both None, the split communities are not considered for merging.

    Args:
        edgelist: The edge list to process
        node_community_dict: A dictionary mapping each node to a community
        n_edges: The threshold for the number of edges to be found between communities to merge or
            None to avoid merging
        max_edges_to_remove: Max edges to remove.
        max_edges_to_remove_relative: Max edges to remove relative.

    Returns:
        The updated community mapping
    """
    community_serie = pd.Series(node_community_dict)
    if max_edges_to_remove is None and max_edges_to_remove_relative is None:
        return community_serie
    if community_serie.nunique() == 1:
        return community_serie

    community_sizes = community_serie.value_counts().to_dict()
    # This will be an edgelist where every node is a community
    # and there is an edge when there are more than maximum_edges to
    # remove between the communities.
    community_edgelist = (
        edgelist.with_columns(
            community1=pl.col("umi1").replace_strict(node_community_dict),
            community2=pl.col("umi2").replace_strict(node_community_dict),
        )
        .with_columns(
            community1=pl.min_horizontal(pl.col("community1"), pl.col("community2")),
            community2=pl.max_horizontal(pl.col("community1"), pl.col("community2")),
        )
        .filter(pl.col("community1") != pl.col("community2"))
        .group_by(["community1", "community2"])
        .len()
        .with_columns(
            community1_size=pl.col("community1").replace_strict(community_sizes),
            community2_size=pl.col("community2").replace_strict(community_sizes),
        )
        .with_columns(
            threshold=pl.max_horizontal(
                max_edges_to_remove,
                max_edges_to_remove_relative
                * pl.min_horizontal(
                    pl.col("community1_size"), pl.col("community2_size")
                ),
            ),
        )
        .filter(pl.col("len") >= pl.col("threshold"))
        .select(["community1", "community2"])
        .rows()
    )

    communities_graph = nx.from_edgelist(community_edgelist)
    for cc in nx.connected_components(communities_graph):
        new_tag = min(cc)
        community_serie[community_serie.isin(cc)] = new_tag

    return community_serie


def refine_component(
    component_id: str,
    component_edgelists_path: Path,
    refinement_options: RefinementOptions,
    duckdb_config: dict = {},
) -> tuple[pd.Series, int, pd.Series]:
    """Refine a component by running Leiden community detection and removing crossing edges.

    Args:
        component_id: ID of the component to refine.
        component_edgelists_path: Path to the component edgelists in Parquet (hive partitioned)
            format.
        refinement_options: Options for refinement during community detection.
        duckdb_config: Configuration for DuckDB connection.

    Returns:
        A tuple of the sizes of the new components after refinement, the
        number of crossing edges removed during refinement, and the sizes of
        the discarded components after refinement.
    """
    with connect_duckdb(config=duckdb_config) as con:
        partition_dir = Path(component_edgelists_path) / f"component={component_id}"
        edgelist = con.sql(
            """
            SELECT *
            FROM read_parquet($partition, hive_partitioning = true)
            """,
            params={"partition": str(partition_dir)},
        ).pl()
        if edgelist.is_empty():
            return (
                pd.Series(dtype=int, name="count"),
                0,
                pd.Series(dtype=int, name="count"),
            )

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            partition_files = sorted(partition_dir.glob("*.parquet"))
            if (
                len(partition_files) == 1
                and edgelist["umi1"].dtype == pl.UInt64
                and edgelist["umi2"].dtype == pl.UInt64
            ):
                leiden_input_path = partition_files[0]
            else:
                leiden_input_path = tmp_path / "edges.parquet"
                edgelist.select(
                    pl.col("umi1").cast(pl.UInt64),
                    pl.col("umi2").cast(pl.UInt64),
                ).write_parquet(leiden_input_path)

            leiden_output_path = tmp_path / "partitions.parquet"
            n_partitions, _ = run_leiden(
                parquet_file=str(leiden_input_path),
                resolution=refinement_options.leiden_resolution,
                max_iteration=None,
                partition=None,
                output=str(leiden_output_path),
                randomness=0.001,
                seed=LEIDEN_RANDOM_SEED,
            )
            if n_partitions <= 1:  # No refinement happened
                return (
                    pd.Series(dtype=int, name="count"),
                    0,
                    pd.Series(dtype=int, name="count"),
                )
            partitions = pl.read_parquet(leiden_output_path)

        leiden_communities = dict(
            zip(partitions["umi"].to_list(), partitions["partition_id"].to_list())
        )
        community_serie = merge_communities_with_many_crossing_edges(
            edgelist,
            leiden_communities,
            refinement_options.max_edges_to_remove,
            refinement_options.max_edges_to_remove_relative,
        )

        if community_serie.nunique() == 1:  # No refinement happened
            return (
                pd.Series(dtype=int, name="count"),
                0,
                pd.Series(dtype=int, name="count"),
            )

        community_serie = component_id + "_" + community_serie.astype(str)
        pl_community_serie = pl.from_pandas(
            community_serie.reset_index(name="community")
        )

        edgelist = edgelist.with_columns(
            new_comp1=(
                pl.col("umi1").replace_strict(
                    old=pl_community_serie["index"], new=pl_community_serie["community"]
                )
            ),
            new_comp2=(
                pl.col("umi2").replace_strict(
                    old=pl_community_serie["index"], new=pl_community_serie["community"]
                )
            ),
        )
        n_removed_edges = edgelist.filter(
            pl.col("new_comp1") != pl.col("new_comp2")
        ).height
        all_comp_sizes = community_serie.value_counts()
        discard_sizes = all_comp_sizes[
            all_comp_sizes < refinement_options.min_component_size_to_prune
        ]
        comp_sizes = all_comp_sizes[
            all_comp_sizes >= refinement_options.min_component_size_to_prune
        ]

        edgelist = (
            edgelist.filter(pl.col("new_comp1") == pl.col("new_comp2"))
            .with_columns(component=pl.col("new_comp1"))
            .filter(pl.col("component").is_in(comp_sizes.index.to_list()))
            .drop(["new_comp2", "new_comp1"])
        )

        con.execute(
            f"COPY (SELECT * FROM edgelist ORDER BY component) TO '{duckdb_escape_literal(component_edgelists_path)}' (FORMAT PARQUET, PARTITION_BY (component), OVERWRITE_OR_IGNORE)"
        )
        shutil.rmtree(f"{str(component_edgelists_path)}/component={component_id}")

    return comp_sizes, n_removed_edges, discard_sizes


def get_component_sizes(
    component_edgelists_path: Path,
) -> pd.Series:
    """Get sizes of components from edgelist with components.

    Args:
        component_edgelists_path: Path to the component edgelists in Parquet (hive partitioned)
            format.
    """
    with connect_duckdb() as con:
        component_sizes = con.sql(
            """
            SELECT component, COUNT(DISTINCT umi1) + COUNT(DISTINCT umi2) AS n_umi
            FROM read_parquet(
                $edgelists,
                hive_partitioning = true,
                hive_types = {'component': VARCHAR}
            )
            GROUP BY component
            """,
            params={"edgelists": str(component_edgelists_path)},
        ).pl()
    return component_sizes


def run_leiden_refinement(
    component_edgelists_path: Path,
    refinement_options: StagedRefinementOptions,
    component_stats: GraphStatistics,
    component_sizes: pl.DataFrame | None = None,
    max_workers: int = 10,
) -> tuple[GraphStatistics, pl.DataFrame]:
    """Recover multiplets by Leiden community detection, removing crossing edges.

    Args:
        component_edgelists_path: Path to the component edgelists in Parquet (hive partitioned)
            format.
        refinement_options: Options for refinement during community detection.
        component_stats: Statistics about the components.
        component_sizes: Optional precomputed sizes of components.
        max_workers: Maximum number of worker processes to use.

    Returns:
        A tuple of the updated component statistics and a DataFrame of
        discarded component sizes.

    Raises:
        ValueError: If ``max_workers`` is invalid.
        DuckdbPerThreadMemoryError: If the configured memory split would give each thread less than
            1 MiB.
    """
    if component_sizes is None:
        component_sizes = get_component_sizes(component_edgelists_path)

    min_size_to_prune = (
        refinement_options.refinement_stage_options.min_component_size_to_prune
    )
    to_be_refined = component_sizes.filter(pl.col("n_umi") > min_size_to_prune)[
        "component"
    ].to_list()
    duckdb_config = get_single_thread_duckdb_config(max_workers)

    worker_func = partial(
        refine_component,
        component_edgelists_path=component_edgelists_path,
        refinement_options=refinement_options.refinement_stage_options,
        duckdb_config=duckdb_config,
    )
    mp_context = multiprocessing.get_context("spawn")
    n_total_crossing_edges = 0
    n_total_lost_components = 0
    n_total_fragments = 0
    n_total_fragment_umis = 0
    all_discard_sizes = []
    # Subtract 1 to take into account first Leiden pass
    for recursion_level in range(refinement_options.max_component_refinement_depth - 1):
        if not to_be_refined:
            logger.debug(
                "No more components to refine, will break the refinement loop."
            )
            break

        all_new_component_sizes = []
        discard_sizes = []
        n_split_components = 0
        n_lost_components = 0
        n_kept_parts = 0
        n_fragments = 0
        n_fragment_umis = 0
        with get_process_pool_executor(
            max_workers=max_workers,
            mp_context=mp_context,
        ) as executor:
            futures = []
            for component in to_be_refined:
                futures.append(executor.submit(worker_func, component_id=component))

            for future in as_completed(futures):
                try:
                    new_comp_sizes, n_crossing_edges, new_discard_sizes = (
                        future.result()
                    )
                    all_new_component_sizes.append(new_comp_sizes)
                    discard_sizes.append(new_discard_sizes)
                    n_total_crossing_edges += n_crossing_edges
                    # Both series are empty when the component was not split.
                    if len(new_comp_sizes) + len(new_discard_sizes) > 0:
                        n_split_components += 1
                        if len(new_comp_sizes) == 0:
                            n_lost_components += 1
                    n_kept_parts += len(new_comp_sizes)
                    n_fragments += len(new_discard_sizes)
                    n_fragment_umis += int(new_discard_sizes.sum())
                except Exception as e:
                    logger.error(
                        "Worker failed during component refinement: %s",
                        e,
                        exc_info=True,
                    )
                    raise e

        logger.info(
            "Refinement level %d: split %d of %d components into %d parts of at least "
            "%d UMIs (kept) and %d fragments below it (discarded, %d UMIs in total). "
            "%d components were lost entirely because none of their parts reached "
            "%d UMIs.",
            recursion_level + 1,
            n_split_components,
            len(to_be_refined),
            n_kept_parts,
            min_size_to_prune,
            n_fragments,
            n_fragment_umis,
            n_lost_components,
            min_size_to_prune,
        )
        n_total_lost_components += n_lost_components
        n_total_fragments += n_fragments
        n_total_fragment_umis += n_fragment_umis

        if len(all_new_component_sizes) > 0:
            results = pd.concat(all_new_component_sizes)
            to_be_refined = results[results > min_size_to_prune].index.tolist()
        else:
            to_be_refined = []
        if len(discard_sizes) > 0:
            iteration_discard_sizes_df = pl.from_pandas(
                pd.concat(discard_sizes).reset_index(name="n_umi")
            ).select(
                component=pl.col("index").cast(pl.Utf8),
                n_umi=pl.col("n_umi").cast(pl.UInt32),
            )
        else:
            iteration_discard_sizes_df = pl.DataFrame(
                {
                    "component": pl.Series(dtype=pl.Utf8),
                    "n_umi": pl.Series(dtype=pl.UInt32),
                }
            )
        all_discard_sizes.append(iteration_discard_sizes_df)
        component_stats.max_recursion_depth = recursion_level + 1

    logger.info(
        "Refinement removed %d crossing edges and discarded %d fragments (%d UMIs in "
        "total); %d components were lost entirely.",
        n_total_crossing_edges,
        n_total_fragments,
        n_total_fragment_umis,
        n_total_lost_components,
    )

    if all_discard_sizes:
        discard_sizes_df = pl.concat(all_discard_sizes)
    else:
        discard_sizes_df = pl.DataFrame(
            {
                "component": pl.Series(dtype=pl.Utf8),
                "n_umi": pl.Series(dtype=pl.UInt32),
            }
        )
    component_stats.crossing_edges_removed = (
        component_stats.crossing_edges_removed_initial_stage + n_total_crossing_edges
    )
    return component_stats, discard_sizes_df


def find_components(
    input_edgelist_path: Path,
    working_dir: Path,
    multiplet_recovery: bool = True,
    edge_cycle_verification: bool = False,
    min_read_count: int = 1,
    refinement_options: StagedRefinementOptions = StagedRefinementOptions(),
    component_size_threshold: bool | tuple[int, int] = (
        MIN_PNA_COMPONENT_SIZE,
        np.iinfo(np.uint64).max,
    ),
    n_threads: int = 1,
) -> tuple[GraphStatistics, Path]:
    """Find components in the given edgelist.

    The ``marker_sequence_1`` and ``marker_sequence_2`` columns of the input, when
    present, are not carried into the output edgelist.

    Args:
        input_edgelist_path: Path to the input edgelist in Parquet format.
        working_dir: Directory to use for temporary files and output.
        multiplet_recovery: Whether to perform multiplet recovery.
        edge_cycle_verification: Whether to perform edge cycle verification.
        min_read_count: Minimum read count threshold for an edge to be retained.
        refinement_options: Options for staged refinement during community detection.
        component_size_threshold: Minimum and maximum size threshold for components to be retained.
        n_threads: Number of threads to use for parallel processing.

    Returns:
        A tuple of the component statistics and the path to the edgelist with
        components.
    """
    logger.info("Starting component finding process.")
    component_stats = initialize_graph_statistics(
        collapsed_edgelist_path=input_edgelist_path
    )

    logger.info("Removing clashing UMIs.")
    no_clash_edgelist_path, component_stats = remove_clashing_umis(
        input_edgelist_path=input_edgelist_path,
        component_stats=component_stats,
        working_dir=working_dir,
    )

    logger.info("Filtering edgelist by read count.")
    filtered_edgelist_path, component_stats = filter_edgelist_by_read_count(
        input_edgelist_path=no_clash_edgelist_path,
        min_read_count=min_read_count,
        component_stats=component_stats,
        working_dir=working_dir,
    )

    logger.info("Peeling core-1 layer nodes before community detection.")
    core2_edgelist_path, core1_discard_path, component_stats = peel_core1_nodes(
        input_edgelist_path=filtered_edgelist_path,
        working_dir=working_dir,
        stats=component_stats,
    )

    logger.info("Running FLP + Leiden native step")
    (
        partitioned_edgelist_path,
        pre_recovery_stats,
        post_flp_stats,
        post_recovery_stats,
    ) = run_hybrid_community_detection(
        parquet_file=str(core2_edgelist_path),
        resolution=refinement_options.initial_stage_options.leiden_resolution,
        output=str(working_dir / "partitioned_edgelist.parquet"),
        flp_epochs=2,
        randomness=0.001,
        seed=LEIDEN_RANDOM_SEED,
        max_iteration=None,
        multiplet_recovery=multiplet_recovery,
    )

    logger.debug("Populating component statistics from hybrid detection.")
    populate_component_stats_from_hybrid_detection(
        component_stats=component_stats,
        pre_recovery_stats=pre_recovery_stats,
        post_flp_stats=post_flp_stats,
        post_recovery_stats=post_recovery_stats,
    )

    max_post_recovery_component_size = max(
        post_recovery_stats.component_size_distribution.keys(),
        default=0,
    )
    if (
        max_post_recovery_component_size
        < refinement_options.initial_stage_options.min_component_size_to_prune
    ):
        msg = (
            "No connected components found in the graph. Likely they were all filtered away for being too small. "
            "This indicates some serious issue with the data. Will not continue with the rest of the computations."
        )
        sizes = post_recovery_stats.component_size_distribution
        component_stats.pre_filtering_component_sizes = {
            int(size): int(count) for size, count in sizes.items()
        }
        component_stats.component_count_pre_component_size_filtering = sum(
            component_stats.pre_filtering_component_sizes.values()
        )
        component_stats.component_count_post_component_size_filtering = 0
        component_stats.component_size_min_filtering_threshold = (
            refinement_options.initial_stage_options.min_component_size_to_prune
        )
        raise ConnectedComponentException(msg, statistics=component_stats)

    logger.info(
        "Writing hive partitioned edgelist without out-of-size-bound components."
    )
    upper_component_size_bound = (
        component_size_threshold[1]
        if (
            isinstance(component_size_threshold, tuple)
            and component_size_threshold[1] is not None
        )
        else np.iinfo(np.uint64).max
    )
    logger.info(
        "Filtering connected components by size: min=%d, max=%d",
        refinement_options.initial_stage_options.min_component_size_to_prune,
        upper_component_size_bound,
    )
    hive_partitioned_edgelist_path, discard_sizes = (
        write_hive_partitioned_edgelist_without_out_of_size_bound_components(
            input_edgelist_path=partitioned_edgelist_path,
            min_component_size_to_prune=refinement_options.initial_stage_options.min_component_size_to_prune,
            max_component_size_to_prune=upper_component_size_bound,
            working_dir=working_dir,
        )
    )
    min_component_size = (
        refinement_options.initial_stage_options.min_component_size_to_prune
    )
    discarded_large_components = discard_sizes.filter(
        pl.col("n_umi") > upper_component_size_bound
    )
    discarded_small_components = discard_sizes.filter(
        pl.col("n_umi") < min_component_size
    )
    n_size_filtered_components = len(
        list_hive_partitions(hive_partitioned_edgelist_path)
    )
    logger.info(
        "Component size filter kept %d components. Removed %d below %d UMIs "
        "(%d UMIs in total) and %d above %d UMIs (%d UMIs in total).",
        n_size_filtered_components,
        discarded_small_components.height,
        min_component_size,
        discarded_small_components["n_umi"].sum(),
        discarded_large_components.height,
        upper_component_size_bound,
        discarded_large_components["n_umi"].sum(),
    )

    if n_size_filtered_components == 0:
        msg = (
            "No connected components found in the graph after filtering by component size. "
            "Likely all components were filtered away for being too small or too large. "
            "This indicates some serious issue with the data, or that the configured size "
            "thresholds are too strict. Will not continue with the rest of the computations."
        )
        _raise_no_components_left(
            msg,
            component_stats=component_stats,
            discard_sizes=discard_sizes,
            min_component_size=min_component_size,
            max_component_size=upper_component_size_bound,
        )

    latest_working_edgelist_path = hive_partitioned_edgelist_path

    if multiplet_recovery:
        logger.info("Starting multiplet recovery using Leiden algorithm.")

        if refinement_options.max_component_refinement_depth > 1:
            logger.info("Starting refinement stages on decoarsened edgelist.")
            time_start = time.time()
            component_stats, new_discarded_sizes = run_leiden_refinement(
                component_edgelists_path=latest_working_edgelist_path,
                refinement_options=refinement_options,
                component_stats=component_stats,
                max_workers=n_threads,
            )
            discard_sizes = pl.concat(
                (discard_sizes.select(["component", "n_umi"]), new_discarded_sizes)
            )
            logger.info(
                f"Refinement stages completed in {time.time() - time_start:.2f} seconds."
            )

            if not list_hive_partitions(latest_working_edgelist_path):
                fragment_size = refinement_options.refinement_stage_options.min_component_size_to_prune
                msg = (
                    f"No connected components left after multiplet recovery refinement. All "
                    f"{n_size_filtered_components} components that passed the size filter were "
                    f"split into fragments smaller than {fragment_size} UMIs, which were "
                    "discarded. This usually means the graph is too sparsely connected for "
                    "refinement. Re-running with --max-refinement-recursion-depth 1 skips "
                    "refinement; a lower --refinement-stage-leiden-resolution makes it split "
                    "less. Will not continue with the rest of the computations."
                )
                _raise_no_components_left(
                    msg,
                    component_stats=component_stats,
                    discard_sizes=discard_sizes,
                    min_component_size=min_component_size,
                    max_component_size=upper_component_size_bound,
                )

        component_stats = calculate_post_recovery_component_statistics(
            edgelist_with_components_path=latest_working_edgelist_path,
            component_stats=component_stats,
            discarded_large_components=discarded_large_components,
        )

    logger.debug("Writing unified edgelist.")
    new_edgelist_path = working_dir / "unified_edge_list.parquet"
    pl.scan_parquet(
        latest_working_edgelist_path, hive_schema={"component": pl.String}
    ).sink_parquet(new_edgelist_path)
    latest_working_edgelist_path = new_edgelist_path

    if edge_cycle_verification:
        logger.info("Starting edge cycle verification.")
        time_start = time.time()
        n_edges_removed, edge_cycle_length_dist, latest_working_edgelist_path = (
            remove_no_cycle_edges(
                input_edgelist_path=latest_working_edgelist_path,
                n_threads=n_threads,
                working_dir=working_dir,
            )
        )
        component_stats.edges_removed_in_cycle_verification = n_edges_removed
        component_stats.edge_cycle_length_distribution = (
            edge_cycle_length_dist.to_dict()["n_edges"]
        )
        logger.info(
            f"Edge cycle verification completed in {time.time() - time_start:.2f} seconds."
        )

    logger.info("Absorbing core-1 layer nodes back into resolved components.")
    latest_working_edgelist_path, component_stats = absorb_core1_layer(
        base_edgelist_path=latest_working_edgelist_path,
        core1_discard_path=core1_discard_path,
        working_dir=working_dir,
        stats=component_stats,
    )

    logger.info("Filtering connected components by size.")
    latest_working_edgelist_path, component_stats = filter_connected_components_by_size(
        input_edgelist_path=latest_working_edgelist_path,
        discard_sizes=discard_sizes,
        component_size_threshold=component_size_threshold,
        component_stats=component_stats,
        working_dir=working_dir,
    )

    logger.info("Creating component names from UMIs.")
    final_edgelist_with_components = name_components_with_umi_hashes_from_parquet(
        input_edgelist_path=latest_working_edgelist_path,
        working_dir=working_dir,
    )

    return component_stats, final_edgelist_with_components
