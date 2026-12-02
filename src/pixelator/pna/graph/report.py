"""Model for report data returned by the single-cell-pna graph stage.

Copyright © 2024 Pixelgen Technologies AB.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import pydantic

from pixelator.pna.report.models.base import SampleReport


@dataclass
class GraphStatistics:
    """Graph statistics for a sample."""

    # Raw input from aggregate to graph
    molecules_input: int = 0
    reads_input: int = 0

    # Molecules and reads after removing UMI collisions
    molecules_post_umi_collision_removal: int = 0
    reads_post_umi_collision_removal: int = 0

    # Input into to initial graph after read_count filtering
    molecules_post_read_count_filtering: int = 0
    reads_post_read_count_filtering: int = 0

    # Final output after recovery and component size filtering
    molecules_output: int = 0
    reads_output: int = 0

    component_count_pre_recovery: int = 0
    component_count_post_recovery: int = 0

    component_count_pre_component_size_filtering: int = 0
    component_count_post_component_size_filtering: int = 0

    fraction_nodes_in_largest_component_pre_recovery: float = 0.0
    fraction_nodes_in_largest_component_post_recovery: float = 0.0
    component_size_min_filtering_threshold: int | None = 0
    component_size_max_filtering_threshold: int | None = None
    crossing_edges_removed: int = 0
    crossing_edges_removed_initial_stage: int = 0
    max_recursion_depth: int = 0

    node_count_pre_recovery: int = 0
    edge_count_pre_recovery: int = 0

    node_count_post_recovery: int = 0
    edge_count_post_recovery: int = 0

    pre_filtering_component_sizes: dict[int, int] | None = None

    median_reads_per_component: float = 0

    median_markers_per_component: float = 0

    umis_input: int = 0
    umi1_clashes: int = 0
    umi2_clashes: int = 0
    umi1_umi2_clashes: int = 0
    edges_removed_in_cycle_verification: int = 0
    stranded_nodes_pre_recovery: int = 0
    edge_cycle_length_distribution: dict[int, int] = field(default_factory=dict)
    post_flp_community_sizes: dict[int, int] = field(default_factory=dict)

    # Core-1 layer peeling (before FLP + Leiden) and absorption (after components are resolved)
    core1_peel_iterations_run: int = 0
    core1_layer_edges: int = 0
    edges_post_core1_peel: int = 0
    core1_absorption_iterations_run: int = 0
    core1_umis_absorbed_per_iteration: list[int] = field(default_factory=list)
    core1_edges_reabsorbed: int = 0
    core1_edges_discarded: int = 0

    def to_dict(self):
        """Convert the object to a dictionary."""
        return asdict(self)


class GraphSampleReport(SampleReport):
    """Model for report data returned by the graph stage."""

    report_type: str = "graph"

    molecules_input: int = pydantic.Field(
        ..., description="The number of molecules in the input edgelist."
    )

    reads_input: int = pydantic.Field(
        ..., description="The number of reads in the input edgelist."
    )

    molecules_post_umi_collision_removal: int = pydantic.Field(
        ..., description="The number of molecules after removing UMI collisions."
    )

    reads_post_umi_collision_removal: int = pydantic.Field(
        ..., description="The number of reads after removing UMI collisions."
    )

    molecules_post_read_count_filtering: int = pydantic.Field(
        ..., description="The number of molecules after read count filtering."
    )

    reads_post_read_count_filtering: int = pydantic.Field(
        ..., description="The number of reads after read count filtering."
    )

    molecules_output: int = pydantic.Field(
        ..., description="The number of molecules in the output graph."
    )

    reads_output: int = pydantic.Field(
        ..., description="The number of reads in the output graph."
    )

    component_count_pre_recovery: int = pydantic.Field(
        ...,
        description="The total number of components in the graph before mega-cluster recovery.",
    )

    component_count_post_recovery: int = pydantic.Field(
        ...,
        description="The total number of components in the graph after mega-cluster recovery.",
    )

    component_count_pre_component_size_filtering: int = pydantic.Field(
        ...,
        description="The total number of components in the graph before filtering for size.",
    )

    component_count_post_component_size_filtering: int = pydantic.Field(
        ...,
        description="The total number of components in the graph after filtering for size.",
    )

    fraction_nodes_in_largest_component_pre_recovery: float = pydantic.Field(
        ...,
        ge=0,
        le=1,
        description="The fraction of all molecules that are located in the largest component before multiplet recovery.",
    )

    fraction_nodes_in_largest_component_post_recovery: float = pydantic.Field(
        ...,
        ge=0,
        le=1,
        description="The fraction of all molecules that are located in the largest component after multiplet recovery.",
    )

    crossing_edges_removed: int = pydantic.Field(
        ...,
        description="The total number of crossing edges removed. Will be 0 if multiplet recovery was not enabled.",
    )

    crossing_edges_removed_initial_stage: int = pydantic.Field(
        ...,
        description="The number of crossing edges removed in the initial step. Will be 0 if multiplet recovery was not enabled.",
    )

    max_recursion_depth: int = pydantic.Field(
        default=0,
        description=(
            "Maximum multiplet-recovery refinement depth reached. "
            "Will be 0 if multiplet recovery was not enabled or no refinement ran."
        ),
    )

    component_size_min_filtering_threshold: int | None = pydantic.Field(
        ..., description="The minimum component size threshold used for filtering."
    )
    component_size_max_filtering_threshold: int | None = pydantic.Field(
        ..., description="The max component size threshold used for filtering."
    )

    node_count_pre_recovery: int = pydantic.Field(
        ..., description="The number of nodes before multiplet recovery."
    )
    edge_count_pre_recovery: int = pydantic.Field(
        ..., description="The number of edges before multiplet recovery."
    )

    node_count_post_recovery: int = pydantic.Field(
        ..., description="The number of nodes after multiplet recovery."
    )
    edge_count_post_recovery: int = pydantic.Field(
        ..., description="The number of edges after multiplet recovery."
    )

    pre_filtering_component_sizes: dict[int, int] = pydantic.Field(
        ..., description="The sizes of all components before filtering."
    )

    median_reads_per_component: float = pydantic.Field(
        ..., description="The median number of reads per cell component."
    )

    median_markers_per_component: float = pydantic.Field(
        ..., description="The median number of markers per cell component."
    )

    umis_input: int = pydantic.Field(
        default=0, description="Number of UMIs in the input edgelist."
    )

    umi1_clashes: int = pydantic.Field(
        default=0,
        description="Number of UMI1 appearing with multiple markers in the input edgelist.",
    )

    umi2_clashes: int = pydantic.Field(
        default=0,
        description="Number of UMI2 appearing with multiple markers in the input edgelist.",
    )

    umi1_umi2_clashes: int = pydantic.Field(
        default=0,
        description="Number of UMIs appearing as both UMI1 and UMI2 in the input edgelist.",
    )

    edges_removed_in_cycle_verification: int = pydantic.Field(
        default=0,
        description="Number of edges removed during cycle verification step.",
    )

    stranded_nodes_pre_recovery: int = pydantic.Field(
        default=0,
        description=(
            "Number of nodes in connected components smaller than MIN_PNA_COMPONENT_SIZE."
        ),
    )

    edge_cycle_length_distribution: dict[int, int] = pydantic.Field(
        default_factory=dict,
        description=(
            "Distribution of cycle lengths for edges remaining after cycle verification step."
        ),
    )

    post_flp_community_sizes: dict[int, int] = pydantic.Field(
        default_factory=dict,
        description="Component size distribution after Fast label propagation.",
    )

    core1_peel_iterations_run: int = pydantic.Field(
        default=0,
        description=(
            "Number of leaf-pruning rounds run to peel the core-1 layer off the graph before "
            "fast label propagation and Leiden."
        ),
    )

    core1_layer_edges: int = pydantic.Field(
        default=0,
        description=(
            "Number of edges in the core-1 layer peeled off before community detection, i.e. "
            "how large the core-1 layer was."
        ),
    )

    edges_post_core1_peel: int = pydantic.Field(
        default=0,
        description="Number of edges remaining in the 2-core graph fed into fast label propagation and Leiden.",
    )

    core1_absorption_iterations_run: int = pydantic.Field(
        default=0,
        description=(
            "Number of iterations run to absorb the core-1 layer back into resolved components."
        ),
    )

    core1_umis_absorbed_per_iteration: list[int] = pydantic.Field(
        default_factory=list,
        description=(
            "Number of new UMIs assigned to a resolved component in each core-1 absorption "
            "iteration. Absorption stops once an iteration assigns no new UMIs."
        ),
    )

    core1_edges_reabsorbed: int = pydantic.Field(
        default=0,
        description="Number of core-1 layer edges successfully reattached to a resolved component.",
    )

    core1_edges_discarded: int = pydantic.Field(
        default=0,
        description=(
            "Number of core-1 layer edges that could not be reattached to a resolved component "
            "(conflicting, or still unresolved once absorption converged)."
        ),
    )

    @pydantic.computed_field(  # type: ignore
        description="The fraction of components discarded by filtering.",
        return_type=float,
    )
    @property
    def fraction_of_discarded_components(self) -> float:
        """Calculate the fraction of discarded components."""
        if self.component_count_pre_component_size_filtering == 0:
            return 0.0
        return (
            1
            - self.component_count_post_component_size_filtering
            / self.component_count_pre_component_size_filtering
        )

    @pydantic.computed_field(  # type: ignore
        description=(
            "The redundancy of edge detection in the preliminary components of the "
            "graph step, calculated as `1 - # graph edges / # graph reads`. Later "
            "steps (graph-collapse, denoise, sample-calling) can change the "
            "components, so this does not describe the final cells."
        ),
        return_type=float,
    )
    @property
    def edge_saturation(self) -> float:
        """Return the edge saturation of the preliminary components."""
        if self.reads_output == 0:
            return 0.0
        return 1 - self.edge_count_post_recovery / self.reads_output

    @pydantic.computed_field(  # type: ignore
        description=(
            "The redundancy of node detection in the preliminary components of the "
            "graph step, calculated as `1 - # graph nodes / (2 * # graph reads)`, "
            "since each read carries two UMIs and so can add up to two nodes. "
            "Later steps (graph-collapse, denoise, sample-calling) can change the "
            "components, so this does not describe the final cells."
        ),
        return_type=float,
    )
    @property
    def node_saturation(self) -> float:
        """Return the node saturation of the preliminary components."""
        if self.reads_output == 0:
            return 0.0
        return 1 - self.node_count_post_recovery / (2 * self.reads_output)

    @pydantic.computed_field(  # type: ignore
        description="The number of reads discarded due to cell size filtering and multiplet recovery.",
        return_type=int,
    )
    @property
    def discarded_reads(self) -> int:
        """Return the total number of discarded reads in the graph stage."""
        return self.reads_input - self.reads_output

    @pydantic.computed_field(  # type: ignore
        description="The number of molecules discarded due to cell size filtering and multiplet recovery.",
        return_type=int,
    )
    @property
    def discarded_molecules(self) -> int:
        """Return the total number of discarded reads in the graph stage."""
        return self.molecules_input - self.molecules_output

    @pydantic.computed_field(  # type: ignore
        description="Fraction of nodes discarded due to being in small connected components."
    )
    @property
    def fraction_stranded_nodes_pre_recovery(self) -> float:
        """Return fraction of nodes discarded due to being in small connected components."""
        if self.umis_input == 0:
            return 0.0
        return self.stranded_nodes_pre_recovery / self.umis_input

    @pydantic.computed_field(  # type: ignore
        description="The fraction of the core-1 layer (peeled off before community detection) that was reabsorbed into a resolved component.",
        return_type=float,
    )
    @property
    def fraction_core1_edges_reabsorbed(self) -> float:
        """Return the fraction of core-1 layer edges that were reabsorbed."""
        if self.core1_layer_edges == 0:
            return 0.0
        return self.core1_edges_reabsorbed / self.core1_layer_edges
