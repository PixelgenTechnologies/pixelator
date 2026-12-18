"""Implementation of the pixelator Graph protocol based on networkx.

Copyright © 2023 Pixelgen Technologies AB.
"""

from __future__ import annotations

import logging
import tempfile
import warnings
from pathlib import Path
from timeit import default_timer as timer
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    Iterable,
    Iterator,
    List,
    Literal,
    Optional,
    Set,
    Tuple,
    Union,
    get_args,
)

import networkx as nx
import numpy as np
import pandas as pd
import polars as pl
import scipy as sp
from networkx.algorithms import bipartite as nx_bipartite
from pixelator_core import run_leiden
from scipy.sparse import csr_matrix

from pixelator.common.graph.backends.protocol import (
    DEFAULT_LAYOUT_ALGORITHM,
    Edge,
    EdgeSequence,
    GraphBackend,
    SupportedLayoutAlgorithm,
    Vertex,
    VertexClustering,
    VertexSequence,
)
from pixelator.common.graph.math import mat_pow

if TYPE_CHECKING:
    from pixelator.common.graph.graph import Graph

logger = logging.getLogger(__name__)


class NetworkXGraphBackend(GraphBackend):
    """`NetworkXGraphBackend` represents a graph, using networkx."""

    def __init__(
        self,
        raw: Optional[nx.Graph] = None,
    ):
        """Create a new Graph instance.

        Create a Graph instance (as an end-user this is probably not the interface
        you are looking for). Try `Graph.from_edgelist`.

        Args:
            raw: The underlying raw representation of the graph, defaults to None
        """
        self._raw = raw

    @staticmethod
    def _build_plain_graph_from_edgelist(
        df: pl.DataFrame,
        create_using: Union[nx.Graph, nx.MultiGraph],
    ) -> Union[nx.Graph, nx.MultiGraph]:
        g = nx.empty_graph(0, create_using)

        # TODO Look at how to deal with setting project_pushdown=False
        # here. If it is needed or not seems to depend on the
        # exact call context, so it might be that we can actually
        # enable it again here and improve the memory usage.
        for idx, row in enumerate(df.iter_rows(named=False, buffer_size=1000)):
            g.add_edge(row[0], row[1], index=idx)
        return g

    @staticmethod
    def _build_graph_with_node_counts_from_edgelist(
        df: pl.DataFrame,
        create_using: Union[nx.Graph, nx.MultiGraph],
    ) -> Union[nx.Graph, nx.MultiGraph]:
        unique_markers = set(df.select("marker").unique()["marker"].to_list())
        initial_marker_dict = {marker: 0 for marker in unique_markers}

        g: nx.Graph = nx.empty_graph(0, create_using)

        for idx, row in enumerate(
            (
                df.select(["upia", "upib", "marker"]).iter_rows(
                    named=False, buffer_size=1000
                )
            )
        ):
            # We are duplicating code here, since it gives
            # a performance boost of roughly 10% here.
            # Which isn't that much, but will add up when
            # we have large edge lists.
            node_1 = row[0]
            node_2 = row[1]
            marker = row[2]

            existing_node_1 = g.nodes.get(node_1)
            if existing_node_1:
                existing_node_1["markers"][marker] += 1
            else:
                marker_dict = initial_marker_dict.copy()
                marker_dict[marker] += 1
                g.add_node(node_1, markers=marker_dict)

            existing_node_2 = g.nodes.get(node_2)
            if existing_node_2:
                existing_node_2["markers"][marker] += 1
            else:
                marker_dict = initial_marker_dict.copy()
                marker_dict[marker] += 1
                g.add_node(node_2, markers=marker_dict)

            g.add_edge(node_1, node_2, index=idx)

        return g

    @staticmethod
    def _add_node_attributes(
        graph: Union[nx.Graph, nx.MultiGraph], a_nodes: set[str]
    ) -> None:
        node_names = {node: node for node in graph.nodes()}
        pixel_type = {node: "A" if node in a_nodes else "B" for node in graph.nodes()}
        type_ = {node: node in a_nodes for node in graph.nodes()}
        nx.set_node_attributes(graph, node_names, "name")
        nx.set_node_attributes(graph, pixel_type, "pixel_type")
        nx.set_node_attributes(graph, type_, "type")

    @staticmethod
    def _project_on_a_nodes(
        graph: Union[nx.Graph, nx.MultiGraph], a_nodes: set[str]
    ) -> Union[nx.Graph, nx.MultiGraph]:
        if isinstance(graph, nx.MultiGraph):
            warnings.warn(
                "Using `use_full_bipartite=False` together with `simplify=False` "
                "will still implicitly simplify the graph, since the multi-edges "
                "will be lost upon A-node projection."
            )
            graph = nx.Graph(graph)

        return nx_bipartite.projected_graph(graph, a_nodes)

    @staticmethod
    def _build_graph_with_marker_counts(
        edgelist: pl.LazyFrame, simplify: bool, use_full_bipartite: bool
    ) -> Union[nx.Graph, nx.MultiGraph]:
        edgelist_cl = edgelist.select(["upia", "upib", "marker"]).collect()
        graph = NetworkXGraphBackend._build_graph_with_node_counts_from_edgelist(
            edgelist_cl,
            create_using=nx.Graph if simplify else nx.MultiGraph,
        )
        a_nodes = set(edgelist_cl.select(["upia"]).unique()["upia"].to_list())
        NetworkXGraphBackend._add_node_attributes(graph, a_nodes)
        if use_full_bipartite:
            return graph
        return NetworkXGraphBackend._project_on_a_nodes(graph, a_nodes)

    @staticmethod
    def _build_plain_graph(
        edgelist: pl.LazyFrame, simplify: bool, use_full_bipartite: bool
    ) -> Union[nx.Graph, nx.MultiGraph]:
        edgelist_cl = edgelist.select(["upia", "upib"]).collect()
        graph = NetworkXGraphBackend._build_plain_graph_from_edgelist(
            edgelist_cl,
            create_using=nx.Graph if simplify else nx.MultiGraph,
        )
        a_nodes = set(edgelist_cl.select(["upia"]).unique()["upia"].to_list())
        NetworkXGraphBackend._add_node_attributes(graph, a_nodes)
        if use_full_bipartite:
            return graph
        return NetworkXGraphBackend._project_on_a_nodes(graph, a_nodes)

    @staticmethod
    def from_edgelist(
        edgelist: Union[pd.DataFrame, pl.LazyFrame],
        add_marker_counts: bool,
        simplify: bool,
        use_full_bipartite: bool,
        convert_indices_to_integers: bool = True,
    ) -> NetworkXGraphBackend:
        """Build a graph from an edgelist.

        Build a Graph from an edge list (pd.DataFrame). Multiple options are available
        to build the graph, `add_marker_counts` will add a dictionary of marker counts
        to each node, `simplify` will remove redundant edges and `use_full_bipartite`
        will not project the graph (UPIA).

        The graph will contain the edge attributes present in the edge list when
        `use_full_bipartite` is True and a dictionary of marker counts in each
        vertex (node) when `add_marker_counts` is True. If `use_full_bipartite` is
        False or `simplify` is True the edge attributes will be lost.

        Args:
            edgelist: the edge list (dataframe) corresponding to the graph
            add_marker_counts: add a dictionary of marker counts to each node
            simplify: simplifies the graph (remove redundant edges)
            use_full_bipartite: use the bipartite graph instead of the projection (UPIA)
            convert_indices_to_integers: convert the indices to integers (this is the default)

        Returns:
            a GraphBackend instance (NetworkXGraphBackend)

        Raises:
            AssertionError: when the input edge list is not valid
        """
        if isinstance(edgelist, pd.DataFrame):
            edgelist: pl.LazyFrame = pl.LazyFrame(edgelist)  # type: ignore

        if add_marker_counts:
            graph = NetworkXGraphBackend._build_graph_with_marker_counts(
                edgelist, simplify, use_full_bipartite
            )
        else:
            graph = NetworkXGraphBackend._build_plain_graph(
                edgelist, simplify, use_full_bipartite
            )

        # TODO igraph uses integer indexing. This converts the networkx graph to using
        # the same-ish schema. We probably evaluate if this is really necessary later,
        # or potentially only do it on request.
        if convert_indices_to_integers:
            graph = nx.convert_node_labels_to_integers(graph, ordering="sorted")

        return NetworkXGraphBackend(raw=graph)

    @staticmethod
    def from_raw(graph: Union[nx.Graph, nx.MultiGraph]) -> NetworkXGraphBackend:
        """Generate a Graph from an networkx.Graph object.

        Args:
            graph: input networkx graph to use

        Returns:
            A pixelator Graph object (NetworkXGraphBackend)
        """
        return NetworkXGraphBackend(graph)

    @property
    def raw(self):
        """Get the raw underlying graph representation."""
        return self._raw

    @property
    def vs(self):
        """Get a sequence of the vertices in the Graph instance."""
        return NetworkxBasedVertexSequence(
            vertices=[
                NetworkxBasedVertex(v[0], v[1], self.raw)
                for v in self.raw.nodes(data=True)
            ]
        )

    @property
    def es(self):
        """A sequence of the edges in the Graph instance."""
        return NetworkxBasedEdgeSequence(self._raw, self._raw.edges(data=True))

    def vcount(self):
        """Get the total number of vertices in the Graph instance."""
        return self._raw.number_of_nodes()

    def ecount(self):
        """Get the total number of edges in the Graph instance."""
        return self._raw.number_of_edges()

    def get_adjacency_sparse(
        self, node_ordering: Iterable[Any] | None = None
    ) -> csr_matrix:
        """Get the sparse adjacency matrix.

        Args:
            node_ordering: Control the node ordering in the adjacency matrix

        Returns:
            a sparse adjacency matrix
        """
        return nx.to_scipy_sparse_array(self._raw, nodelist=node_ordering)

    def connected_components(self) -> NetworkxBasedVertexClustering:
        """Get the connected components in the Graph instance."""
        return NetworkxBasedVertexClustering(
            self._raw, nx.connected_components(self._raw)
        )

    def _layout_coordinates(
        self,
        layout_algorithm: SupportedLayoutAlgorithm = DEFAULT_LAYOUT_ALGORITHM,
        random_seed: Optional[int] = None,
        **kwargs,
    ) -> pd.DataFrame:
        if layout_algorithm not in get_args(SupportedLayoutAlgorithm):
            raise AssertionError(
                (
                    f"{layout_algorithm} not allowed `layout_algorithm` option. "
                    f"Options are: {'/'.join(get_args(SupportedLayoutAlgorithm))}"
                )
            )

        if not self._raw:
            raise ValueError("Trying to get layout for empty Graph instance.")
        raw = self._raw  # type: nx.Graph
        # Public callers use random_seed=; algorithms take seed=. Accept both.
        seed = kwargs.pop("seed", random_seed)

        if layout_algorithm == "pmds":
            layout_inst = pmds_layout(raw, seed=seed, **kwargs)
        elif layout_algorithm == "pmds_3d":
            layout_inst = pmds_layout(raw, dim=3, seed=seed, **kwargs)
        elif layout_algorithm == "wpmds_3d":
            layout_inst = pmds_layout(
                raw, dim=3, weights="prob_dist", seed=seed, **kwargs
            )
        elif layout_algorithm == "coarsened_pmds_3d":
            layout_inst = coarsened_pmds_layout(raw, seed=seed, **kwargs)
        elif layout_algorithm == "spectral_3d":
            layout_inst = spectral_layout(raw, dim=3, seed=seed, **kwargs)
        else:
            raise AssertionError(
                (
                    f"{layout_algorithm} not allowed `layout_algorithm` option. "
                    f"Options are: {'/'.join(get_args(SupportedLayoutAlgorithm))}"
                )
            )

        coordinates = pd.DataFrame.from_dict(
            layout_inst,
            orient="index",
            columns=["x", "y", "z"] if "3d" in layout_algorithm else ["x", "y"],
        )

        return coordinates

    @staticmethod
    def _normalize_to_unit_sphere(coordinates):
        coordinates[["x_norm", "y_norm", "z_norm"]] = (
            coordinates[["x", "y", "z"]]
            / (1 * np.linalg.norm(np.asarray(coordinates), axis=1))[:, None]
        )
        return coordinates

    def node_marker_counts(self) -> pd.DataFrame:
        """Get the marker counts of each node as a dataframe.

        Returns:
            node markers as a dataframe (pd.DataFrame)

        Raises:
            AssertionError: If graph nodes don't include markers
        """
        if "markers" not in self.vs.attributes():
            raise AssertionError("Could not find 'markers' in vertex attributes")
        markers = list(sorted(next(iter(self.vs))["markers"].keys()))
        node_marker_counts = pd.DataFrame.from_records(
            list(self.vs.get_attribute("markers")),
            columns=markers,
            index=list(self.raw.nodes),
        )
        node_marker_counts = node_marker_counts.reindex(
            sorted(node_marker_counts.columns), axis=1
        )
        node_marker_counts.columns.name = "markers"
        node_marker_counts.columns = node_marker_counts.columns.astype(
            "string[pyarrow]"
        )
        node_marker_counts.index.name = "node"
        return node_marker_counts

    def layout_coordinates(
        self,
        layout_algorithm: SupportedLayoutAlgorithm = DEFAULT_LAYOUT_ALGORITHM,
        only_keep_a_pixels: bool = True,
        get_node_marker_matrix: bool = True,
        random_seed: Optional[int] = None,
        **kwargs,
    ) -> pd.DataFrame:
        """Generate coordinates and (optionally) node marker counts for plotting.

        Generate a dataframe with coordinates, and (optionally) node marker
        counts to use that can be used for plotting.

        The layout options are:
        - coarsened_pmds_3d
        - pmds
        - pmds_3d
        - wpmds_3d
        - spectral_3d

        For most cases the `coarsened_pmds_3d`, `wpmds_3d`, and `pmds` options should be
        preferred. On PNA data they are faster and produce better results.

        Args:
            layout_algorithm: Layout algorithm to use for coordinate generation.
            only_keep_a_pixels: If True, only keep the a-pixels.
            get_node_marker_matrix: Add a matrix of marker counts to each node if True.
            random_seed: Seed for graph layouts with a stochastic element. Useful for
                deterministic layouts across method calls.
            **kwargs: Passed to the underlying layout implementation.

        Returns:
            DataFrame with coordinates and marker counts (if enabled).

        Raises:
            AssertionError: If the provided layout_algorithm is not valid.
            ValueError: If the current graph instance is empty.
        """
        start_time = timer()
        coordinates = self._layout_coordinates(
            layout_algorithm=layout_algorithm, random_seed=random_seed, **kwargs
        )

        # If we are doing a 3D layout we add the option of normalized
        # vectors where we scale the length of each point vector to be one, so that
        # we have the option of doing a spherical projection of the graph
        if len(coordinates.columns) == 3:
            coordinates = self._normalize_to_unit_sphere(coordinates)

        if get_node_marker_matrix:
            node_marker_counts = self.node_marker_counts()  # type: ignore
            df = pd.concat([coordinates, node_marker_counts], axis=1)
        else:
            df = coordinates
        pixel_name_and_type = pd.DataFrame.from_records(
            [(v.index, v["name"], v["pixel_type"]) for v in self.vs.vertices()],
            columns=["index", "name", "pixel_type"],
        )
        pixel_name_and_type = pixel_name_and_type.set_index("index", drop=False)
        df = pd.concat([pixel_name_and_type, df], axis=1)

        if only_keep_a_pixels:
            df = df[df["pixel_type"] == "A"]

        logger.debug(
            "Layout computation using %s took %.2f seconds",
            layout_algorithm,
            timer() - start_time,
        )
        return df

    def get_edge_dataframe(self):
        """Get the edges as a pandas DataFrame."""
        return nx.to_pandas_edgelist(self.raw)

    def get_vertex_dataframe(self):
        """Get all vertices as a pandas DataFrame."""
        return pd.DataFrame(list(self.raw.nodes()), columns=["name"])

    def add_edges(self, edges: Iterable[Tuple[int]]) -> None:  # noqa: DOC501
        """Add edges to the graph instance.

        Args:
            edges: Add the following edges to the graph instance.
        """
        self.raw.add_edges_from(edges)

    def add_vertices(self, n_vertices: int, attrs: Dict[str, List]) -> None:
        """Add some number of vertices to the graph instance.

        Args:
            n_vertices: the number of vertices to be added to the graph instance.
            attrs: dict of sequences, all of length equal to the number of vertices to be added,
                containing the attributes of the new vertices. If `n_vertices=1` then they have to
                be lists of length 1.

        Raises:
            IndexError: if the number of graph vertices to add and lists of attributes are of
                different lengths
        """
        raise NotImplementedError()

    def add_names_to_vertexes(self, vs_names: List[str]) -> None:
        """Rename the current vertices on the graph instance.

        Args:
            vs_names: Add the following vertices to the graph instance.

        Raises:
            ValueError: if the graph is empty
            IndexError: if the number of graph vertices and list of names are of different length
        """
        raise NotImplementedError()


class NetworkxBasedVertex(Vertex):
    """A Vertex instance that plays well with NetworkX."""

    def __init__(
        self, index: int | str, data: Dict, graph: Union[nx.Graph, nx.MultiGraph]
    ):
        """Create a new NetworkxBasedVertex instance."""
        self._index = index
        self._data = data
        self._graph = graph

    @property
    def index(self):
        """Get the index of the vertex."""
        return self._index

    @property
    def data(self) -> Dict:
        """Get the data of the vertex as a dict."""
        return self._data

    def __getitem__(self, attr: str) -> Any:
        """Get the attr of the provided vertex."""
        return self._data[attr]

    def __setitem__(self, attr: str, value: Any) -> None:
        """Set the attr of the vertex."""
        self._data[attr] = value

    def neighbors(self) -> VertexSequence:
        """Get the neighbors of the vertex."""
        neighbor_vertices = set(self._graph.neighbors(self._index))

        def generate_neighbors():
            """Yield neighbor vertices connected to the current cluster."""
            for node_idx, data in self._graph.nodes(data=True):
                if node_idx in neighbor_vertices:
                    yield NetworkxBasedVertex(node_idx, data, self._graph)

        return NetworkxBasedVertexSequence(generate_neighbors())


class NetworkxBasedEdge(Edge):
    """An Edge instance backed by a Networkx Edge."""

    def __init__(
        self,
        edge_tuple: Tuple[int | str, int | str, Any],
        graph: Union[nx.Graph, nx.MultiGraph],
    ):
        """Create a NetworkxBasedEdge instance."""
        self.edge_tuple = edge_tuple
        self._graph = graph

    def __eq__(self, other: object) -> bool:
        """Determine equality of edge and `other`."""
        if isinstance(other, NetworkxBasedEdge):
            return self.index == other.index
        return False

    def __hash__(self) -> int:
        """Compute the hash of the edge."""
        return hash(self.index)

    @property
    def index(self) -> int:
        """The index of the edge."""
        return self.edge_tuple[2]["index"]

    @property
    def vertex_tuple(self) -> Tuple[Vertex, Vertex]:
        """Return the vertices the edge connects as a tuple."""
        v1_idx, v2_idx, _ = self.edge_tuple
        node_1_data = self._graph.nodes[v1_idx]
        node_2_data = self._graph.nodes[v2_idx]
        return (
            NetworkxBasedVertex(v1_idx, node_1_data, graph=self._graph),
            NetworkxBasedVertex(v2_idx, node_2_data, graph=self._graph),
        )


class NetworkxBasedVertexSequence(VertexSequence):
    """Proxy for a networkx based vertex sequence."""

    def __init__(self, vertices: Iterable[NetworkxBasedVertex]) -> None:
        """Instantiate a new NetworkxBasedVertexSequence."""
        self._vertices: Dict[int, NetworkxBasedVertex] = {v.index: v for v in vertices}

    def __len__(self) -> int:
        """Get the number of vertexes."""
        return len(self._vertices.keys())

    def vertices(self) -> Iterable[Vertex]:
        """Get an iterable of vertices."""
        return self._vertices.values()

    def __iter__(self) -> Iterator[Vertex]:
        """Get an iterator over the vertices in the sequence."""
        return iter(self._vertices.values())

    def attributes(self) -> Set[str]:
        """Get all attributes associated with the vertices."""

        def all_attributes():
            """Yield unique vertex attribute keys in the graph."""
            for node in self._vertices.values():
                for key in node.data.keys():
                    yield key

        return set(all_attributes())

    def get_vertex(self, vertex_id: int) -> Vertex:
        """Get the Vertex corresponding to the vertex id."""
        return self._vertices[vertex_id]

    def get_attribute(self, attr: str) -> Iterable[Any]:
        """Get the values of the attribute."""
        for node in self._vertices.values():
            yield node.data[attr]

    def select_where(self, key, value) -> VertexSequence:
        """Select a subset of vertices."""
        return NetworkxBasedVertexSequence(
            [
                NetworkxBasedVertex(idx, vertex.data, vertex._graph)
                for idx, vertex in self._vertices.items()
                if vertex.data[key] == value
            ],
        )


class NetworkxBasedEdgeSequence(EdgeSequence):
    """Proxy for a networkx based edge sequence."""

    def __init__(
        self, graph: Union[nx.Graph, nx.MultiGraph], edges: Iterable[NetworkxBasedEdge]
    ) -> None:
        """Instantiate a new NetworkxBasedEdgeSequence."""
        self._graph = graph
        self._edges = edges

    def __len__(self) -> int:
        """Get the number of edges."""
        return len(list(iter(self)))

    def __iter__(self) -> Iterator[Edge]:
        """Get an iterator over the edges."""
        for edge in self._edges:
            yield edge

    def select_where(self, key, value) -> EdgeSequence:
        """Select a subset of edges."""
        return NetworkxBasedEdgeSequence(
            self._graph,
            [
                NetworkxBasedEdge((v1, v2, data), self._graph)
                for v1, v2, data in self._graph.edges(data=True)
                if data[key] == value
            ],
        )

    def select_within(self, component) -> EdgeSequence:
        """Select a subset of edges."""
        return NetworkxBasedEdgeSequence(
            self._graph,
            [
                NetworkxBasedEdge(edge, self._graph)
                for edge in self._graph.subgraph(component).edges(data=True)
            ],
        )


class NetworkxBasedVertexClustering(VertexClustering):
    """Wrapper class for a cluster of vertexes."""

    def __init__(
        self, graph: Union[nx.Graph, nx.MultiGraph], clustering: Iterable[Set]
    ) -> None:
        """Instantiate a NetworkxBasedVertexClustering."""
        self._graph = graph
        self._clustering = list(clustering)

    def __len__(self) -> int:
        """Get the number of clusters."""
        return len(self._clustering)

    def __iter__(self) -> Iterator[NetworkxBasedVertexSequence]:
        """Provide an iterator over the clusters."""
        for cluster in self._clustering:
            yield NetworkxBasedVertexSequence(
                [
                    NetworkxBasedVertex(v[0], v[1], self._graph)
                    for v in self._graph.subgraph(cluster).nodes(data=True)
                ]
            )

    @property
    def modularity(self) -> float:
        """Get the modularity of the clusters."""
        return nx.community.modularity(self._graph, communities=self._clustering)

    def _crossing_edges(self):
        def find_crossing_edges():
            """Yield edges that cross between connected components."""
            graph = self._graph
            for cluster in self._clustering:
                # Setting `nbunch2=None` means that we look for all edges
                # that go out of that cluster.
                for crossing_edge in nx.edge_boundary(
                    graph, nbunch1=cluster, nbunch2=None, data=True
                ):
                    yield NetworkxBasedEdge(crossing_edge, self._graph)

        return {e for e in find_crossing_edges()}

    def crossing(self) -> EdgeSequence:
        """Get any crossing edges."""
        return NetworkxBasedEdgeSequence(self._graph, self._crossing_edges())

    def giant(self) -> Graph:
        """Get the largest component."""
        from pixelator.common.graph.graph import Graph

        return Graph(
            NetworkXGraphBackend(
                self._graph.subgraph(max(self._clustering, key=len).copy())
            )
        )

    def subgraphs(self) -> Iterable[Graph]:
        """Get subgraphs of each cluster."""
        from pixelator.common.graph.graph import Graph

        return [
            Graph(NetworkXGraphBackend(self._graph.subgraph(cluster).copy()))
            for cluster in self._clustering
        ]


def pmds_layout(
    g: nx.Graph,
    pivots: int = 200,
    dim: int = 2,
    weights: Optional[Union[np.ndarray, str]] = None,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """Calculate a pivot MDS layout for a graph as described in [1]_.

    The algorithm is similar to classical multidimensional scaling (MDS),
    but uses only a smalls set of random pivot nodes. The algorithm is
    considerably faster than MDS and therefore scales better to large graphs.
    The topology of resulting layouts are deterministic for a given seed,
    but may be mirrored across different systems due to variations in
    floating-point precision.

    .. [1] Brandes U, Pich C. Eigensolver Methods for Progressive
        Multidimensional Scaling of Large Data. International Symposium
        on Graph Drawing, 2007. Lecture Notes in Computer Science, vol
        4372. doi: 10.1007/978-3-540-70904-6_6.


    * an np.array with non-negative values (same number of elements as edges in g)
    * "prob_dist" to weight each edge (i, j) by -log(P)^3, where P is the probability
    of a random walker to go from i to j in 5 steps and then back again (j->i)
    in 5 steps. For this computation, self-loops are added to the graph to ensure
    that all transitions are possible.
    * None to use unweighted shortest path lengths

    Args:
        g: A networkx graph object
        pivots: The number of pivot nodes to use
        dim: The dimension of the layout
        weights: Edge weights to use for the layout computation. Options are:
        seed: Set seed for reproducibility

    Returns:
        A dataframe with layout coordinates (pd.DataFrame)

    Raises:
        ValueError: if conditions are not met
    """
    if not nx.is_connected(g):
        raise ValueError("Only connected graphs are supported.")

    n_nodes = len(g.nodes)
    if pivots >= n_nodes:
        total_nodes = n_nodes
        warnings.warn(
            f"'pivots' ({pivots}) should be less than the number of "
            f"nodes ({total_nodes}) in the graph. Using all nodes as 'pivots'."
        )
        pivots = total_nodes

    if dim not in [2, 3]:
        raise ValueError("'dim' must be either 2 or 3.")

    if pivots < dim:
        raise ValueError("'pivots' must be greater than or equal to dim.")

    if n_nodes <= dim:
        raise ValueError(
            f"Number of nodes in the graph ({n_nodes}) must be greater than or equal to 'dim' ({dim})."
        )

    pivot_lower_bound = np.min([np.floor(0.2 * len(g.nodes)), 50])
    if pivots < pivot_lower_bound:
        raise ValueError(
            f"'pivots' must be greater than or equal to {pivot_lower_bound}"
        )

    if isinstance(weights, str):
        if weights != "prob_dist":
            raise ValueError("If 'weights' is a string, it must be 'prob_dist'.")
        weights = -(np.log(_prob_edge_weights(g, k=5)) ** 3)
    elif isinstance(weights, np.ndarray):
        if len(weights) != len(g.edges):
            raise ValueError(
                "'weights' must have the same length as the number of edges in the graph."
            )
        if np.any(weights < 0):
            raise ValueError("All elements in 'weights' must be non-negative.")
    elif weights is not None:
        raise ValueError("'weights' must be a string or an array.")

    if weights is not None:
        edges = list(g.edges)
        edge_weight_dict = {edges[i]: weights[i] for i in range(len(edges))}
        nx.set_edge_attributes(g, edge_weight_dict, "weight")
        weight = "weight"
    else:
        weight = None

    if seed is not None:
        np.random.seed(seed)

    node_list = list(g.nodes)

    # Select random pivot nodes
    pivs = np.random.choice(node_list, pivots, replace=False)

    # Calculate the shortest path length from the pivots to all other nodes
    A = nx.to_scipy_sparse_array(g, weight=weight, nodelist=node_list, format="csr")

    # This is a workaround for what seems to be a bug in the type of
    # the indices of the sparse array created above
    A.indices = A.indices.astype(np.intc, copy=False)
    A.indptr = A.indptr.astype(np.intc, copy=False)
    D = sp.sparse.csgraph.shortest_path(
        A,
        directed=False,
        unweighted=weight is None,
        method="D",
        indices=np.where(np.isin(g.nodes, pivs))[0],
    ).T

    # Center values in rows and columns
    D2 = D**2
    cmean = np.mean(D2, axis=0)
    rmean = np.mean(D2, axis=1)
    D_pivs_centered = D2 - np.add.outer(rmean, cmean) + np.mean(D2)

    # Compute SVD and use distances to compute coordinates for all nodes
    # in an abstract cartesian space
    _, _, Vh = sp.sparse.linalg.svds(D_pivs_centered, k=dim, random_state=seed)

    coordinates = D_pivs_centered @ np.transpose(Vh)
    # Flip the coordinates here to make sure that we get the correct coordinate ordering
    # i.e. iqr(x) > iqr(y) > iqr(z)
    coordinates = np.flip(coordinates, axis=1)

    coordinates = {node_list[i]: coordinates[i, :] for i in range(coordinates.shape[0])}

    return coordinates


def _pmds_layout_normalized(
    g: nx.Graph,
    dim: int,
    pivots: int,
    seed: Optional[int],
) -> Dict[Any, np.ndarray]:
    """Run PMDS on ``g`` and normalize coordinates like coarsened PMDS."""
    nodes = list(g.nodes)
    n = len(nodes)
    pmds_pivots = min(pivots, n)
    if pmds_pivots >= n and n > dim:
        pmds_pivots = n - 1
    coords = pmds_layout(g, dim=dim, pivots=pmds_pivots, seed=seed)
    xyz = np.vstack([coords[node] for node in nodes])
    xyz = normalize_layout_coordinates(xyz)
    return {nodes[i]: xyz[i] for i in range(len(nodes))}


def coarsened_pmds_layout(
    g: nx.Graph,
    dim: int = 3,
    resolution: float = 1.0,
    pivots: int = 200,
    n_iter: int = 10,
    jitter_sd: float = 1e-2,
    weight_edges_by: Literal["tp", "crossing_edges"] = "tp",
    seed: Optional[int] = None,
) -> Dict[Any, np.ndarray]:
    """Compute a coarse-to-fine PMDS layout using Leiden clustering.

    This function implements an algorithm to compute a layout on a coarsened version
    of the graph. By coarsening the graph, it is possible to process large graphs
    faster and using less memory.

    The algorithm proceeds in three main stages:
    1. Cluster the graph using the Leiden method and create a coarsened version of
        the graph where each community is represented as a single node. Edge weights represent
        the number of connections between communities. The resolution parameter controls the
        granularity of the clustering, with higher values leading to more communities. Fewer
        communities will lead to faster computation but potentially less accurate layouts.
    2. Compute a layout for the coarsened graph using PMDS. The `weight_edges_by` parameter
        controls how edges are weighted in the coarsened graph. "tp" uses bidirectional transition
        probabilities, while "crossing_edges" uses 1 divided by the number of edges crossing
        between communities.
    3. Each node in the original graph is assigned the coordinates of its corresponding
        community in the coarsened graph. Then, the nodes are iteratively "wiggled" by replacing
        their coordinates with a weighted average of their neighbors' coordinates + some random
        jitter (`jitter_sd`).

    When the graph has fewer nodes than ``pivots``, or Leiden produces too few
    communities to embed, the layout falls back to PMDS on the original graph.

    Args:
        g: A connected NetworkX graph.
        dim: Number of output dimensions (default 3).
        resolution: Leiden clustering resolution parameter. Higher values lead to more communities
        and finer granularity but lower computational efficiency.
        pivots: Number of pivots for PMDS at the coarse level.
        n_iter: Number of refinement iterations.
        jitter_sd: Standard deviation of random jitter added at each iteration.
        weight_edges_by: How to weight edges in the coarse graph ("tp" for
            transition probability, "crossing_edges" for inverse crossing count).
        seed: Optional random seed for reproducibility.

    Returns:
        Dictionary mapping node IDs to coordinate arrays of shape (dim,).

    Raises:
        ValueError: If the graph is not connected.
        ValueError: If the graph is directed.
        ValueError: If the dim is not 2 or 3.
        ValueError: If the resolution is not between 0.01 and 10.
        ValueError: If pivots is not between 10 and 1000.
        ValueError: If n_iter is not between 1 and 100.
        ValueError: If jitter_sd is not between 0.001 and 0.1.
        ValueError: If weight_edges_by is not "tp" or "crossing_edges".
        ValueError: If seed is not an integer or None.

    """
    _validate_coarsened_pmds_parameters(
        g, dim, resolution, pivots, n_iter, jitter_sd, weight_edges_by, seed
    )

    n_nodes = len(g.nodes)
    n_edges = len(g.edges)

    # Coarsening is for graphs larger than the pivot set. On smaller graphs
    # the default pivots=200 would previously raise, even though PNA Components
    # (and filtered subsets) can be well below that size.
    if pivots >= n_nodes:
        return _pmds_layout_normalized(g, dim=dim, pivots=n_nodes, seed=seed)

    # Normalize resolution parameter to fit PNA graphs
    # Here we use the number of edges to scale the resolution parameter
    res = resolution * n_edges / 1000

    # Run Leiden community detection
    nodes = list(g.nodes)
    node_to_idx = {node: idx for idx, node in enumerate(nodes)}
    u_indices: list[int] = []
    v_indices: list[int] = []
    for u, v in g.edges():
        u_indices.append(node_to_idx[u])
        v_indices.append(node_to_idx[v])

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        edges_path = tmp_path / "edges.parquet"
        partitions_path = tmp_path / "partitions.parquet"
        pl.DataFrame(
            {
                "umi1": pl.Series(u_indices, dtype=pl.UInt64),
                "umi2": pl.Series(v_indices, dtype=pl.UInt64),
            }
        ).write_parquet(edges_path)
        run_leiden(
            parquet_file=str(edges_path),
            resolution=res,
            max_iteration=None,
            partition=None,
            output=str(partitions_path),
            randomness=0.001,
            seed=seed if seed is not None else 42,
        )
        partitions = pl.read_parquet(partitions_path)

    membership = np.empty(n_nodes, dtype=np.int64)
    membership[partitions["umi"].to_numpy()] = partitions["partition_id"].to_numpy()

    unique_communities, node_to_community_idx = np.unique(
        membership, return_inverse=True
    )
    n_communities = len(unique_communities)

    if n_communities <= dim:
        # Size pivots from the full graph, as in the small-graph fallback.
        # Reusing the coarse-level pivot count can fall below pmds_layout's
        # 0.2 * n lower bound even when the caller passed a valid pivots.
        return _pmds_layout_normalized(g, dim=dim, pivots=n_nodes, seed=seed)

    A_orig = nx.to_scipy_sparse_array(g, nodelist=nodes, weight=None, format="csr")

    # Create a cluster-level adjacency matrix by summing connections between clusters
    data = np.ones(n_nodes)
    row_indices = np.arange(n_nodes)
    col_indices = node_to_community_idx
    mm = sp.sparse.csr_matrix(
        (data, (row_indices, col_indices)), shape=(n_nodes, n_communities)
    )
    cl_counts = mm.T @ A_orig @ mm
    # Remove internal cluster connections by setting the diagonal to zero
    cl_counts.setdiag(0)
    cl_counts.eliminate_zeros()

    g_small = nx.from_scipy_sparse_array(cl_counts)

    small_pivots = min(pivots, len(g_small.nodes))

    if weight_edges_by == "tp":
        xyz_small_dict = pmds_layout(
            g_small, dim=dim, pivots=small_pivots, weights="prob_dist", seed=seed
        )
    else:
        weights = np.array([1.0 / d["weight"] for _, _, d in g_small.edges(data=True)])
        xyz_small_dict = pmds_layout(
            g_small, dim=dim, pivots=small_pivots, weights=weights, seed=seed
        )

    xyz_small = np.zeros((n_communities, dim))
    small_nodes = list(g_small.nodes)
    for i, node in enumerate(small_nodes):
        xyz_small[node] = xyz_small_dict[node]

    xyz_small = normalize_layout_coordinates(xyz_small)

    # Assign the coordinates of the coarsened graph to the original nodes
    xyz_full = xyz_small[node_to_community_idx]

    A_orig_with_self = A_orig + sp.sparse.eye(n_nodes, format="csr")

    rows, cols_idx = A_orig_with_self.nonzero()
    keep_within = node_to_community_idx[rows] == node_to_community_idx[cols_idx]

    A_within = sp.sparse.csr_matrix(
        (A_orig_with_self.data * keep_within, (rows, cols_idx)),
        shape=A_orig_with_self.shape,
    )
    A_within.eliminate_zeros()

    A_between = sp.sparse.csr_matrix(
        (A_orig_with_self.data * (~keep_within), (rows, cols_idx)),
        shape=A_orig_with_self.shape,
    )
    A_between.eliminate_zeros()

    def row_norm(mat):
        row_sums = np.array(mat.sum(axis=1)).flatten()
        # Use np.errstate to ignore divide by zero warnings, and set the
        # inverse of zero sums to zero
        with np.errstate(divide="ignore"):
            inv_row_sums = np.where(row_sums > 0, 1.0 / row_sums, 0.0)
        return sp.sparse.diags(inv_row_sums) @ mat

    P_within = row_norm(A_within)
    P_between = row_norm(A_between)

    P = P_within + P_between
    P = row_norm(P)

    if seed is not None:
        np.random.seed(seed)

    for _ in range(n_iter):
        xyz_full += np.random.normal(scale=jitter_sd, size=xyz_full.shape)
        xyz_full = P @ xyz_full

    xyz_full = normalize_layout_coordinates(xyz_full)

    return {nodes[i]: xyz_full[i] for i in range(n_nodes)}


def _spectral_layout_eigen(g, nodes, dim, normalize, seed):
    """Compute spectral layout coordinates via eigendecomposition of the graph Laplacian.

    Compute the spectral layout coordinates by eigendecomposition of the
    (optionally) symmetrically normalized graph Laplacian.
    """
    # Get the (sparse) adjacency matrix A
    A = nx.to_scipy_sparse_array(g, nodelist=nodes, weight=None, format="csr")

    # Build the Laplacian
    if normalize:
        # Symmetrically normalized Laplacian: L_sym = D^(-1/2) L D^(-1/2)
        L = sp.sparse.csgraph.laplacian(A, normed=True)

        # Diagonal inverse square root degree matrix
        degrees = np.asarray(A.sum(axis=1)).ravel()
        diag_inv_sqrt = sp.sparse.diags(1.0 / np.sqrt(degrees))
    else:
        # Non-normalized Laplacian
        L = sp.sparse.csgraph.laplacian(A, normed=False)

    # Get matrix dimension
    N = L.shape[0]

    # Build starting vector from seed
    rng = np.random.default_rng(seed)
    v0 = rng.standard_normal(N)

    # Check condition for k vs N
    k = dim + 1
    if not k < N:
        raise ValueError(
            f"method='eigen' with dim={dim} requires a component "
            f"with more than {k} nodes, but got {N}"
        )

    # Compute eigenpairs (k=dim + 1 to account for trivial 0-eigenvalue)
    vals, vecs = sp.sparse.linalg.eigsh(L, k=k, which="SM", v0=v0, tol=0)

    # Exclude trivial eigenvector
    order = np.argsort(vals)
    raw_coordinates = vecs[:, order[1:k]]

    if normalize:
        # De-normalize
        raw_coordinates = diag_inv_sqrt @ raw_coordinates

    return raw_coordinates


def _spectral_layout_psvd(g, nodes, dim, seed):
    """Compute spectral layout coordinates via partial SVD of the biadjacency matrix.

    Compute the spectral layout coordinates by partial singular value decomposition
    of the degree-normalized biadjacency matrix.
    """
    # Identify and order node sets, check partitioning
    pixel_type = nx.get_node_attributes(g, "pixel_type")
    nodes_u = [node for node in nodes if pixel_type.get(node) == "A"]
    nodes_v = [node for node in nodes if pixel_type.get(node) == "B"]

    if any({pixel_type.get(u), pixel_type.get(v)} != {"A", "B"} for u, v in g.edges()):
        raise ValueError(
            "The 'psvd' spectral method requires a bipartite graph whose "
            "nodes are partitioned exactly into 'A' and 'B' via the "
            "'pixel_type' attribute. Try method='eigen'."
        )

    # Compute the biadjacency matrix
    B = nx_bipartite.biadjacency_matrix(
        g, row_order=nodes_u, column_order=nodes_v, weight=None, format="csr"
    )

    # Get node degrees by summing in the biadjacency matrix
    degrees_u = np.asarray(B.sum(axis=1)).ravel()
    degrees_v = np.asarray(B.sum(axis=0)).ravel()

    # Define the inverse square root diagonal matrices
    diag_inv_sqrt_u = sp.sparse.diags(1.0 / np.sqrt(degrees_u))
    diag_inv_sqrt_v = sp.sparse.diags(1.0 / np.sqrt(degrees_v))

    # Compute the normalized biadjacency matrix
    B_norm = diag_inv_sqrt_u @ B @ diag_inv_sqrt_v

    # Get matrix order
    M, N = B_norm.shape

    # Get starting vector from seed
    rng = np.random.default_rng(seed)
    v0 = rng.standard_normal(min(M, N))

    # Check condition for k vs matrix size
    # (Note: k is guaranteed greater or equal to 1 because of input validation of "dim")
    # (Note: using kmax=min(M, N)-1 covers all cases for the condition [SciPy 1.18.0])
    k = dim + 1
    kmax = min(M, N) - 1
    if not k <= kmax:
        raise ValueError(
            f"method='psvd' with dim={dim} requires a bipartite graph "
            f"whose partition sizes M, N satisfy {k} <= min(M, N) - 1, "
            f"but got M = {M}, N = {N} (gives min(M, N) - 1 = {kmax}). "
            f"Try method='eigen'."
        )

    # Do partial singular value decomposition
    # (k=dim + 1 to account for trivial 0-eigenvalue)
    vecs_u, s, vecs_v_t = sp.sparse.linalg.svds(B_norm, k=k, v0=v0, tol=0)

    # Sort by descending and exclude trivial value, transpose
    selection = np.argsort(s)[::-1][1:k]

    vecs_v = vecs_v_t.T

    # De-normalize (random-walk rescale)
    raw_coords_u = diag_inv_sqrt_u @ vecs_u[:, selection]
    raw_coords_v = diag_inv_sqrt_v @ vecs_v[:, selection]

    # Return coordinates by initial node order
    raw_coords_unord = np.concatenate([raw_coords_u, raw_coords_v], axis=0)

    nodes_uv = nodes_u + nodes_v
    position = {node: i for i, node in enumerate(nodes_uv)}
    order = [position[node] for node in nodes]

    raw_coordinates = raw_coords_unord[order]

    return raw_coordinates


def spectral_layout(
    g: nx.Graph,
    dim: int = 3,
    normalize: bool = True,
    seed: Optional[int] = None,
    method: Literal["eigen", "psvd"] = "psvd",
):
    """Use a spectral layout algorithm to compute coordinates from a graph.

    The spectral layout algorithm computes ``dim`` eigenvectors of the graph Laplacian
    corresponding to the smallest non-zero eigenvalues. The layout coordinates
    are derived from the vectors by using each eigenvector as an embedding axis.
    Resulting coordinates are normalized (centered at origin and scaled by median
    radius) before return.

    Args:
        g: A connected NetworkX graph.
        dim: Number of output dimension (3 by default).
        normalize: If the symmetrically normalized Laplacian should be used in the
        computations. Note that ``normalize=False`` is incompatible with
        ``method='psvd'``. Defaults to ``True``.
        seed: Optional random seed.
        method: Which computational method to use. ``'eigen'`` uses an eigensolver to
        compute the eigenvectors, while ``'psvd'`` solves an equivalent partial singular
        value decomposition problem. Solutions generated by the different approaches are
        equivalent, but ``'psvd'``is generally faster.

    Returns:
        Dictionary mapping each node in ``g`` to its normalized layout coordinates as a
        one-dimensional array with length ``dim``.

    Raises:
        ValueError: If the graph (``g``) does not have more than 1 node.
        ValueError: If the graph is directed.
        ValueError: If the graph is not connected.
        ValueError: If ``dim`` is not 2 or 3.
        ValueError: If ``method`` is not 'eigen' or 'psvd'.
        ValueError: If ``method`` is ``'psvd'`` and ``normalize`` is ``False``.
        ValueError: If using ``'eigen'`` and the number ``dim + 1`` is not less than the
        number of nodes in the input graph.
        ValueError: If using the ``'psvd'`` method and ``g`` isn't a bipartite graph whose
        nodes are partitioned exactly into 'A' and 'B' via the 'pixel_type' attribute.
        ValueError: If using ``'psvd'`` and ``g`` is not a bipartite graph whose partition
        sizes ``M``, ``N`` satisfy ``dim + 1 <= min(M, N) - 1``.

    """
    # Validate inputs
    if g.number_of_nodes() in (0, 1):
        raise ValueError("g must have more than 1 node.")
    if g.is_directed():
        raise ValueError("g must be an undirected graph.")
    if not nx.is_connected(g):
        raise ValueError("g must be connected.")
    if dim not in (2, 3):
        raise ValueError("dim must be 2 or 3.")
    if method not in ("eigen", "psvd"):
        raise ValueError("method must be 'eigen' or 'psvd'.")
    if method == "psvd" and not normalize:
        raise ValueError(
            "normalize=False is not supported for method='psvd'. "
            "Use normalize=True or switch to method='eigen' "
            "and keep normalize=False for non-normalized."
        )

    # Get nodes
    nodes = list(g.nodes)

    # Determine method and compute raw coordinates
    if method == "psvd":
        raw_coordinates = _spectral_layout_psvd(
            g,
            nodes=nodes,
            dim=dim,
            seed=seed,
        )
    elif method == "eigen":
        raw_coordinates = _spectral_layout_eigen(
            g,
            nodes=nodes,
            dim=dim,
            normalize=normalize,
            seed=seed,
        )

    # Return normalized coordinates
    coordinates = normalize_layout_coordinates(raw_coordinates)

    return {nodes[i]: coordinates[i, :] for i in range(len(nodes))}


def _prob_edge_weights(
    g: nx.Graph,
    k: int = 5,
) -> np.ndarray:
    """Compute edge weights based on k-step transition probabilities.

    The transition probabilities are computed using powers of the
    stochastic matrix of the graph with self-loops allowed. Self-loops
    are necessary for bipartite graphs and without them many transitions
    will be impossible. For instance, if we have a bipartite graph with
    A nodes and B nodes where A can only be connected with B and vice versa,
    there is no possible 2-step path from an A node to a B node. However,
    if we allow self-loops, we can go from an A node to itself and then to
    a B node in two steps. By allowing self-loops, we make all transitions
    within the neighborhood k possible.

    The transition probabilities are computed for a k-step random walk
    by taking the k'th power of the stochastic matrix. Transition
    probabilities are not symmetric, i.e. it matters what node we start
    from. The probability of going from i to j in k steps
    is not the same as the probability of going from j to i in k steps.
    This is impractical for layout algorithms that require a single weight
    per edge. To make the transition probabilities symmetric, we multiply
    the transition probabilities in both directions (pk(i, j) * pk(j, i)).
    This way, we get the probability of going from i to j in k steps and then
    back again in k steps, so it no longer matters if we start in i or j.

    Once we have computed the transition probabilities for all k-step
    paths, we then extract the probabilities for the edges in the original
    graph.

    If we consider an edge (u, v) in the original graph, we now have
    the probability of a random walker going from u to v in k steps and then
    back again in k steps with self-loops allowed. If u anv v are well
    connected (if there are many possible k-step paths between them), this
    probability should be high.

    Args:
        g: A networkx graph object
        k: The number of steps in the random walk

    Returns:
        An array of edge weights (np.array)

    Raises:
        ValueError: if conditions are not met
    """
    # Check that k is an integer between 1 and 10
    if not isinstance(k, int) and k < 1 or k > 10:
        raise ValueError("'k' must be an integer between 1 and 10.")

    # Get the adjacency matrix. By default it is order by the nodes
    A = nx.to_scipy_sparse_array(g, weight=None, format="csr")

    # Add 1 to the diagonal to allow self-loops
    A = A + sp.sparse.diags_array([1] * A.shape[0], format="csr", dtype=A.dtype)

    # Divide by row sum to get the stochastic matrix
    D = sp.sparse.diags_array(1 / A.sum(axis=1), format="csr", dtype=None)
    P = D @ A

    # Compute the transition probabilities for a k-step walk
    min_weight = 0.001  # To avoid having the sparse matrix grow too dense
    P_step = mat_pow(P, k, prune_threshold=min_weight)
    P_step = (P_step + min_weight * P) / (
        1 + min_weight
    )  # Ensure that the original values are not pruned

    # Keep edges from original graph
    P_step = P_step.multiply(A)

    # Compute bi-directional transition probabilities which are symmetric.
    # Now we get the probability of going from i to j and back again in k
    # steps, so it no longer matters if we start in i or j.
    P_step_bidirectional = P_step.multiply(P_step.T)

    # Extract the transition probabilities for edges in g
    edges = np.array(g.edges)
    nodes = np.array(g.nodes)

    # Get end node IDs for the edges
    node_from = edges[:, 0]
    node_to = edges[:, 1]

    # Find the correct positions to extract from the probability matrix
    index_dict = {val: idx for idx, val in enumerate(nodes)}
    vectorized_index = np.vectorize(lambda x: index_dict.get(x, -1))
    row_indices = vectorized_index(node_from)
    col_indices = vectorized_index(node_to)

    # Extract the probabilities
    edge_probs = np.asarray(P_step_bidirectional[row_indices, col_indices])

    return edge_probs


def _validate_coarsened_pmds_parameters(
    g,
    dim,
    resolution,
    pivots,
    n_iter,
    jitter_sd,
    weight_edges_by,
    seed,
):
    import networkx as nx

    if not isinstance(g, nx.Graph):
        raise ValueError("g must be a networkx.Graph instance.")
    if g.is_directed():
        raise ValueError("g must be undirected.")
    if not nx.is_connected(g):
        raise ValueError("g must be connected.")

    if dim not in (2, 3):
        raise ValueError("dim must be 2 or 3.")

    if not (isinstance(resolution, (float, int)) and 0.01 <= resolution <= 10):
        raise ValueError("resolution must be a float between 0.01 and 10.")

    if not (isinstance(pivots, int) and 10 <= pivots <= 1000):
        raise ValueError("pivots must be an integer between 10 and 1000.")

    if not (isinstance(n_iter, int) and 1 <= n_iter <= 100):
        raise ValueError("n_iter must be an integer between 1 and 100.")

    if not (isinstance(jitter_sd, (float, int)) and 0.001 <= float(jitter_sd) <= 0.1):
        raise ValueError("jitter_sd must be a float between 0.001 and 0.1.")

    if weight_edges_by not in ("tp", "crossing_edges"):
        raise ValueError('weight_edges_by must be either "tp" or "crossing_edges".')

    if seed is not None and not isinstance(seed, int):
        raise ValueError("seed must be an integer or None.")


def normalize_layout_coordinates(points: np.ndarray) -> np.ndarray:
    """Center layout coordinates at the origin and scale by median radius.

    Centers coordinates at 0 and scales them so that the median radius (distance
    from the origin) is exactly 1.

    Args:
        points: An N x D array of layout coordinates.

    Returns:
        Normalized coordinate array with the same shape as ``points``.

    """
    # Ensure input is a numpy array
    points = np.asarray(points)

    # 1. Center the coordinates by subtracting the mean of each axis
    # axis=0 computes the mean across the rows, giving a 1x3 vector [mean_x, mean_y, mean_z]
    centroid = np.mean(points, axis=0)
    centered_points = points - centroid

    # 2. Calculate the Euclidean distance (radius) of each point from the new origin (0, 0, 0)
    # axis=1 computes the norm across the columns for each individual point
    radii = np.linalg.norm(centered_points, axis=1)

    # 3. Find the median radius
    median_radius = np.median(radii)

    # Guard against division by zero if all points are exactly at the same spot
    if median_radius == 0:
        raise ValueError("The median radius is 0. Cannot scale the points.")

    # 4. Scale the coordinates so the median radius becomes 1
    normalized_points = centered_points / median_radius

    return normalized_points
