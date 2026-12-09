"""Grouping of components into batches of a bounded number of edges.

Copyright © 2026 Pixelgen Technologies AB.
"""

# Components are processed in batches of about this many edges. A batch holds whole
# components, so a larger component forms a batch of its own.
DEFAULT_BATCH_EDGES = 20_000_000


def plan_component_batches(
    component_sizes: list[tuple[str, int]], batch_edges: int
) -> list[list[str]]:
    """Group consecutive components into batches of about ``batch_edges`` edges.

    A batch is closed as soon as it reaches ``batch_edges``, so a component with
    more edges than that ends up in a batch of its own.

    Args:
        component_sizes: ``(component, number of edges)`` pairs, in the order the
            batches should follow.
        batch_edges: Number of edges a batch is filled to.

    Returns:
        The component names of each batch, in order.

    """
    batches: list[list[str]] = []
    batch: list[str] = []
    edges_in_batch = 0
    for component, n_edges in component_sizes:
        batch.append(component)
        edges_in_batch += n_edges
        if edges_in_batch >= batch_edges:
            batches.append(batch)
            batch = []
            edges_in_batch = 0
    if batch:
        batches.append(batch)
    return batches
