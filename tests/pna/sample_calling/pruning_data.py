"""A small pool whose pruning is worked out by hand.

Component ``c1`` is called as sample A (four ``H-1`` UMIs against two ``H-2``).
Removing the incompatible ``H-2`` UMIs 7 and 10 also removes:

- the piece {umi1 8, umi1 9, umi2 102}, only reached through UMI 7 (stranded),
- umi2 104, whose only edge goes to UMI 10 (orphaned).

That is 2 incompatible UMIs and 4 other removed UMIs. The five
edges around umi2 101 remain. Component ``c2`` has no incompatible UMI and
``c3`` is undetermined, so both keep all their edges.

Copyright © 2026 Pixelgen Technologies AB.
"""

from pixelator.pna.sample_calling.hash_antibodies import HashedAntibodyMapping

PRUNING_MAPPING = HashedAntibodyMapping(
    {"A": ["H-1"], "B": ["H-2"]}, all_hashing_antibodies=["H-1", "H-2"]
)

# (umi1, umi2, marker_1, marker_2, component)
PRUNING_EDGES = [
    # c1: main piece around umi2 101
    (1, 101, "H-1", "X", "c1"),
    (2, 101, "H-1", "X", "c1"),
    (3, 101, "H-1", "X", "c1"),
    (5, 101, "H-1", "X", "c1"),
    (6, 101, "X", "X", "c1"),
    # c1: incompatible UMI 7 bridges to the piece around umi2 102
    (7, 101, "H-2", "X", "c1"),
    (7, 102, "H-2", "Y", "c1"),
    (8, 102, "X", "Y", "c1"),
    (9, 102, "X", "Y", "c1"),
    # c1: incompatible UMI 10 is the only neighbour of umi2 104
    (10, 104, "H-2", "X", "c1"),
    # c2: called A, nothing to remove
    (21, 201, "H-1", "X", "c2"),
    (22, 201, "H-1", "Y", "c2"),
    # c3: tied hashes, undetermined at threshold 1.5, keeps the H-2 edge
    (31, 301, "H-1", "X", "c3"),
    (32, 301, "H-2", "X", "c3"),
]

# The edges left after pruning: the five c1 edges around umi2 101 without
# UMI 7, and every edge of c2 and c3.
PRUNED_EDGES = [
    (1, 101, "H-1", "X", "c1"),
    (2, 101, "H-1", "X", "c1"),
    (3, 101, "H-1", "X", "c1"),
    (5, 101, "H-1", "X", "c1"),
    (6, 101, "X", "X", "c1"),
    (21, 201, "H-1", "X", "c2"),
    (22, 201, "H-1", "Y", "c2"),
    (31, 301, "H-1", "X", "c3"),
    (32, 301, "H-2", "X", "c3"),
]
