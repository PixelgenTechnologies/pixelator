"""Tests for GraphCollapseSampleReport.

Copyright © 2026 Pixelgen Technologies AB.
"""

import json
from pathlib import Path

from pixelator.pna.graph_collapse.report import GraphCollapseSampleReport


def _fields(**overrides) -> dict:
    """The JSON fields of an otherwise valid report, replaceable per test."""
    fields = {
        "product_id": "single-cell-pna",
        "sample_id": "sample",
        "component_count": 2,
        "umis_input": 100,
        "umis_output": 97,
        "reads_input": 1000,
        "reads_output": 1000,
        "nodes_considered": 10,
        "targets_found": 3,
        "bfs_distance_distribution": {2: 2, 4: 1},
        "distance_metric": "levenshtein",
        "distance_threshold": 2,
        "umi_distance_distribution": {1: 2, 2: 1},
        "nodes_collapsed": 3,
    }
    fields.update(overrides)
    return fields
