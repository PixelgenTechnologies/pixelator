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


def test_report_round_trips_through_json_under_the_new_name(tmp_path: Path):
    """The distribution is written as `umi_distance_distribution` and read back."""
    path = tmp_path / "sample.report.json"
    GraphCollapseSampleReport(**_fields()).write_json_file(path)

    data = json.loads(path.read_text())
    assert "umi_distance_distribution" in data
    assert "hamming_distance_distribution" not in data

    loaded = GraphCollapseSampleReport.from_json(path)
    assert loaded.umi_distance_distribution == {1: 2, 2: 1}


def test_report_written_before_the_rename_still_loads(tmp_path: Path):
    """An older report stores the distribution as `hamming_distance_distribution`."""
    fields = _fields()
    for key in ("umi_distance_distribution", "distance_metric", "distance_threshold"):
        del fields[key]
    fields["hamming_distance_distribution"] = {1: 2, 2: 1}
    path = tmp_path / "sample.report.json"
    path.write_text(json.dumps(fields))

    loaded = GraphCollapseSampleReport.from_json(path)
    assert loaded.umi_distance_distribution == {1: 2, 2: 1}
    assert loaded.distance_metric == "hamming"
