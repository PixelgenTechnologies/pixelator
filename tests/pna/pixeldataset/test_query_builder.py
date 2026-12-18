"""Copyright © 2025 Pixelgen Technologies AB."""

from pixelator.pna.pixeldataset.io import QueryBuilder


def test_edgelist_query_for_single_component_uses_equality():
    """Verify edgelist query for single component uses equality."""
    query = QueryBuilder().edgelist_query(["c1"])
    assert "component = $components" in query.sql
    assert query.params == {"components": "c1"}


def test_edgelist_query_for_multiple_components_uses_in_clause():
    """Verify edgelist query for multiple components uses in clause."""
    query = QueryBuilder().edgelist_query(["c1", "c2"])
    assert "component IN $components" in query.sql
    assert query.params == {"components": ["c1", "c2"]}


def test_proximity_query_contains_marker_filter_when_markers_provided():
    """Verify proximity query contains marker filter when markers provided."""
    query = QueryBuilder().proximity_query(["c1"], ["M1", "M2"])
    assert "(marker_1 IN $markers AND marker_2 IN $markers)" in query.sql
    assert query.params == {"components": "c1", "markers": ["M1", "M2"]}


def test_proximity_query_without_markers_uses_true_guard():
    """Verify proximity query without markers uses true guard."""
    query = QueryBuilder().proximity_query(["c1"], None)
    assert "(marker_1 IN $markers AND marker_2 IN $markers)" not in query.sql
    assert query.params == {"components": "c1"}


def test_proximity_threshold_queries_use_equality_for_single_marker():
    """Single-marker threshold queries must use = $markers to match the scalar binding."""
    qb = QueryBuilder()
    for query in (
        qb.proximity_query(["c1"], ["M1"], passing_markers_table="_passing"),
        qb.proximity_len_query(["c1"], ["M1"], passing_markers_table="_passing"),
    ):
        assert "(p.marker_1 = $markers AND p.marker_2 = $markers)" in query.sql
        assert "IN $markers" not in query.sql
        assert query.params == {"components": "c1", "markers": "M1"}
