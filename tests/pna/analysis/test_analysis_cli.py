"""Copyright © 2025 Pixelgen Technologies AB."""

import json
import shutil

from click.testing import CliRunner

from pixelator import cli
from pixelator.pna.pixeldataset import read


def test_runs_ok(synthetic_analysis_pxl_file, tmp_path):
    """The analysis command adds proximity, SVD, k-core and degree results.

    Args:
        synthetic_analysis_pxl_file: synthetic analysis pxl file.
        tmp_path: tmp path.
    """
    # The output file name is derived from the input file name, so the input is
    # copied under the name of a real layout file.
    input_pxl = tmp_path / "PNA055_Sample07_S7.layout.pxl"
    shutil.copy(synthetic_analysis_pxl_file, input_pxl)
    output_dir = tmp_path / "output"

    args = [
        "--cores",
        "1",
        "single-cell-pna",
        "analysis",
        str(input_pxl),
        "--output",
        str(output_dir),
        "--compute-proximity",
        "--compute-svd-var-explained",
        "--svd-nbr-of-pivots",
        "10",
        "--compute-k-cores",
        "--compute-degree-distribution",
    ]
    result = CliRunner().invoke(cli.main_cli, args)

    assert result.exit_code == 0

    analyzed = read(output_dir / "analysis" / "PNA055_Sample07_S7.analysis.pxl")

    # `--compute-proximity`
    assert not analyzed.proximity().is_empty()

    # `--compute-k-cores`
    obs = analyzed.adata().obs
    assert "k_core_1" in obs.columns
    assert "k_core_2" in obs.columns
    assert "k_core_3" in obs.columns
    assert "average_k_core" in obs.columns

    # `--compute-svd-var-explained`
    assert "svd_var_expl_s1" in obs.columns
    assert "svd_var_expl_s2" in obs.columns
    assert "svd_var_expl_s3" in obs.columns

    # `--compute-degree-distribution`
    assert "umi1_mean_degree" in obs.columns
    assert "umi2_mean_degree" in obs.columns
    report = json.loads(
        (output_dir / "analysis" / "PNA055_Sample07_S7.report.json").read_text()
    )
    node_degrees = report["node_degrees"]
    assert node_degrees["umi1_degree_distribution"]
    assert node_degrees["umi2_degree_distribution"]
    assert node_degrees["median_umi1_mean_degree"] == obs["umi1_mean_degree"].median()
    assert node_degrees["median_umi2_mean_degree"] == obs["umi2_mean_degree"].median()
