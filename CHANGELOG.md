# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.34.0](https://github.com/PixelgenTechnologies/pixelator/compare/v0.33.0...v0.34.0) (2026-12-18)


### ⚠ BREAKING CHANGES

* upgrade DuckDB to 2.x and adopt v2.0.0+ .pxl storage format ([#594](https://github.com/PixelgenTechnologies/pixelator/issues/594))
* Add Levenshtein as option for graph-collapse distance metric. ([#587](https://github.com/PixelgenTechnologies/pixelator/issues/587))

### Features

* Add Levenshtein as option for graph-collapse distance metric. ([#587](https://github.com/PixelgenTechnologies/pixelator/issues/587)) ([7bef18a](https://github.com/PixelgenTechnologies/pixelator/commit/7bef18a67a61f4890dc4b62550348cd05080011f))
* **annotate:** port two-stage F-weighted NNLS and doublet scoring from pixelatorR ([#595](https://github.com/PixelgenTechnologies/pixelator/issues/595)) ([1ee7f41](https://github.com/PixelgenTechnologies/pixelator/commit/1ee7f41f866f2e31c9b947b2e3a5f88c88e2065d))
* **sample-calling:** add --memory option to bound output pxl writer memory ([d42e515](https://github.com/PixelgenTechnologies/pixelator/commit/d42e5156fe996e477e20a35b2fe49969ec8c5d7a))
* upgrade DuckDB to 2.x and adopt v2.0.0+ .pxl storage format ([#594](https://github.com/PixelgenTechnologies/pixelator/issues/594)) ([2edb3b8](https://github.com/PixelgenTechnologies/pixelator/commit/2edb3b800723fde8ee59cad571801b3597ca3154))


### Bug Fixes

* **deps:** bump semver and filelock to resolve Dependabot alerts ([#593](https://github.com/PixelgenTechnologies/pixelator/issues/593)) ([6364f67](https://github.com/PixelgenTechnologies/pixelator/commit/6364f67356031d14f90830a6000f2f965fd33f72))
* **pna:** apply DuckDB memory limits accurately in MiB ([#592](https://github.com/PixelgenTechnologies/pixelator/issues/592)) ([0a37ac8](https://github.com/PixelgenTechnologies/pixelator/commit/0a37ac8635d66129145d3513f4fb499b12e8d2a0))
* **pna:** shut down loky workers after parallel component execution ([d42e515](https://github.com/PixelgenTechnologies/pixelator/commit/d42e5156fe996e477e20a35b2fe49969ec8c5d7a))
* **pna:** write null pxl files for samples without cells in sample calling ([#589](https://github.com/PixelgenTechnologies/pixelator/issues/589)) ([73baa98](https://github.com/PixelgenTechnologies/pixelator/commit/73baa98e3372b5b88520b25be66f7c0be2a75612))


### Performance Improvements

* **pna:** vectorize calculate_differential_proximity ([#596](https://github.com/PixelgenTechnologies/pixelator/issues/596)) ([11952fc](https://github.com/PixelgenTechnologies/pixelator/commit/11952fc9817d67f0684eb3e9fd03d9a212c7668f))

## [0.33.0](https://github.com/PixelgenTechnologies/pixelator/compare/v0.32.1...v0.33.0) (2026-12-03)


### ⚠ BREAKING CHANGES

* switch to using marker edge frequencies for calculating expected jcounts ([#539](https://github.com/PixelgenTechnologies/pixelator/issues/539))
* drop support for Python 3.11 ([#547](https://github.com/PixelgenTechnologies/pixelator/issues/547))

### Features

* Bump pixelator-core to 2.0.0 ([#551](https://github.com/PixelgenTechnologies/pixelator/issues/551)) ([4276b84](https://github.com/PixelgenTechnologies/pixelator/commit/4276b840c9647b08a8c3107fa699410359071477))
* **deps:** bump pixelgen-pixelator-core to 3.0.0 ([#542](https://github.com/PixelgenTechnologies/pixelator/issues/542)) ([a24a9c6](https://github.com/PixelgenTechnologies/pixelator/commit/a24a9c6c5f90408e9c451e0f8a92c4a6b8d77ae4))
* drop support for Python 3.11 ([#547](https://github.com/PixelgenTechnologies/pixelator/issues/547)) ([a4f9ff0](https://github.com/PixelgenTechnologies/pixelator/commit/a4f9ff05c3be866c01b297c76252c03d12f654ff))
* improve graph diagnostic logs ([#559](https://github.com/PixelgenTechnologies/pixelator/issues/559)) ([7d6cf70](https://github.com/PixelgenTechnologies/pixelator/commit/7d6cf70f056582437acbd905ded2fa8c67049492))
* remove deprecated amplicon, demux, collapse and combine-collapse ([#546](https://github.com/PixelgenTechnologies/pixelator/issues/546)) ([6de341a](https://github.com/PixelgenTechnologies/pixelator/commit/6de341a945665c309f19688eb823902d364d36fd))
* support Python 3.14 and use it as the container runtime ([#549](https://github.com/PixelgenTechnologies/pixelator/issues/549)) ([be051da](https://github.com/PixelgenTechnologies/pixelator/commit/be051dad4a62da7bc932e9008de000817b81db51))
* switch to using marker edge frequencies for calculating expected jcounts ([#539](https://github.com/PixelgenTechnologies/pixelator/issues/539)) ([7417396](https://github.com/PixelgenTechnologies/pixelator/commit/74173960b56f1669c44a47c044782b3d66de5b36))


### Bug Fixes

* **annotate:** center query by reference mean in scanpy PCA projection ([#566](https://github.com/PixelgenTechnologies/pixelator/issues/566)) ([b9dae61](https://github.com/PixelgenTechnologies/pixelator/commit/b9dae614dab4138388903727e9a06b1895070489))
* **cli:** restrict log listener unpickler to block pickle globals ([#562](https://github.com/PixelgenTechnologies/pixelator/issues/562)) ([7cb462e](https://github.com/PixelgenTechnologies/pixelator/commit/7cb462ee39fd4832bc73710725d2e7c77042d7a4))
* compute node degree distribution in analysis and fix graph node saturation ([#582](https://github.com/PixelgenTechnologies/pixelator/issues/582)) ([8ab3a53](https://github.com/PixelgenTechnologies/pixelator/commit/8ab3a532b5d047a681a935861bfd35172ef74199))
* **deps:** bump pixelgen-pixelator-core to 3.0.1 ([#584](https://github.com/PixelgenTechnologies/pixelator/issues/584)) ([f0b9f67](https://github.com/PixelgenTechnologies/pixelator/commit/f0b9f6753358f53f22c31dec95f8738784b3ff67))
* Increase edgelist read-drop tolerance from 50 percent to 75 percent ([#583](https://github.com/PixelgenTechnologies/pixelator/issues/583)) ([0210a4f](https://github.com/PixelgenTechnologies/pixelator/commit/0210a4f58828ec5a051ed1f89edb0ef1c58d9eff))
* **layout:** refuse component ids that are not a single path segment ([#575](https://github.com/PixelgenTechnologies/pixelator/issues/575)) ([82963fa](https://github.com/PixelgenTechnologies/pixelator/commit/82963faa5fb2eda6a4541306f1597151c82c0222))
* **pna:** bind parquet paths in graph-building DuckDB queries ([#579](https://github.com/PixelgenTechnologies/pixelator/issues/579)) ([b33f973](https://github.com/PixelgenTechnologies/pixelator/commit/b33f973dba8625bdd1bbaead321a2a8102e19b2a))
* **pna:** compute clr and log1p from X on read instead of storing them ([#556](https://github.com/PixelgenTechnologies/pixelator/issues/556)) ([2697e84](https://github.com/PixelgenTechnologies/pixelator/commit/2697e8443411e59da534eea2a7a478a6ea6bfd9c))
* **pna:** drop marker sequence columns from graph output ([#555](https://github.com/PixelgenTechnologies/pixelator/issues/555)) ([ff2e20d](https://github.com/PixelgenTechnologies/pixelator/commit/ff2e20d3c04743b7b3c696f0df0d8e8f2803ba00))
* **pna:** quote table and column names read from pxl files before using them in SQL ([#565](https://github.com/PixelgenTechnologies/pixelator/issues/565)) ([7aaac01](https://github.com/PixelgenTechnologies/pixelator/commit/7aaac016e3c32448703acb5d4b1b5dd87ccd4616))
* **pna:** reuse space when the pxl writer replaces a table ([#585](https://github.com/PixelgenTechnologies/pixelator/issues/585)) ([33ec852](https://github.com/PixelgenTechnologies/pixelator/commit/33ec85281d2c1abc06ecd2298ce6daf5c14b5a9d))
* prefer TMPDIR over /tmp for DuckDB spill ([#553](https://github.com/PixelgenTechnologies/pixelator/issues/553)) ([45a47c4](https://github.com/PixelgenTechnologies/pixelator/commit/45a47c43ec074c3f8ff9159064a2b3a2e00d49c9))
* **sample-calling:** reject sample names that are not plain file names ([#576](https://github.com/PixelgenTechnologies/pixelator/issues/576)) ([f1ed0eb](https://github.com/PixelgenTechnologies/pixelator/commit/f1ed0eb2fb1c38530847d12689986e8647af672a))


### Performance Improvements

* batch components in graph-collapse. ([#542](https://github.com/PixelgenTechnologies/pixelator/issues/542)) ([a24a9c6](https://github.com/PixelgenTechnologies/pixelator/commit/a24a9c6c5f90408e9c451e0f8a92c4a6b8d77ae4))

## [0.32.1](https://github.com/PixelgenTechnologies/pixelator/compare/v0.32.0...v0.32.1) (2026-11-16)


### Bug Fixes

* Commands exit with code 137 on DuckDB out-of-memory, instead of 1 ([#543](https://github.com/PixelgenTechnologies/pixelator/issues/543)) ([099ab75](https://github.com/PixelgenTechnologies/pixelator/commit/099ab755d9aa4eb887b496513af3ca8720d84910))
* **pna:** align node_marker_counts with graph node order in ACE ([#535](https://github.com/PixelgenTechnologies/pixelator/issues/535)) ([aecf2ad](https://github.com/PixelgenTechnologies/pixelator/commit/aecf2ada9b675538f9fe1fa76a1e982494fca42c))

## [0.32.0] - 2026-11-06

### Data Processing

#### Added
- `single-cell-pna edgelist` builds an edgelist directly from raw FASTQ reads.
- `single-cell-pna aggregate` collapses per-read edgelists into unique molecules.
- `single-cell-pna graph-collapse` merges likely UMI sequencing errors in a graph pxl file.
- `pixelator.testing` ships synthetic data generators (edgelists, pxl files, FASTQ reads).

#### Changed
- Enable graph multiplet recovery and edge-cycle verification by default.
- Set graph refinement Leiden resolution default to 0.5.
- Set graph max refinement recursion depth default to 3.
- Set graph initial and refinement max edges removed to 10 and 20.
- Set graph component size defaults to 8000 and 1,000,000.

## [0.31.0] - 2026-10-29

### Data Analysis

#### Added
- `pixelator.pna.analysis.differential_abundance` for marker differential abundance (Wilcoxon).
- `PNAPixelDataset.layouts()` computes layouts on the fly.
- Proximity helpers `summarize_proximity_scores`, `filter_proximity_scores` and `proximity_heatmap`.
- Conjugate segmentation helpers `cc_protein_weights`, `segment_cell`, `partition_counts` and `distance_from_node_set`.
- Combining pxl files with panels differing in patch version aligns marker names.
- Loading pxl files with conflicting marker ids raises unless `force=True`.

#### Changed
- Faceted `density_scatter_plot` estimates density per facet; `density_scope="joint"` restores old behavior.
- `density_scatter_plot` moved from `pixelator.mpx.plot` to `pixelator.plot`.
- `calculate_differential_proximity` counts missing scores as 0. The default metric is `log2_ratio`, groups under 10 cells are skipped, and `group_vars` repeats the comparison.
- Minimum supported Python version is now 3.11.

#### Deprecated
- `PNAPixelDataset.precomputed_layouts()`; use `layouts()` instead.

#### Removed
- Layouts `fruchterman_reingold(_3d)` and `kamada_kawai(_3d)`.

#### Fixed
- `PNAPixelDataset.proximity(calculate_from_edgelist=True)` now uses exact variance and a minimum standard deviation of 1.
- `Edgelist.to_record_batches` renames legacy `marker1`/`marker2` columns.
- `coarsened_pmds_layout` no longer fails on low `pivots` when Leiden yields few communities.

### Data Processing

#### Added
- `proxiome-v2-immuno-156-Whitlow-v2.0` panel: immuno-155 plus the Whitlow CAR marker.
- Samples with no cells above the size threshold no longer fail the pipeline.
- PNA graph step peels and reabsorbs the core-1 layer, improving runtime and memory.
- Graph report now includes core-1 layer size and absorption statistics.
- `PIXELATOR_DUCKDB_THREADS` environment variable sets the default DuckDB thread count.
- `--panel` can be repeated to combine panels; pxl files store their panel.
- Writing a pxl file with multiple sample identifiers raises an error.

#### Changed
- Output pxl metadata no longer has `panel_name` and `panel_version`.
- `PixelFileWriter` stores `edgelist`, `proximity` and `layouts` sorted by `component` and markers,
  which speeds up `component` filters on remote PXL files.
- `analysis --compute-proximity` computes expected join counts analytically, which is much faster.
- Updated pixelgen-pixelator-core to 1.0.2, reducing graph step peak memory by ~20%.
- `uei_count` is now optional on PNA edgelists.

#### Removed
- `--proximity-nbr-of-permutations` option of `single-cell-pna analysis`.
- Stale nf-core/pixelator integration tests and workflow.
- Molecular Pixelation (MPX) support; use a release before 0.31.0 for MPX data.
- `single-cell-pna graph_legacy` command; use `graph` instead.
- Tau metrics and aggregate statistics from the graph report.

#### Fixed
- Independent collapse stores `read_count` as `uint32`, so a molecule with more than 65535 reads no longer fails the output cast.
- Default core count respects CPU affinity and container CPU quotas.
- Analysis workers are pinned to one Polars, BLAS/OpenMP and DuckDB thread.
- Panel header parsing tolerates multiple trailing commas.

## [0.30.0] - 2026-08-05

### Added
- `pixelator.pna.analysis.comparison.compare_sample_pairs` and `compare_sample_pairs_by_gate`
   to check that pairs of PNA samples are similar in terms of abundance (mean marker CLR) and
   proximity (mean marker-pair proximity score) patterns, reporting the correlation between
   each pair. In case of gating (e.g. `["+CD3e", "+CD4", "-CD19"]`), components are first filtered
   with positive/negative thresholds determined automatically from each marker's CLR distribution.
- `pixelator.pna.analysis.gating.determine_marker_threshold` to determine a positive/negative CLR
   threshold for a marker, warning and skipping markers whose distribution appears unimodal.
- `pixelator.pna.plot.plot_sample_pair_comparison` and `write_sample_pair_comparison_report` to plot
   and collect sample pair abundance/proximity comparisons into an HTML report.
- Setup for generating API documentation pages from source files, and a workflow for building and
  deploying the docs automatically.
- `PNAAssay` and `PNAAntibodyPanel` now hold an optional path to the path they were parsed from.
- `pixelator.common.plot` with Pixelgen's brand colors, gradients, palettes, and theme
  (`PIXELGEN_ACCENT_COLORS`, `PIXELGEN_CELL_PALETTE`, `pixelgen_gradient`, `pixelgen_palette`,
  `pixelgen_accent_colors`, `pixelgen_discrete_colors`, `create_discrete_palette`,
  `pixelgen_colorscale`/`pixelgen_sequential_colormap`/`pixelgen_divergent_colormap`/`pixelgen_colormap`,
   `set_pixelgen_theme`/`pixelgen_theme`, `style_facet_strips`).
- Spectral layout algorithm
- `single-cell-pna denoise` and `single-cell-pna sample-calling` now report `input_reads` and
  `output_reads` in `report.json`.

### Changed
- The default `min_allowed_nodes_pct` in `adaptive_core_expansion` has been changed from 0.8 to 0.9,
  meaning that a valid "high" core partition must include at least 90% of all nodes. Components that
  don't meet this criterion will not be denoised by ACE.
- `pixelator.mpx.plot` and `pixelator.pna.plot` functions now use the Pixelgen brand theme and color
  palettes from `pixelator.common.plot` by default.
- `pixelgen_divergent_colormap` and the `plot_colocalization_heatmap`/
  `plot_colocalization_diff_volcano`/`plot_polarity_diff_volcano` plots that use it now center on a
  light Pixelgen grey rather than white, and use a `min_level` floor on both hues, so values near
  zero stay visible against a white background instead of fading out.
- Color scales for signed metrics (`abundance_colocalization_plot`'s hue mapping,
  `plot_colocalization_heatmap`'s `center=0`, and the `CenteredNorm` used by the volcano plots) are
  now correctly centered on zero, instead of on the (potentially skewed) 10th-90th percentile midpoint
  or raw data min/max.
- `single-cell-pna graph` now discards components above the max size threshold before the refinement
  step instead of only at the end, reducing peak memory usage. This only applies when
  `--component-size-max-threshold` is set.

### Fixed
- The graph stage now raises an error instead of an internal DuckDB crash when a component-size
  threshold discards every component in the input.
- `single-cell-pna graph` no longer crashes with a `polars.exceptions.SchemaError` on `n_edges`
  (`Int64` vs `UInt32`) when calculating post-recovery component statistics with
  `--multiplet-recovery` and a `--component-size-max-threshold` that discards large components.
- `write_parameters_file` now includes Click positional arguments (e.g. multi-file inputs) under
  `cli.arguments` in `*.meta.json`, not only options.
- `filter_connected_components_by_size` now ensures matching size schemas between discarded and remaining components.

## [0.29.0] - 2026-06-15

### Added
- `annotate_cells` method to determine cell-types using another given set of pre-annotated cells.
- `proxiome-v2-immuno-155-v2.0` panels (including panels for FLAG, FMC63 and G4S add ons to the immuno-155 base panel)
- Expose `coarsened_pmds_3d` (and other supported layout algorithms) on the `single-cell-pna layout` CLI, and make `coarsened_pmds_3d` the default.


### Changed
- Switch sample calling evaluation metric to hash enrichment factor instead of hash purity.
- Reduce memory usage in `pna_edgelist_to_anndata` by restricting duckdb queries to 512 components at a time.

### Fixed
- Always route DuckDB spill files to a local temp directory (`PIXELATOR_DUCKDB_TEMP_DIR` or `/tmp`)
  instead of next to the `.pxl` database file. This prevents `denoise`, component filtering and other
  commands from spilling onto networked filesystems (e.g. to S3 when running the pipeline in the cloud)
  where the `.pxl` may live.
- Fix the prerelease panel naming, rename `proxiome-v2-immuno-155-v2.0` to `proxiome-v2-immuno-155-prerelease`.

## [0.28.0] - 2026-06-03

### Added
- `coarsened_pmds_layout` method for more performant cell layout computation.

### Fixed
 - Performance regression (introduced in 0.27.1) in the graph command, where memory usage became
   extremely high towards the final stages of the process
 - Fix rename panel files to reflect current version.

## [0.27.2] - 2026-05-29

### Fixed
 - Fix proxiome-v2 panel major version, from 1 to 2.

## [0.27.1] - 2026-05-27

### Fixed
- Fix full name of CD45RO in the `proxiome-v1` and `proxiome-v2` panel files.
- Fix CD298 annotation in the `proxiome-v2` panel files.
- Propagate the demux --mismatches cli argument to correct_marker_barcodes (was using default i.e. 1)
- Follow uv.lock when building docker containers

### Added
- Add FMC63 proxiome-v2 panel

## [0.27.0] - 2026-05-22

### Added
- Two new denoising methods to `pixelator single-cell-pna denoise`:
  - Adaptive Core Denoising (ACE) denoising: removes peripheral-like nodes around the graph core.
  - Partial Least Squares (PLS) denoising: filters nodes using PLS components associated with coreness.
- Automatically bump panel patch version when possible, when creating an reading Anndata object.

### Changed
- When parsing panel files, trailing commas in the header will now give a warning and ignore the trailing commas,
  instead of raising an error.
- Remove pin on polars and update to latest version

### Removed
- Remove the `report` command for both PNA and MPX.

### Fixed
- Use dependency versions from `uv.lock` when building container.

### Parameters

- `pixelator single-cell-pna denoise`

| Old parameter                        | New parameter               |
| ------------------------------------ | --------------------------- |
|                                      | `--run-ace-denoising`       |
|                                      | `--ace-k`                   |
|                                      | `--ace-max-k-core`          |
|                                      | `--ace-no-select-lcc`       |
|                                      | `--one-core-ratio-threshold`|
|                                      | `--pval-threshold`          |
|                                      | `--inflate-factor`          |
|                                      | `--run-pls-denoising`       |
|                                      | `--pls-ncomp`               |
|                                      | `--pls-model-k`             |
|                                      | `--pls-pred-k`              |
|                                      | `--pls-use-weights / --pls-no-weights` |
|                                      | `--pls-normalization`       |
|                                      | `--pls-residualize`         |
|                                      | `--pls-component-p-threshold` |
|                                      | `--pls-min-coreness-correlation` |
|                                      | `--pls-score-threshold`     |

> [!NOTE]
> Parameter has been **updated** if both old and new parameter information is present.
> Parameter has been **added** if just the new parameter information is present.
> Parameter has been **removed** if new parameter information isn't present.

## [0.26.0] - 2026-05-04

### Important changes
The assay and panel names have been migrated to the new naming scheme.

Use `proxiome-v1` instead of `pna-2` for the `--design` command-line argument.

See the updated table below for which panel version to use:
| Kit lot        | Panel version           | Old panel name               | New panel name                    |
| -------------- | ----------------------- | ---------------------------- |-----------------------------------|
| 2502–2506      | Immuno 155              | proxiome-immuno-155-v2       | proxiome-v1-immuno-155-v1.0       |
| 2502–2506      | Immuno 155 + FMC63      | proxiome-immuno-156-FMC63-v2 | proxiome-v1-immuno-156-FMC63-v1.0 |
| 2507 and above | Immuno 155 v1.1         | proxiome-immuno-155-v3       | proxiome-v1-immuno-155-v1.1       |
| 2507 and above | Immuno 155 v1.1 + FLAG  | proxiome-immuno-156-FLAG-v3  | proxiome-v1-immuno-156-FLAG-v1.1  |
| 2507 and above | Immuno 155 v1.1 + FMC63 | proxiome-immuno-156-FMC63-v3 | proxiome-v1-immuno-156-FMC63-v1.1 |

The old panel names no longer work; please specify the new panel name instead.

### Added
- Add adaptive core expansion (ACE) and partial least squares (PLS) as graph denoise method options.

- Add the option to calculate proximity scores from edgelist using analytical expected join counts.
  `PNAPixelDataset.proximity(calculate_from_edgelist=True)` is used to compute these scores.

- New implementation of `pixelator single-cell-pna graph`,
  This version introduces a new workflow, combining a pre-processing step
  using the fast label propagation algorithm, a main step using the Leiden
  algorithm, and a second Leiden refinement pass on the remaining cell
  clusters.

  Finally, this introduces an optional crossing edge filter step using cycle verification.

  This replaces the old graph command, which has been renamed into `graph_legacy`.

  Instead of parameters `--min-component-size-in-refinement` and
  `--min-component-size-to-prune`, this new implementation uses a common
  threshold set by `--component-size-min-threshold`, or 8000 by default.
- Dependency: `pixelgen-pixelator-core` (Python bindings for the native graph step).
- Add new optional field `archived` to panel metadata.
- The parameter `--list-panels` now lists panels without the archived metadata field.
- Add new option `--list-panels-including-archived` to list all panels including archived ones.
- Add bundled `proxiome-v2` assay design and `proxiome-v2-immuno-155-v1.0` panel resources.
- Add support for resolving PNA panels by product name in config lookup.
- Add support for inline panel version specifiers in panel identifiers (for example `panel==1.1.0`).

### Changed
- Collect metrics for each denoise method in adata.obs and remove disqualified_for_denoise from the corresponding json report.
- The previous implementation has been renamed and is available with `pixelator single-cell-pna graph_legacy`.
- Rename bundled PNA v1 resources to `proxiome-v1-*` naming for assays and panels. IMPORTANT: the old panel names no longer work. To rerun old data, update relevant scripts to the new panel name(s).
- Remove all panel aliases. Use the correct panel name, or alternatively use a product name with a version specifier to select the panel.
- Panel selection is now stricter when multiple versions exist: ambiguous major/minor requests raise errors and require explicit version disambiguation.
- Panel metadata validation now requires front matter with `name` and a parseable `version`.

### Parameters

- `pixelator single-cell-pna graph`

| Old parameter                        | New parameter               |
| ------------------------------------ | --------------------------- |
|                                      | `--edge-cycle-verification` |
| `--leiden-iterations`                |                             |
| `--min-component-size-in-refinement` |                             |
| `--min-component-size-to-prune`      |                             |

> [!NOTE]
> Parameter has been **updated** if both old and new parameter information is present.
> Parameter has been **added** if just the new parameter information is present.
> Parameter has been **removed** if new parameter information isn't present.

### Fixed
- Calculate double-sided p-values instead of single-sided for proximity scores.
- Sample calling will now use the pool name in the file name of undetermined
  components to avoid file name collisions in the pipeline.
- Improve the error message when concatenating AnnData objects with incompatible marker (`var`) schemas.

## [0.25.0] - 2026-04-15

### Added

- Add sample calling functionality
- Add FLAG and FMC63 v3 panels

### Changed
- Change default value for parameter axis of function clr_transformation to be 1.
- Refactor IO classes to handle .pxl files

### Fixed

- Fix logging for log1p_transformation and clr_transformation to state that the stats correspond to components and not nodes.
- Fix bug in unpacking 4bit packed sequences.
- Fix bug in sample calling that removed the ending of antibodies that ended with `-<digit>`.

## [0.24.0] - 2026-03-16

### Added

- Add progress status updates to the log for `amplicon` and `demux` steps in case of non-tty runs, handled by `LogProgress` utility class.
- Update README with proximity network assay citation information.
- The degree distribution of UMIs is now included in the collapse report.
- New logging messages about the amount of shared memory requested and available from the collapse step
- Add `DownloadableDatasets` helper to download example datasets

### Changed

- Use 64-bit unsigned integers for counts in collapse step to support >4.2B reads.
- Remove the warning when setting minimum size manually. It is observed that 8000 is a
  reliable minimum size for components.
- Pixeldataset have been refactor to be more modularized

### Fixed

- Ensure that additional adata columns are not removed in the denoise step.
- Ensure temporary files are cleaned up in the layout step.
- Droped UMI tools as dependency to avoid build issues.
- Filtering was not working consistently across all data modalities of the pixeldataset

## [0.23.0] - 2025-12-01

### Important changes

To avoid mistakes in choosing panels, the default panel alias `proxiome-immuno-155` has been removed.
Users must now explicitly choose a panel version when using Pixelator with PNA data depending on
which kit lot has been used to produce the data. See the table below for which panel version to use:

| Kit lot        | Panel version           | Panel name                   |
| -------------- | ----------------------- | ---------------------------- |
| 2502–2506      | Immuno 155              | proxiome-immuno-155-v2       |
| 2502–2506      | Immuno 155 + FMC63      | proxiome-immuno-156-FMC63-v2 |
| 2507 and above | Immuno 155 v1.1         | proxiome-immuno-155-v3       |
| 2507 and above | Immuno 155 v1.1 + FLAG  | proxiome-immuno-156-FLAG-v3  |
| 2507 and above | Immuno 155 v1.1 + FMC63 | proxiome-immuno-156-FMC63-v3 |

### Added

- Support for Python 3.13.
- Add a new filter controlled by the `--low-complexity` flag to `pixelator single-cell-pna amplicon`.
  This filter removes reads with UMIs with low sequence complexity. The threshold can be controlled
  using the `--umi-complexity-threshold` parameter. This filter is enabled by default.
- Add a new filter controlled by the `--lbs-filter` flag `pixelator single-cell-pna amplicon`.
  This filter removes UMIs where a linker binding site (LBS) sequence is found within a UMI sequence.
  The filtering behavior can be controlled using the `--lbs-filter-min-overlap` and
  `--lbs-filter-error-rate` parameters. This filter is enabled by default.
- `proxiome-immuno-155-v3` panel added with new barcode sequences for CD49e, CD79a, and ICOS.
- Improve the panel file validation by checking for white-spaces in marker ids.

### Changed

- Moved from using `poetry` to `uv` for dependency management and packaging.
- Better performance when reading adata from multiple pxl files.

### Fixed

- Fix an issue with DuckDB connection initialization that caused configured memory limits for
  `pixelator single-cell-pna combine-collapse` to be ignored.

## [0.22.1] - 2025-10-31

### Fixed

- Panel data can now be fetched from the `.pxl` file in the denoise step
- `control` is now stored as boolean in the Panel object, instead of `yes`/`no`.
- Fix an error in the "Linker binding site 1" region of the `pna-2` assay config file

## [0.22.0] - 2025-10-23

### Important changes

The panel files `proxiome-immuno-155` and `proxiome-immuno-156-FMC63` have been updated with clearer
marker names. To use the previous version, specify `--panel proxiome-immuno-155-v1` or `--panel proxiome-immuno-156-FMC63-v1` when running pixelator.

### Added

- Move to duckdb-based implementation of edgelist to anndata for improved memory usage.
- Validation on antibody panel sequence lengths and characters.
- If panel contains uniprot_id column, it will be added to adata.var.
- Add a `--memory` flag to `pixelator single-cell-pna demux` and `pixelator single-cell-pna combine-collapse`
  to limit available memory.
- Add the `PIXELATOR_DUCKDB_TEMP_DIR` environment variable to control the location where DuckDB will spill to disk
  for memory constrained operations.
- Add the `PIXELATOR_DUCKDB_MAX_TEMP_DIR_SIZE` environment variable to control the maximum amount of internal
  temporary disk space that DuckDB can use for memory constrained operations. No disk space limit is applied by default.
- Add new panel file with updated marker ids, full names, and additional ids
- Add new panel file with FLAG add-on

### Removed

- The `nuclear` column has been removed from the panel file, and will not appear in e.g. the downstream .pxl files.

### Fixed

- `pixelator single-cell demux` respects the `--cores` option.
- Fix a bug in `pixelator single-cell demux` where the total number of input reads
  report in the report.json files would be slightly smaller than the actual number of reads in the input files.
- Include panel data in `.pxl` file for PNA data
- Fix an issue where very large samples (3k cells) could not be collapsed
  due to the limits of the PyArrow string array type.

### Changed

- Migrated from Poetry to a uv-based workflow (tooling and CI); packaging now uses Hatchling with VCS-based versioning.

## [0.21.4] - 2025-08-27

### Added

- Support limited concurrent access to pixelfiles for selected read-only operations

### Fixed

- Reduce memory usage during layout computation.
- Fix support for single-end reads.

## [0.21.3] - 2025-07-04

### Fixed

- Fix support for long over-lapping reads in paired-end amplicon.

## [0.21.2] - 2025-06-26

### Added

- We now distribute container images on [quay.io](https://quay.io/repository/pixelgen-technologies/pixelator).

### Fixed

- Performance regression in `graph` causing memory usage to grow by a factor of two.

## [0.21.1] - 2025-06-24

### Fixed

- Added missing `gzip` dependency in docker container.

## [0.21.0] - 2025-06-24

### Added

- Added component denoising functionality to be invoked as `pixelator single-cell-pna denoise`.
  Denoising removes nodes from markers that are overrepresented in the 1-core layer
  of a cell graph which suggests that they are caused by bleed-over from other cells.
- Added the proxiome-immuno-156-FMC63 panel, which includes all the markers from the
  proxiome-immuno-155 panel, but with the addition of the FMC63 marker.
- Support for python 3.12. The container builds for pixelator will use python 3.12 from
  this point.
- Added molecules_post_umi_collision_removal and reads_post_umi_collision_removal
  to the graph report file.

### Changed

- The proximity data will no longer be reported for markers with fewer than 10
  molecules in the cell.
- Two columns, `marker_1_freq` and `marker_2_freq`, have been added to the proximity
  data to indicate the respective marker frequencies.
- Panel files no longer allow `_` as a character in the marker ids, since this causes
  problems with Seurat in R in downstream analysis.

### Fixed

- Pixelator can now handle sample names starting with a number for PNA data.
- Work around a bug in pyarrow that could cause the `pixelator single-cell-pna demux` to generate invalid
  molecule embeddings for very large input files.
- Update tau metric information after denoising components.
- Fix the number of input reads and molecules in the graph report to correspond to the raw counts and add
  the number of reads and molecules after UMI collision removal as separate entries in the report.

## [0.20.1] - 2025-04-24

### Changed

- The source dist no longer includes the `tests` directory since this is to big
  to upload to pypi when including the necessary test data.

## [0.20.0] - 2025-04-24

This is a large release that reorganizes Pixelator in a major way. We introduce the new module `pixelator.pna`,
which is used to process and analyze data from the Proximity Network Assay (PNA). As a consequence of this, we
have moved what used to be Pixelator into two modules: `pixelator.mpx` for processing and analyzing Molecular
Pixelation (MPX) data, and `pixelator.common`, which contains functions and classes used by both methods.

As a user, the most noticeable difference is that if you want to read pixel files to work with MPX data, you will now need to use:

**Molecular Pixelation data**

```
from pixelator import read_mpx
from pixelator import simple_aggregate_mpx
```

**Proximity Network Assay data**

```
from pixelator import read_pna
```

With the introduction of the Proximity Network Assay, we have revamped the entire data processing
pipeline to handle the new data type. We have also introduced a new pixel file format
that utilizes [DuckDB files](https://duckdb.org/) to store the data. This allows us to be much
more flexible and faster in loading and processing the data compared to the zip-based format we use
for MPX data.

Another major workflow change in how Pixelator is used to work with Proximity Network Assay data
is that there is no need to explicitly aggregate data. Instead, the `read_pna` function
accepts a list of files and automatically aggregates the data for you,
without the need to create a new aggregated PXL file.

For an updated view on how to work with Pixelator, please check out the [documentation](https://software.pixelgen.com/).
There, you will also find updates on the new algorithms used for the Proximity Network Assay, etc.

### Added

- All functionality for analyzing PNA data.

### Changed

- The command-line entry point for MPX data has changed from `pixelator single-cell` to `pixelator single-cell-mpx`.

For analysis of MPX data, you should now read MPX data like this:

```
from pixelator import read_mpx

pxl_dataset = read_mpx("path/to/pxl")
```

- The function `dsb_normalize` is now a common method for both MPX and PNA data:

```
from pixelator.common.statistics import dsb_normalize
```

### Fixed

- In some cases, `local_g` would return scrambled results due to inconsistent node ordering. This
  has now been fixed.

## [0.19.0] - 2024-12-10

### Changed

- Name components using UPI hashes.
- Run multiple iterations of multiplet recovery during the `graph` stage specified using `--max-refinement-recursion-depth`.
- Specify maximum number of edges that can be removed between two sub-components during multiplet recovery using `--max-edges-to-split`.
- Support for MultiGraphs in `pmds_layout`
- Support multiple targets in `plot_colocalization_diff_volcano` and `plot_colocalization_diff_heatmap`.
- If demultiplexing has a success rate lower than 50% the command will exit with a status of 1. This prevents further pipeline stages to be run on
  what is probably bad data.
- Clarify that `--min-size` and `--max-size` in the `annotate` stage should not be used at the same time as `--dynamic-filter`.
- Setting a lower threshold of 300 edges when `--dynamic-filter` is used in the `annotate` stage, components smaller than that will always
  be filtered. Note that this can still be overridden by setting `--min-size` explicitly.
- Clarify error message when all components are filtered out in the `annotate` stage.

### Added

- Add `depth` column to `discarded_edgelist.parquet` output of the `graph` stage that indicates at which refinement iteration the edge is removed.
- Add `edges_removed_in_multiplet_recovery_first_iteration`, `edges_removed_in_multiplet_recovery_refinement` and `fraction_edges_removed_in_refinement` to graph report.json.
- Add `is_potential_doublet` and `n_edges_to_split_doublet` columns to adata.obs.
- Add `fraction_potential_doublets` and `n_edges_to_split_potential_doublets` to annotate report.json.
- Add `--max-edges-to-split` option to `graph` to specify the maximum number of edges that can be removed between two sub-components during multiplet recovery.
- Add `abundance_colocalization_plot` function to make scatter plots of selected marker-pairs' abundance.
- Add `plot_polarity_diff_volcano` to make statistical comparison plots of selected component groups.
- Add `get_differential_polarity` to statistically compare polarity scores of selected component groups.

### Removed

- Remove the `components_recovered.csv` output from the `graph` stage.

### Fixed

- Improved error message when the number of nodes is lower than the number of requested dimensions in `pmds_layout`.

## [0.18.3] - 2024-09-26

### Fixed

- Improved memory usage when aggregating PXL files with precomputed layouts.

## [0.18.2] - 2024-07-16

### Changed

- Bump polars to stable 1.x series

### Fixed

- Fix a qc report crash issue when the layout stage is run in a pipeline due to an unsupported parameter type.

## [0.18.1] - 2024-07-12

### Changed

- Bump `umi_tools` version requirements

## [0.18.0] - 2024-07-11

### Added

- Add minimum marker count `colocalization_min_marker_count` parameter to calculate colocalization score.
- Add `density_scatter_plot` function to make two-marker abundance scatter plots with pseudo-density coloring.
- Add `wpmds` option in `pmds_layout` to compute edge weighted layouts. This is now set as the default layout algorithm.
- Add `dsb_normalization` function for normalization of marker abundance.
- Add a `Fraction of Outlier Cells` metric to the QC report.
- Add a `Panel Version` metadata field to the QC report.
- Add support for datasets generated using the `human-sc-immunology-spatial-proteomics-2` panel.

### Changed

- The default value for `normalize_counts` in `local_g` is now `False` instead of `True`.
- The default transformation for the calculation of the colocalization score is now `rate-diff` instead of `log1p`.
- Rename `edge_rank_plot` function to `molecule_rank_plot`.

### Fixed

- Fix a bug in `compute_transition_probabilities` when `k>1` where the stochastic matrix was not correctly row-normalized.
- Fix a bug in `local_g` when `use_weights=False` where the adjacency matrix was not correctly expended if `k>1`.
- Fix a bug where `a_pixels_per_b_pixel` summary statistics where equal to the `b_pixels_per_a_pixel` statistics.
- `collapse` will return exit code 137 when one of the child processes is killed by the system (e.g. because it is
  to much memory). This allows e.g. Nextflow to retry the process with more memory automatically.
- Hide the `Sample Description` metadata field in the QC report when no value is available.
- Fix an issue where boolean parameters were formatted as integers in the Parameters section of the QC report.
- Fix a bug in aggregating files with precomputed layouts, where the lazy-loading of the layouts was not working correctly.

### Removed

- Remove the `Pixel Version` metadata field from the QC report.

## [0.17.1] - 2024-05-27

### Fixed

- Poor performance when writing many small layouts to pxl file (~45x speed-up). This should almost only
  impact test scenarios, since most real components should be large enough for this not to be an issue.

## [0.17.0] - 2024-05-23

### Added

- Add `rate_diff_transformation` function with `rate-diff` alias as an alternative option for transforming marker counts before colocalization calculation.
- Add `local_g` function to compute spatial autocorrelation of marker counts per node.
- Add `compute_transition_probabilities` function to compute transition probabilities for k-step random walks for node pairs in a graph.
- Add QC plot showing UMIs per UPIA vs Tau.
- Add plot functions showing edge rank and cell counts.
- Add 2D and 3D graph plot functions.
- Add heatmap plot functions showing colocalization and differential colocalization.
- Add volcano plot (value difference vs log p-value) function for differential colocalization.
- Add a function to calculate the differential colocalization between two conditions.
- Performance improvements and reduced bundle size in QC report.
- Improved console output in verbose mode.
- Improved logging from multiprocessing jobs.
- Improved runtime for graph creation.
- Added PMDS layout algorithm.
- Add `--sample_name` option to `single-cell amplicon` to overwrite the name derived from the input filename.
- Add `--skip-input-checks` option to `single-cell amplicon` to make input filename checks warnings instead of errors.
- `PixelDataset` instances are now written to disk without creating intermediate files on-disk.
- A nice string representation for the `Graph` class, to let you know how many nodes and edges there are in the current graph object instance.
- Metric to collect molecules (edges) in cells with outlier distributions of antibodies (aggregates).
- Provide typed interfaces for all per-stage report files using pydantic.
- Centralize pixelator intermediate file lookup and access.
- Add a `precomputed_layouts` property to `PixelDataset` to allow for loading precomputed layouts.
- Add `pixelator single-cell layout` stage to pixelator, which allows users to compute layouts for a PXL file that can then be used to visualize the graph in 2D or 3D downstream.
- Add minimum marker count `polarization_min_marker_count` parameter to calculate Polarity Score.
- Add "log1p" as an alternative for `PolarizationNormalizationTypes`.
- Add `convert_indices_to_integers` option when creating graphs.
- Add a feature flag module to aid in the development of new features.

### Changed

- Change name and description of `Avg. Reads per Cell` and `Avg. Reads Usable per Cell` in QC report.
- The output name of the `.pxl` file from the `annotate` step is now `*.annotated.dataset.pxl`.
- The output name of the `.pxl` file from the `analysis` step is now `*.analysis.dataset.pxl`.
- The term `edges` in `metrics` and `adata` is now replaced with `molecules`.
- Renaming of variables in per-stage JSON reports.
- Changed name of TCRb to TCRVb5 antibody in human-immunology-panel file and bumped to version 0.5.0.
- Renaming of component metrics in adata.
- Use MPX graph compatible permutation strategy when calculating Moran's I related statistics.
- Marker filtering is now done after count transformation in polarization score calculation.
- Use the input read count at the annotate stage for the `fraction_antibody_reads_in_outliers` metric denominator instead of the total raw input reads.
- Use common analysis engine to orchestrate running different "per component" analyses, like polarization and colocalization analysis (yielding a roughly 3x speed-up over the previous approach).
- The default transformation for the calculation of the polarity score is now `log1p` instead of `clr`.

### Fixed

- Fix a bug in how discarded UMIs are calculated and reported.
- Fix deflated counts in the edgelist after collapse.
- Fix a bug where an `r1` or `r2` in the directory part of a read file would break file name sanity checks.
- Fix a bug where the wrong `r1` or `r2` in the filename would be removed when multiple matches are present.
- Logging would cause deadlocks in multiprocessing scenarios, this has been resolved by switching to a server/client-based logging system.
- Fix a bug in the amplicon stage where read suffixes were not correctly recognized.
- Ensure deterministic results from `pmds_layout` (given a set seed).
- Fix an issue with the `fraction_antibody_reads_usable_per_cell` metric where the denominator read count was not correctly averaged with the cell count.

### Removed

- Remove multi-sample processing from all `single-cell` subcommands.
- Remove `--input1_pattern` and `--input2_pattern` from `single-cell amplicon` command.
- Self-correlations, e.g. CD8 vs CD8 are no longer part of the colocalization results, as these values will always be undefined.
- Remove `umi_unique_count` and `upi_unique_count` from `edgelist`.
- Remove `umi` and `median_umi_degree` from `component` metrics.
- Remove `normalized_rel` and `denoised` from `obsm` in `anndata`.
- Remove the `denoise` function.
- Remove cell type selector in QC report for UMAP colored by molecule count plots.
- Remove `clr` as a transformation option in `pixelator analysis`.

## [0.16.2] - 2024-03-19

### Fixed

- Uninitialized value for `--polarization-n-permutations`

## [0.16.1] - 2024-01-12

### Fixed

- Bug in README shield formatting

## [0.16.0] - 2024-01-12

This release introduces two major change in pixelator:

1.  the Graph backend has been switched from using igraph to using networkx
2.  the license has been changed from GLP2.0 to MIT

### Added

- Experimental 3D heatmap plotting feature.
- Optional caching of layouts to speed up computations in some scenarios.
- `experimental` mark that can be added to functions that are not yet production ready.
- The underlying graph instance e.g. a networkx `Graph` instance is exposed as a property called `raw` from the pixelator `Graph` class.
- Monte Carlo permutations supported when calculating Moran's I (`morans_z_sim`) in `polarization_scores`.

### Changed

- The default (and only) graph backend in pixelator is now based on networkx.
- `mean_reads` and `median_reads` in adata.obs to `mean_reads_per_molecule` and `median_reads_per_molecule` respectively.
- Drop support for python 3.8 and 3.9.
- Change output format of `collapse` from csv to parquet.
- Change input and output format of `graph` from csv to parquet.
- Change input format of `annotate` from csv to parquet.
- Rename the report to "qc report"
- Add a Reads per Molecule frequency figure to the sequencing section of the qc report.
- Remove placeholder warning of missing data for not yet implemented features.
- Change "Median antibody molecules per cell" to "Average antibody molecules per cell" in the qc report.
- Refactoring of the graph backend implementations module.
- Speeding up the `amplicon` step by roughly 3x.

### Fixed

- Nicer error messages when there are no components valid for computing colocalization.
- A bunch of warnings.

### Removed

- `graph` no longer outputs the raw edge list.
- igraph has been dropped as a graph backend for pixelator.

## [0.15.2] - 2023-10-23

### Fixed

- Fixed broken pixeldataset aggregation for more than two samples.
- Fixed a bug in graph generation caused by accidentally writing the index to the parquet file.
  For backwards compatibility, if there is a column named `index` in the edgelist, this
  will be removed and the user will get a warning indicating that this has happened.

## [0.15.1] - 2023-10-18

### Fixed

- Fixed a bug in filtering pixeldataset causing it to return the wrong types.
- Fixed a bug in graph layout generation due to incorrect data frame concatenation.

## [0.15.0] - 2023-10-16

### Added

- Add support for Python 3.11.
- Add early enablement work for a networkx backend for the graph stage.

### Fixed

- Fix report color axis in report figures not updating when selecting markers or cell types.
- Remove placeholder links in report tooltips.
- Fix a bug where aggregating data did not add the correct sample, and unique component columns.

## [0.14.0] - 2023-10-05

### Added

- Lazy option for edge list loading (`pixeldataset.edgelist_lazy`), which returns a
  `polars` `LazyFrame` that can be used to operate on the edge list without reading
  all of it into memory.
- Option (`ignore_edgelists`) to skip the edge lists when aggregating files. This defaults
  to `False`.

### Changed

- Types on the edge list in memory will utilize the `pandas` `category` type for string, and
  `uint16` for numeric values to lower the memory consumption when working with the
  edge list
- Remove `--pbs1` and `--pbs2` commandline arguments to `pixelator single-cell adapterqc`.
- Restructure report figures.
- Improve metric names and tooltips in the report.
- Synchronize zoom level between the scatter plots in cell annotations section of the report.
- Add report placeholder for missing cell annotation data
- Add `Fraction of discarded UMIs` and `Avg. Reads per Molecule` metrics to the report.

### Fixed

- Fix an issue where pixelator --version would return 0.0.0 when installing in editable mode.

## [0.13.1] - 2023-09-15

### Added

### Changed

- Unpin igraph dependency to allow for newer versions of igraph to be used.
- Cleanup README and point to the external documentation site.
- Change PyPi package name to pixelgen-pixelator.

### Fixed

- Fix an issue where `--keep-workdirs` option for pytest was not available when running pytest without
  restricting the testdir to `tests/integration`.
- Fix an issue where pixelator --version would return 0.0.0.

### Removed

- `clr` and `relative` transformation options for the colocalization computations in `analysis`

## [0.13.0] - 2023-09-13

- First public release of pixelator.
