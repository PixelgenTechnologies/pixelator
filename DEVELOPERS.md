# Developer documentation

This document covers how to get up and running with developing pixelator.

## Table of contents

-   [Setup the developer environment](#setup-the-developer-environment)
-   [Pixelator developer tools](#pixelator-developer-tools)
-   [Adding new dependencies](#adding-new-dependencies)
-   [Adding a panel](#adding-a-panel)
-   [Testing pixelator](#testing-pixelator)
    -   [Pixelator unit tests](#pixelator-unit-tests)
-   [Understanding the pixelator plugin system](#understanding-the-pixelator-plugin-system)

## Setup the developer environment

We recommend that you develop pixelator in a separate python virtual environment. There are
many ways to setup a virtual environment, we recommend using [uv](https://docs.astral.sh/uv/).
If you have a different tool that you prefer, you should be able to use that as well.

Below we outline the steps you need to take to setup your development environment using uv.

### 1. Prepare and checkout the pixelator repository for Github

Pixelator uses `git-lfs` to manage large files. If you do not have `git-lfs` installed, you can install it using the following commands:

```shell
git lfs install
```

You can then clone the pixelator repo (this will checkout the default `dev` branch for you):

```shell
git clone git@github.com:PixelgenTechnologies/pixelator.git
cd pixelator
```

You are now ready to setup your development environment.

### 2. Setup a virtual environment using uv

You will need to [install uv](https://docs.astral.sh/uv/getting-started/installation/) to use this method.

### 3. Install pixelator

You can now run to setup the virtual environment and install pixelator:

```shell
uv sync
```

To activate the virtual environment you can use:

```shell
source .venv/bin/activate
```

### 4. Install pre-commit hooks

To make sure your code adheres to the coding standards used in pixelator we use
pre-commit hooks. These should check that your code is formatted correctly before you
commit your changes.

```shell
pre-commit install
```

You are now ready to start developing pixelator. Congrats!

## Pixelator developer tools

Pixelator provides a number of utility scripts (you have already used one above) to help with development and testing using [Task](https://taskfile.dev/).
We are using `tasks` to make it easier to run common development tasks such as running tests, and formatting code.
The `tasks` scripts allow us to self-document these commands and make them easy to discover.

> [!NOTE]
> If you have followed the installation instructions above you should have `task` installed
> in your virtual environment.
> Otherwise you can follow the installation instructions here [here](https://taskfile.dev/#/installation).

> [!TIP]
> Depending on the installation method the task executable might be named `task` or `go-task`.

### Viewing the taskfile

Run the following command to view the available tasks:

```shell
task --list
```

It will look something like this:

```console
* coverage:                            Run tests using pytest and generate a coverage report.
* format:                              Format code using black.
* format-check:                        Check code formatting using ruff.
* install:                             Install the project using poetry (including dependencies and git hooks).
* lint:                                Run linting using ruff.
* test:                                Run tests using pytest with the default flags defined in pyproject.toml.
* test-all:                            Run all tests using pytest.
* typecheck:                           Run type checking using mypy.
```

View more detailed documentation for a specific task, for example:

```shell
task test --summary
```

```console
task: test

Run tests using pytest with the default flags defined in pyproject.toml.

commands:
 - uv run pytest tests {{ .CLI_ARGS }}
```

Some commands have confirmation prompts for potentially dangerous actions such as deleting files.
These prompts can be skipped by adding `--yes` to the command.

Some commands have variables that can be set to change the behavior of the command.
These variables are passed as environment variables to the command.

For example:

```shell
FIX=true task lint
```

## Adding new dependencies

If you need to add a new dependency to pixelator this should be managed through `poetry`.
You do this by running:

```shell
uv add <package>
```

This will update `pyproject.toml` and `uv.lock` with the new dependency. Both
these files should be committed to the repository to record the new dependency.

## Adding a panel

Bundled panels are the CSV files in `src/pixelator/pna/resources/panels/`.
A CI workflow runs on every pull request that changes this directory.

Two scripts in `utils/` run the checks. You can run them locally too.

### Static checks

`utils/check_panels_static.py` checks the metadata of every panel:

```shell
uv run python utils/check_panels_static.py
```

-   **Unique version:** no two panels can have both the same `product` and the same `version`.
    A panel without a `product` is identified by its `name`.
-   **File name:** the file is named `<name>.csv`, and the `product`, when set, is a prefix of it.
    The name ends in `-v<major>.<minor>`, and the `version` starts with those numbers,
    or it ends in `-prerelease`, which can have any `version`.

### Update checks

`utils/check_panels_update.py` checks every panel modified since the merge-base with a base
branch, here the branch you will merge into:

```shell
uv run python utils/check_panels_update.py --base origin/dev
```

-   **Patch bump only:** the `version` must be greater than before, with the same major and minor.
-   **Same sequences:** the set of `(sequence_1, sequence_2)` pairs must not change.
    `marker_id` values may change.

Panels ending in `-prerelease` can also raise their major or minor version in place, and
their sequences can change when they do. A patch bump must still keep the same sequences.

## Testing pixelator

Pixelator uses `pytest` to run tests. We have a number of different types of tests that can be run.
The section below outline how to run these tests, and in what situations they are useful.

### Pixelator unit tests

The pixelator unit tests suite is focused on testing the individual classes, functions, etc.
Unit tests are run in pixelator in isolation. They are intended to be fast to run and provide quick
feedback during development.

You can run the pixelator unit tests by using:

```shell
task test
```

This skips some particularly slow tests and is useful for quick feedback during development.
If you want to run all tests you can do so by using:

```shell
task test-all
```

This can be useful to run before pushing changes to the repository to make sure that
everything is working as expected.

You can also initiate a test loop that runs every time you save your files by:

```shell
task test-watch
```

This can be useful when you are working on the code and want to get immediate feedback.

Since it can be a little bit slow to run all the tests during development you might want
to start a test loop that only runs the tests that are affected by the files you are working on
by using something like below:

```shell
TEST_PATH="tests/pixeldataset" task test-watch
```

### Pixelator benchmark tests

Sometimes it is useful to be able to run micro-benchmarks to see how changes affect performance.
Pixelator uses `pytest-benchmark` to enable running micro-benchmarks. Normally, when running the tests these are disabled.

To run these tests use:

```shell
task test-benchmark
```

### Pytest markers

Pixelator defines several additional markers for tests.
These can be selected or deselected with `uv run pytest -m <expression> tests/`

-   integration_test: Marks a test as an integration test, which is often slow
-   slow: Marks a test as being slow

You can use the pytest `-m` flag to select tests based on these markers.
e.g.

```shell
# Skip slow tests
uv run pytest -m "not slow"
```

You can list all available markers using:

```shell
uv run pytest --markers
```

## Docstring conventions

Pixelator uses [Google-style docstrings](https://google.github.io/styleguide/pyguide.html#38-comments-and-docstrings)
for modules, classes, functions, methods, and test helpers.

### Summary line

- Start with a single-line summary in the imperative mood (for example, "Build a graph from an edgelist.").
- Add a blank line before section headers when additional detail is needed.

### Sections

Use these section headers when relevant:

- `Args:` for parameters
- `Returns:` for return values
- `Yields:` for generators
- `Raises:` for exceptions
- `Attributes:` for class or instance attributes (including Pydantic models)
- `Examples:` and `References:` when they add clarity

Do not use Sphinx/reST field lists such as `:param`, `:returns`, `:rtype`, or `:raises`.

### Types

Prefer type hints in signatures as the source of truth. Repeat types in docstrings only when they clarify
accepted values, shapes, or domain-specific constraints.

### Module docstrings

Every module should include:

1. A short description of the module's role in the pipeline or library surface.
2. A blank line.
3. The copyright line: `Copyright © YYYY Pixelgen Technologies AB.` (preserve dual-license text where present).

### Tests and fixtures

Document the scenario under test, fixture data shape, or helper purpose. Avoid documenting obvious
assertions when the test name is already descriptive.

### Tooling

- `uv run ruff check src tests utils` enforces Google-style pydocstyle on production code under `src/`.
- Test modules keep relaxed docstring rules; document shared fixtures in `conftest.py` files.
- `utils/convert_sphinx_to_google.py` can assist bulk conversion from legacy Sphinx-style docstrings.
- `utils/docstring_audit.py` reports Sphinx markers and missing public docstrings.

## Understanding the pixelator plugin system

Pixelator has a plugin system that allows you to extend the functionality of pixelator.
This section outlines how to create new plugins and make sure these are picked-up
by pixelator at runtime.

### CLI plugins

One part of the pixelator plugin system allows you to add groups of commands to the
pixelator command-line interface.

This uses the ability of the python package [Click](https://click.palletsprojects.com/en/8.1.x/)
to add groups of commands to the command line interface. To write a plugin you need to define a
group, below is an example of a new group `my_cli_plugin` with a single command `my_command`:

```python
import sys

import click


@click.group()
def my_cli_plugin():
    """My custom plugin"""
    pass


@click.command()
def my_command():
    """My custom command"""
    click.echo("Hello!")


my_cli_plugin.add_command(my_command)


if __name__ == "__main__":
    sys.exit(my_cli_plugin())
```

For pixelator to find this you need to define an [entrypoint](https://setuptools.pypa.io/en/latest/userguide/entry_point.html#entry-points-for-plugins).

Exactly how to do this depends on which packaging method you use to build your python package. In this [link](https://setuptools.pypa.io/en/latest/userguide/entry_point.html#entry-points-for-plugins) you can find
instructions for some common scenarios. The name you need to use for your entry point is: `pixelator.cli_plugin`, so if you are using `pyproject.toml` to configure your project, it could look something like this:

```toml
[project.entry-points."pixelator.cli_plugin"]
my_plugin = "my_plugin:my_cli_plugin"
```

### Pixelator config plugins

Pixelator has a config object that contains information about assays loaded from `pixelator.resources.assays`.
Additional assays can be loaded by creating a plugin that defines the `pixelator.config_plugin` entrypoint.
This entrypoint accepts a function with the current config as a parameter:

```python
def extend_config(config: "Config"):
    """
    Plugin entrypoint for extending config

    A config object will be passed in from pixelator
    at import time and can be extended here.

    Args:
        config: The config object to extend.
    """
    assay_basedir = Path(__file__).parent / "resources" / "assays"
    config.load_assays(assay_basedir)
```

```{code-block} toml
:caption: pyproject.toml

[project.entry-points."pixelator.config_plugin"]
myplugin = "myplugin:extend_config"
```
