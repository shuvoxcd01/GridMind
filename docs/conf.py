# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

import re
from pathlib import Path

project = "GridMind"
copyright = "2025, Falguni Das Shuvo"
author = "Falguni Das Shuvo"
# Read the version from pyproject.toml so it cannot drift from the package.
_pyproject = (Path(__file__).parent.parent / "pyproject.toml").read_text()
release = re.search(r'^version = "([^"]+)"', _pyproject, re.MULTILINE).group(1)

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "autoapi.extension",
]


exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]


# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "sphinx_rtd_theme"


# AutoAPI parses the source statically (no imports), so the docs build without
# installing gridmind or its heavy dependencies (torch, gymnasium, ...).
autoapi_type = "python"
autoapi_dirs = ["../src/gridmind"]
# The API reference is linked from index.rst's toctree explicitly.
autoapi_add_toctree_entry = False

# Render docstring "Attributes" sections as fields; AutoAPI already documents
# the attributes themselves, so the default would describe them twice.
napoleon_use_ivar = True
