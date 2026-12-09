# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------

project = 'potsynth'
copyright = '2026, Patrick Alken and Johnathan Burchill'
author = 'Patrick Alken and Johnathan Burchill'
# the version is that of include/potsynth.h
import pathlib
import re
_header = (pathlib.Path(__file__).resolve().parent.parent / 'include' / 'potsynth.h').read_text()
release = '.'.join(re.search(rf'POTSYNTH_VERSION_{part}\s+(\d+)', _header).group(1)
                   for part in ('MAJOR', 'MINOR', 'PATCH'))

# -- General configuration ---------------------------------------------------

extensions = ['sphinx.ext.mathjax']

templates_path = ['_templates']
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store']

# standard C types are not documented here
nitpick_ignore = [('c:identifier', 'size_t')]

numfig = True
math_numfig = True
math_eqref_format = 'Eq. {number}'

# -- Options for HTML output -------------------------------------------------

html_theme = 'sphinx_rtd_theme'
html_static_path = []
