# Sphinx configuration for the nglpy documentation.
#
# The docs are built against the installed package (``pip install .``), so
# autodoc documents the compiled extension rather than a mock of it.
#
# See https://www.sphinx-doc.org/en/master/usage/configuration.html

from importlib.metadata import version as _version

# -- Project information -----------------------------------------------------

project = "nglpy"
copyright = "2018, Dan Maljovec"
author = "Dan Maljovec"

# The full version, including alpha/beta/rc tags, and the short X.Y version
release = _version("nglpy")
version = ".".join(release.split(".")[:2])

# -- General configuration ---------------------------------------------------

extensions = ["sphinx.ext.autodoc", "sphinx.ext.napoleon", "sphinx.ext.viewcode"]

master_doc = "index"
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
pygments_style = "sphinx"

# -- Options for HTML output -------------------------------------------------

html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]
htmlhelp_basename = "nglpydoc"

# -- Options for LaTeX, manual page, and Texinfo output ----------------------

latex_documents = [
    (master_doc, "nglpy.tex", "nglpy Documentation", author, "manual")
]
man_pages = [(master_doc, "nglpy", "nglpy Documentation", [author], 1)]
texinfo_documents = [
    (
        master_doc,
        "nglpy",
        "nglpy Documentation",
        author,
        "nglpy",
        "Neighborhood graphs such as beta skeletons for Python.",
        "Miscellaneous",
    )
]
