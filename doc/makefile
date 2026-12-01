# Specify SPHINXOPTS via 'make' invocation to change/reset defaults, SPHINXOPTS_EXTRA to add extra options to defaults
SPHINXOPTS    = --fresh-env --write-all --show-traceback -j auto
SPHINXBUILD   = sphinx-build
export PERMON_DIR ?= $(abspath ..)
export PERMON_PKG_DIR ?= $(abspath ..)
override PETSC_ARCH := $(or $(strip $(PETSC_ARCH)),arch-docs)
export PETSC_ARCH
DOCS_DIR      = $(PERMON_PKG_DIR)/$(PETSC_ARCH)/doc
SOURCEDIR     = $(DOCS_DIR)/source/doc
BUILDDIR      = $(DOCS_DIR)/_build
LINKCHECKDIR  = $(BUILDDIR)/linkcheck
DOCS_VENV     = $(or $(wildcard $(PETSC_DIR)/petsc-doc-env),$(PERMON_DIR)/permon-doc-env)

# First so that "make" without arguments is like "make help".
help:
	-@echo "   make docs - build the HTML website inside a created Python virtual environment (venv)"

.PHONY: help checklinks checklinks_rule clean docs-env docs-source docs website-deploy

Makefile makefile $(PERMON_DIR)/doc/makefile: ;
%makefile: ;

checklinks_rule: docs-source
	@cd "$(SOURCEDIR)" && $(SPHINXBUILD) --builder linkcheck . "$(abspath $(LINKCHECKDIR))" $(SPHINXOPTS) $(SPHINXOPTS_EXTRA)
	@echo
	@echo "Check finished. Report is in $(LINKCHECKDIR)."

docs-env:
	test -x "$(DOCS_VENV)/bin/python" || (python3 -m venv "$(DOCS_VENV)" && . "$(DOCS_VENV)/bin/activate" && python -m pip install -r "$(PETSC_DIR)/doc/requirements.txt")

checklinks: docs-env
	. "$(DOCS_VENV)/bin/activate" && $(MAKE) checklinks_rule

docs-source:
	python3 -B "$(PERMON_DIR)/doc/prepare_docs.py" "$(PERMON_PKG_DIR)" "$(PETSC_ARCH)" "$(PETSC_DIR)" "$(PERMON_DIR)"

clean:
	${RM} -r "$(abspath $(BUILDDIR))" "$(DOCS_DIR)/source"

website-deploy: docs-source
	cd "$(SOURCEDIR)" && $(SPHINXBUILD) --builder dirhtml . "$(abspath $(BUILDDIR))" $(SPHINXOPTS) $(SPHINXOPTS_EXTRA)

# use this rule to build the documentation on your machine when working on PERMON documentation
docs: docs-env clean
	. "$(DOCS_VENV)/bin/activate" && $(MAKE) SPHINXOPTS_EXTRA="--fail-on-warning --keep-going -j auto" html

# Catch-all target: route all unknown targets to Sphinx using the new "make mode" option.
%: makefile docs-source
	@cd "$(SOURCEDIR)" && $(SPHINXBUILD) -M $@ . "$(abspath $(BUILDDIR))" $(SPHINXOPTS) $(SPHINXOPTS_EXTRA)
