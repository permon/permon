# Configuration file for the Sphinx documentation builder.

import datetime
import os
import re
import shutil
import subprocess
import sys
import time

petsc_dir = os.path.abspath(os.environ['PETSC_DIR'])
permon_dir = os.path.abspath(os.environ.get('PERMON_DIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')))
pkg_dir = os.path.abspath(os.environ.get('PERMON_PKG_DIR', permon_dir))

sys.path.insert(0, os.path.join(petsc_dir, 'doc'))
sys.path.insert(0, os.path.join(petsc_dir, 'doc', 'ext'))

import add_man_page_redirects
import build_manpages_c2html
import build_man_pages
import build_man_examples_links
import build_man_impls_links
import build_man_index
import build_c2html
import fix_man_page_edit_links
import make_links_relative
import update_htmlmap_links
import fix_pydata_margins

# -- Project information -------------------------------------------------------

is_svm = os.path.basename(pkg_dir).lower() == 'permonsvm' or os.path.isfile(os.path.join(pkg_dir, 'include', 'permonsvm.h'))
project = 'PermonSVM' if is_svm else 'PERMON'
repo_name = 'permonsvm' if is_svm else 'permon'
copyright = '2012-%d, The PERMON Development Team' % datetime.date.today().year
author = 'The PERMON Development Team'

try:
    git_describe_version = subprocess.check_output(['git', 'describe', '--always'], cwd=pkg_dir).strip().decode('utf-8')
except Exception:
    git_describe_version = 'master'

version = git_describe_version
release = git_describe_version

def _replace_in_file(path, old, new):
    with open(path, 'r') as fd:
        content = fd.read()
    updated = content.replace(old, new)
    if updated != content:
        with open(path, 'w') as fd:
            fd.write(updated)

# Adapt upstream PETSc doc builder scripts for PERMON / PermonSVM without duplicating them:
# 1. Disable PETSc khash generation in build_man_pages.main and use project heading
_orig_processdir_batched = build_man_pages.processdir_batched
def _permon_processdir_batched(pdir, bdir, d, doctext):
    orig_run = subprocess.run
    def _run_with_heading(cmd, *args, **kwargs):
        return orig_run([project if x == 'PETSc' else x for x in cmd], *args, **kwargs)
    subprocess.run = _run_with_heading
    try:
        return _orig_processdir_batched(pdir, bdir, d, doctext)
    finally:
        subprocess.run = orig_run
build_man_pages.processdir_batched = _permon_processdir_batched

def _permon_build_man_pages_main(pdir, build_dir, doctext, extra_roots=None):
    try:
        os.unlink(os.path.join(build_dir, 'manualpages', 'manualpages.cit'))
    except OSError:
        pass
    numberErrors = 0
    skip_dirs = build_man_pages._SKIP_DIRS + [os.environ.get('PETSC_ARCH', 'arch-docs')]
    for dirpath, dirnames, _ in os.walk(pdir, topdown=True):
        dirnames[:] = [d for d in dirnames if d not in skip_dirs and not d.startswith('arch')]
        numberErrors += build_man_pages.processdir_batched(pdir, build_dir, dirpath, doctext)
    if numberErrors:
        raise RuntimeError('Stopping document build since errors were detected in generating manual pages')
    with open(os.path.join(build_dir, 'manualpages', 'htmlmap'), mode='w') as mapf:
        with open(os.path.join(build_dir, 'manualpages', 'manualpages.cit')) as cit:
            mapf.write(re.sub(r'man\+../', 'man+manualpages/', cit.read()))
        with open(os.path.join(build_dir, 'manualpages', 'mpi.www.index')) as mpi:
            mapf.write(mpi.read())
build_man_pages.main = _permon_build_man_pages_main

try:
    edit_branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=pkg_dir).strip().decode('utf-8')
    if edit_branch == 'HEAD':
        edit_branch = 'master'
except Exception:
    edit_branch = 'master'

# 2. Rewrite GitLab petsc/petsc URLs in build_man_index and build_c2html_file to GitHub permon/<repo_name>
_orig_modifylevel = build_man_index.modifylevel
def _permon_modifylevel(filename, secname, _branch, pdir):
    lvl = _orig_modifylevel(filename, secname, edit_branch, pdir)
    _replace_in_file(filename, 'https://gitlab.com/petsc/petsc/-/edit/', f'https://github.com/permon/{repo_name}/edit/')
    return lvl
build_man_index.modifylevel = _permon_modifylevel

_orig_check_output = subprocess.check_output
def _permon_check_output(cmd, *args, **kwargs):
    if isinstance(cmd, list) and cmd[:3] == ['git', 'rev-parse', 'origin/release']:
        return _orig_check_output(['git', 'rev-parse', 'HEAD'], *args, **kwargs)
    return _orig_check_output(cmd, *args, **kwargs)
build_man_index.subprocess.check_output = _permon_check_output

_orig_printsingleindex = build_man_index.printsingleindex
def _permon_printsingleindex(outfilename, alphabet_dict):
    _orig_printsingleindex(outfilename, alphabet_dict)
    _replace_in_file(outfilename, 'PETSc Manual Pages', f'{project} Manual Pages')
build_man_index.printsingleindex = _permon_printsingleindex

# -- General configuration -----------------------------------------------------

needs_sphinx = '5.3'
nitpicky = True
master_doc = 'index'
templates_path = ['_templates']
exclude_patterns = ['_build*', 'Thumbs.db', '.DS_Store']
highlight_language = 'c'
numfig = True

# -- Extensions ----------------------------------------------------------------

extensions = [
    'sphinx_copybutton',
    'sphinx_design',
    'myst_parser',
    'html5_petsc',
    'sphinx_remove_toctrees',
]

copybutton_prompt_text = '$ '
myst_enable_extensions = ["fieldlist", "dollarmath", "amsmath", "deflist", "colon_fence"]
remove_from_toctrees = ['manualpages/*/[A-Z]*']

# -- Options for HTML output ---------------------------------------------------

html_theme = 'pydata_sphinx_theme'
html_static_path = ['_static']
html_css_files = ['css/custom.css']

html_theme_options = {
    "icon_links": [
        {
            "name": "GitHub",
            "url": f"https://github.com/permon/{repo_name}",
            "icon": "fab fa-github",
        },
    ],
    "use_edit_page_button": True,
    "footer_end": ["theme-version", "last-updated"],
    "header_links_before_dropdown": 10,
    "navigation_with_keys": True,
}

html_context = {
    "github_user": "permon",
    "github_repo": repo_name,
    "github_version": edit_branch,
    "doc_path": "doc",
}

html_last_updated_fmt = r'%Y-%m-%dT%H:%M:%S%z (' + git_describe_version + ')'

# -- Setup and event callbacks -------------------------------------------------

def _parallel_operation_allowed(operation):
    return operation == 'write'

def setup(app):
    app.is_parallel_allowed = _parallel_operation_allowed
    app.connect('builder-inited', builder_init_handler)
    app.connect('build-finished', build_finished_handler)
    app.petsc_dir = petsc_dir
    app.pkg_dir = pkg_dir
    app.build_dir = os.path.abspath(os.getcwd())

def builder_init_handler(app):
    global xtime
    if app.builder.name.endswith('html'):
        petsc_arch = os.environ.get('PETSC_ARCH', 'arch-docs')
        tools = build_manpages_c2html._get_arch_tools(app.petsc_dir, petsc_arch)
        doctext = tools['DOCTEXT']
        print('Using DOCTEXT:', doctext)

        print('============================================')
        print('Building all manual pages', flush=True)
        build_man_pages.main(app.pkg_dir, app.build_dir, doctext)
        print('============================================')

        print('============================================')
        print('Building manual page links to tutorials')
        build_man_examples_links.main(app.pkg_dir, app.build_dir)
        print('============================================')

        print('============================================')
        print('Building manual page links to implementations')
        build_man_impls_links.main(app.pkg_dir, app.build_dir)
        print('============================================')

        print('============================================')
        print('Building manual page indices')
        build_man_index.main(app.pkg_dir, app.build_dir)
        print('============================================')

        update_htmlmap_links.update_htmlmap_links(app.builder, os.path.join('manualpages', 'htmlmap'))
        ptype = 'html'
    else:
        ptype = 'pdf'
    print("============================================")
    print(f"    Running Sphinx on {project} " + ptype, flush=True)
    xtime = time.clock_gettime(time.CLOCK_REALTIME)

def build_finished_handler(app, exception):
    global xtime
    print("Time: " + str(time.clock_gettime(time.CLOCK_REALTIME) - xtime), flush=True)
    print("============================================")
    if app.builder.name.endswith('html') and exception is None:
        petsc_arch = os.environ.get('PETSC_ARCH', 'arch-docs')
        tools = build_manpages_c2html._get_arch_tools(app.petsc_dir, petsc_arch)
        build_c2html.main(app.pkg_dir, app.build_dir, app.outdir, tools['C2HTML'], tools['MAPNAMES'])
        # build_c2html runs in worker processes, so rewrite GitLab blob URLs on the generated c2html files here.
        for sub in ('src', 'include'):
            for r, _, files in os.walk(os.path.join(app.outdir, sub)):
                for f in files:
                    if f.endswith('.html'):
                        _replace_in_file(os.path.join(r, f), 'https://gitlab.com/petsc/petsc/-/blob/', f'https://github.com/permon/{repo_name}/blob/')
        make_links_relative.make_links_relative(app.outdir)
        fix_man_page_edit_links.fix_man_page_edit_links(app.outdir)
        fix_pydata_margins.fix_pydata_margins(app.outdir)
        if app.builder.name == 'dirhtml':
            add_man_page_redirects.add_man_page_redirects(app.outdir)
        if os.path.isdir(os.path.join(app.outdir, '_sources', 'manualpages')):
            shutil.rmtree(os.path.join(app.outdir, '_sources', 'manualpages'))
        if app.builder.name == 'html':
            print("==========================================================================")
            print("    open %s/index.html in your browser to view the documentation " % app.outdir)
            print("==========================================================================")
