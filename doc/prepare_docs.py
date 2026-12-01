#!/usr/bin/env python3
"""Prepare the Sphinx source tree under PETSC_ARCH/doc without modifying doc/."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def _symlink(src, dst):
  if not dst.exists() and not dst.is_symlink() and src.exists():
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.symlink_to(src, target_is_directory=src.is_dir())


def main(pkg_dir, petsc_arch='arch-docs', petsc_dir=None, permon_dir=None):
  pkg_dir = Path(pkg_dir).resolve()
  petsc_dir = Path(petsc_dir or os.environ['PETSC_DIR']).resolve()
  permon_dir = Path(permon_dir or os.environ.get('PERMON_DIR', pkg_dir)).resolve()
  docs_dir = pkg_dir / petsc_arch / 'doc'
  source_root = docs_dir / 'source'
  source_root.mkdir(parents=True, exist_ok=True)

  # Preserve repository-relative paths used by source includes and downloads.
  for name in ['src', 'include']:
    _symlink(pkg_dir / name, source_root / name)

  # Include uncommitted sources, but not ignored output from older in-source builds.
  files = subprocess.check_output(
    ['git', 'ls-files', '-z', '--cached', '--others', '--exclude-standard', '--', 'doc'],
    cwd=pkg_dir,
  ).decode().split('\0')
  files = {name for name in files if name and (pkg_dir / name).is_file()}
  manifest = source_root / 'files.json'
  if manifest.exists():
    for name in set(json.loads(manifest.read_text())) - files:
      (source_root / name).unlink(missing_ok=True)
  for name in sorted(files):
    target = source_root / name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(pkg_dir / name, target)
  manifest.write_text(json.dumps(sorted(files)))

  # Reuse shared conf.py from PERMON_DIR/doc if the package does not override it.
  conf_target = source_root / 'doc' / 'conf.py'
  if not (pkg_dir / 'doc' / 'conf.py').is_file() and (permon_dir / 'doc' / 'conf.py').is_file():
    conf_target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(permon_dir / 'doc' / 'conf.py', conf_target)

  # Symlink shared doctext definitions, mpi.www.index, and custom.css from PETSC_DIR/doc.
  petsc_doc = petsc_dir / 'doc'
  for rel in ['manualpages/doctext', 'manualpages/mpi.www.index', '_static/css/custom.css']:
    _symlink(petsc_doc / rel, source_root / 'doc' / rel)


if __name__ == '__main__':
  main(*sys.argv[1:])
