#!/usr/bin/env python3
"""Clang-based documentation and style linter wrapper for PERMON and PermonSVM."""
import argparse
import multiprocessing as mp
import os
import subprocess
import sys

try:
  import petsclinter as pl
except ModuleNotFoundError as mnfe:
  petsc_dir = os.environ.get('PETSC_DIR')
  if not petsc_dir:
    for i, arg in enumerate(sys.argv[1:], start=1):
      if arg.startswith('--PETSC_DIR='):
        petsc_dir = arg.split('=', 1)[1]
        break
      if arg == '--PETSC_DIR' and i + 1 < len(sys.argv):
        petsc_dir = sys.argv[i + 1]
        break
  if not petsc_dir:
    raise RuntimeError('Must set PETSC_DIR environment variable or pass --PETSC_DIR') from mnfe
  sys.path.insert(0, os.path.join(petsc_dir, 'lib', 'petsc', 'bin', 'maint', 'petsclinter'))
  import petsclinter as pl


def _patch_libclang_compat():
  """Work around libclang / system clang.cindex differences on newer LLVM."""
  orig_find = pl.util.try_to_find_libclang_dir

  def _find_libclang_dir():
    try:
      return orig_find()
    except FileNotFoundError:
      try:
        libdir = subprocess.check_output(['llvm-config', '--libdir'], text=True).strip()
      except (FileNotFoundError, subprocess.CalledProcessError):
        return None
      return pl.Path(libdir).resolve(strict=True) if libdir else None

  pl.util.try_to_find_libclang_dir = _find_libclang_dir

  import clang.cindex as clx
  if getattr(clx.File, '__hash__', None) is None:
    clx.File.__hash__ = lambda self: hash(self.name)
    if 'fork' in mp.get_all_start_methods():
      mp.set_start_method('fork', force=True)


def _collect_private_headers(pkg_dir):
  private_dir = os.path.join(pkg_dir, 'include', 'permon', 'private')
  if not os.path.isdir(private_dir):
    return []
  return [
    f'#include <permon/private/{name}>'
    for name in sorted(os.listdir(private_dir))
    if name.endswith('.h') and name != 'petscimpl.h'
  ]


def _prepare_ns_args(ns_args, parser):
  if not ns_args.permon_dir:
    raise RuntimeError('Could not determine PERMON_DIR from environment, please set via --PERMON_DIR')

  permon_dir = os.path.abspath(ns_args.permon_dir)
  pkg_dir = os.path.abspath(ns_args.permon_pkg_dir or permon_dir)

  extra_compiler_flags = []
  if pkg_dir != permon_dir:
    extra_compiler_flags.extend([
      '-I' + os.path.join(pkg_dir, 'include'),
      '-I' + os.path.join(pkg_dir, ns_args.petsc_arch, 'include'),
    ])
  extra_compiler_flags.extend([
    '-I' + os.path.join(permon_dir, 'include'),
    '-I' + os.path.join(permon_dir, ns_args.petsc_arch, 'include'),
  ])

  extra_header_includes = _collect_private_headers(permon_dir)
  if pkg_dir != permon_dir:
    extra_header_includes.extend(_collect_private_headers(pkg_dir))

  if ns_args.src_path == parser.get_default('src_path'):
    ns_args.src_path = os.path.join(pkg_dir, 'src')
  if ns_args.patch_dir == parser.get_default('patch_dir'):
    ns_args.patch_dir = os.path.join(pkg_dir, 'permonLintPatches')

  ns_args.extra_compiler_flags = extra_compiler_flags + ns_args.extra_compiler_flags
  if not ns_args.extra_header_includes:
    ns_args.extra_header_includes = extra_header_includes

  return ns_args


def command_line_main():
  import petsclinter.main

  _patch_libclang_compat()

  permon_classid_map = {
    '_p_PERMON *': 'PERMON_CLASSID',
    '_p_QP *': 'QP_CLASSID',
    '_p_QPS *': 'QPS_CLASSID',
    '_p_QPC *': 'QPC_CLASSID',
    '_p_QPPF *': 'QPPF_CLASSID',
    '_p_SVM *': 'SVM_CLASSID',
  }
  for struct_name, classid_name in permon_classid_map.items():
    pl.checks.register_classid(struct_name, classid_name)

  parser = argparse.ArgumentParser(prog='permonlinter', add_help=False)
  group_permon = parser.add_argument_group(title='PERMON location settings')
  group_permon.add_argument(
    '--PERMON_DIR',
    required=False,
    default=os.environ.get('PERMON_DIR'),
    help='if unused, defaults to environment variable $PERMON_DIR',
    dest='permon_dir',
  )
  group_permon.add_argument(
    '--PERMON_PKG_DIR',
    required=False,
    default=os.environ.get('PERMON_PKG_DIR') or os.environ.get('PERMON_SVM_DIR'),
    help='package root directory (defaults to PERMON_PKG_DIR / PERMON_SVM_DIR / PERMON_DIR)',
    dest='permon_pkg_dir',
  )

  args, base_parser = pl.main.parse_command_line_args(parent_parsers=[parser])
  args = _prepare_ns_args(args, base_parser)
  return pl.main.namespace_main(args)


if __name__ == '__main__':
  sys.exit(command_line_main())
