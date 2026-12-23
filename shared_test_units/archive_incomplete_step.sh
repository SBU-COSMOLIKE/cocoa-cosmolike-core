#!/bin/bash
# Two resume helpers of the end-to-end data-vector run. A part script
# sources this file; the file only defines the two functions.
#
# Both functions use the caller's step_done, which is true when the last
# line of a step in progress.txt ends in 1. archive_incomplete_step also
# needs RUN_DIR (the run folder); invalidate_if_incomplete also needs
# PROGRESS (the path of progress.txt) and error.
#
# archive_incomplete_step STEP STEP_OUT
#
# Keep the output folder of an unfinished step and free its path.
#   - STEP: the name of the step in progress.txt.
#   - STEP_OUT: the folder that the step writes.
#
# Some Python steps refuse an output folder that already exists. Call
# this function immediately before run_step of such a step. When STEP is
# not done and STEP_OUT exists, the folder moves to
# RUN_DIR/incomplete/<STEP>_<YYYYMMDD>T<HHMMSS>, with _1, _2, ... added
# when that name is taken. No publish step reads RUN_DIR/incomplete/, so
# the partial output never reaches tests/. A done step is not changed.
#
# Returns 1 when the folder cannot be created or moved, else 0.
archive_incomplete_step() {
  local step="${1:?}" step_out="${2:?}" base target suffix
  if step_done "${step}" || [ ! -e "${step_out}" ]; then
    return 0
  fi
  mkdir -p "${RUN_DIR:?}/incomplete" || return 1
  base="${RUN_DIR}/incomplete/${step}_$(date +%Y%m%dT%H%M%S)"
  target="${base}"
  suffix=1
  while [ -e "${target}" ]; do
    target="${base}_${suffix}"
    suffix=$((suffix + 1))
  done
  mv "${step_out}" "${target}" || return 1
  printf 'Archived unfinished %s output at %s\n' "${step}" "${target}"
}

# invalidate_if_incomplete DOWNSTREAM UPSTREAM...
#
# Run a finished install or plot step again when one of its inputs runs
# again.
#   - DOWNSTREAM: the step that reads the results of the other steps.
#   - UPSTREAM...: the steps whose results DOWNSTREAM reads.
#
# When DOWNSTREAM is done and any UPSTREAM step is not, the function
# appends the line "DOWNSTREAM 0" to progress.txt. This resume then runs
# DOWNSTREAM again, after its inputs. Call it before run_step of the
# first UPSTREAM step: an input that finishes first counts as done, and
# the check would miss it.
#
# Returns 1 when progress.txt cannot be written, else 0.
invalidate_if_incomplete() {
  local downstream="${1:?}" upstream
  shift
  if ! step_done "${downstream}"; then
    return 0
  fi
  for upstream in "$@"; do
    if ! step_done "${upstream}"; then
      printf '%s 0\n' "${downstream}" >> "${PROGRESS:?}" \
        || { error "WRITE ${PROGRESS}"; return 1; }
      return 0
    fi
  done
}
