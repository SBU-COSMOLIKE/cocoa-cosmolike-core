#!/bin/bash
# Preserve an unfinished directory outside every publish glob before retry.
# The caller owns RUN_DIR and step_done, and calls this immediately before
# run_step for a Python entrypoint that refuses an existing output folder.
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

# A completed install/plot must rerun if any input step was unfinished when
# this stage resumed. Call before run_step has a chance to mark inputs done.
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
