#!/bin/bash
# A failed FoM verdict is reusable only after every requested artifact exists.
fisher_reference_complete() {
  local output="${1:?}" kind="${2:-contours}" file
  for file in fisher/fisher.npz fisher/fom_accuracy.tsv wall_time.txt; do
    [ -f "${output}/${file}" ] && [ -s "${output}/${file}" ] || return 1
  done
  case "${kind}" in
    contours)
      for file in reference/reference.json reference/bounded_covariance.txt reference/fisher.txt; do
        [ -f "${output}/${file}" ] && [ -s "${output}/${file}" ] || return 1
      done
      ;;
    nmodels) ;;
    *) return 1 ;;
  esac
  grep -q $'\tfailed\t' "${output}/fisher/fom_accuracy.tsv"
}

# Preserve the failed status in progress.txt while permitting later steps.
# A resumed, complete FoM failure is deliberately not passed to run_step.
run_fisher_step() {
  local step="${1:?}" output="${2:?}" kind="${3:?}"
  shift 3
  if [ -n "${RESUME:-}" ] && ! step_done "${step}" && fisher_reference_complete "${output}" "${kind}"; then
    # The process can exit after writing the last file and before recording
    # its status. Keep this failed verdict visible in the final summary.
    if [ -n "${SUMMARY:-}" ] && ! awk -F '\t' -v step="$step" '
        $1 == "# start" && $3 == step { found = 0 }
        $1 ~ /^[+-]?[0-9]+$/ && $2 == step { found = ($3 != 0) }
        END { exit !found }
      ' "$SUMMARY"; then
      printf '%s\t%s\t1\t0\n' "${STAGE_NUMBER:?}" "$step" >> "$SUMMARY" || return 1
    fi
  else
    archive_incomplete_step "${step}" "${output}" || return 1
    if run_step "${step}" "$@"; then
      return 0
    fi
    if ! fisher_reference_complete "${output}" "${kind}"; then
      error "STEP FAILED: ${step}"
      return 1
    fi
  fi
  # Reinstall from the saved result: an interruption may have happened
  # after wall_time.txt but before the run-local reference was copied.
  local -a reinstall=("$@")
  local requested_install= arg
  for arg in "${reinstall[@]}"; do
    if [ "$arg" = --install ]; then requested_install=1; fi
  done
  if [ "${reinstall[2]:-}" = compute ] && [ -n "$requested_install" ]; then
    reinstall[2]=install-complete
    if ! ( step_environment && "${PYTHON:?}" "${reinstall[@]:1}" ); then
      error "STEP FAILED: ${step}; complete reference installation failed"
      return 1
    fi
  fi
  warning "TEST FAILED: ${step}; retaining the complete failed FoM result at ${output}"
  return 0
}
