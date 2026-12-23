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
    if [ -n "${SUMMARY:-}" ] && ! awk -v step="$step" '
        $2 == step && $3 != 0 { found = 1 }
        END { exit !found }
      ' "$SUMMARY"; then
      printf '%s\t%s\t1\t0\n' "${STAGE_NUMBER:?}" "$step" >> "$SUMMARY" || return 1
    fi
    warning "TEST FAILED: ${step}; reusing complete FoM-failed reference at ${output}"
    return 0
  fi
  archive_incomplete_step "${step}" "${output}" || return 1
  if run_step "${step}" "$@"; then
    return 0
  fi
  if fisher_reference_complete "${output}" "${kind}"; then
    warning "TEST FAILED: ${step}; complete FoM-failed reference retained at ${output}"
    return 0
  fi
  error "STEP FAILED: ${step}"
  return 1
}
