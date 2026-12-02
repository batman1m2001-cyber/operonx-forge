#!/usr/bin/env bash
# Forge bootstrap: the pod's command. It runs runner.py under a hard time limit, then deletes the pod,
# whatever happened. Small on purpose: this is the part that must never fail.
#
# Env set by Forge: FORGE_RUN_ID, FORGE_DEADLINE_AT (epoch s, absolute: a container restart can't extend it),
#   FORGE_GRACE_S (time after the deadline for the final upload), FORGE_RUNNER_URL, FORGE_PLAN_URL
# Env set by RunPod: RUNPOD_POD_ID, RUNPOD_API_KEY (pod-scoped; it may delete this pod: verified 2026-12-01)
set -u
API=https://api.runpod.io/v2

terminate() {
  local code i
  for i in 1 2 3 4 5; do
    code=$(curl -s -o /dev/null -w '%{http_code}' -X DELETE -H "Authorization: Bearer ${RUNPOD_API_KEY:-}" \
      "$API/pods/${RUNPOD_POD_ID:-none}")
    echo "[forge] delete pod: HTTP $code"
    case $code in 2*) sleep 60 ;; *) sleep 5 ;; esac   # after a 2xx the pod should be gone before the sleep ends
  done
  # Still alive: at least stop it (no GPU billing, and no restart loop).
  curl -s -o /dev/null -X POST -H "Authorization: Bearer ${RUNPOD_API_KEY:-}" -H 'Content-Type: application/json' \
    -d '{"action":"stop"}' "$API/pods/${RUNPOD_POD_ID:-none}/action"
  sleep 60
}
trap terminate EXIT

LIMIT=$(( FORGE_DEADLINE_AT + ${FORGE_GRACE_S:-900} - $(date +%s) ))
if [ "$LIMIT" -le 0 ]; then echo "[forge] past the deadline: shutting down"; exit 0; fi
curl -fsS --retry 5 --retry-all-errors "$FORGE_RUNNER_URL" -o /tmp/forge-runner.py || exit 0
timeout --kill-after=30 "$LIMIT" python3 /tmp/forge-runner.py
echo "[forge] runner exited with $?"
