#!/usr/bin/env bash
# dacan-sycl.sh: the SYCL-built engine as a drop-in `exe` for serve/server.py (--engine dacan). The port's binary
# needs the oneAPI runtime of the dev image, so this runs it there with stdin/stdout attached (the serve protocol is
# lines on those pipes) and stderr going to the server's log. Paths in the config's args are the container's:
# the data root is mounted at /work.
#   DACAN_SYCL_ROOT   host directory mounted at /work        (default: two levels above this script's repo)
#   DACAN_SYCL_IMAGE  the runtime image                      (default: dacan-sycl-dev)
#   DACAN_SYCL_BIN    the engine binary, relative to the repo (default: build-sycl-aot/dacan)
#   DACAN_SYCL_NAME   the container's name                   (default: dacan-sycl-serve)
# Passed into the container: every variable of this script's environment that starts with DACAN_ (the config's
# "env" block arrives that way: the server puts it in the engine's environment), ONEAPI_ (level_zero:* for a
# two-card split, #423), UR_, IGC_, SYCL_ or ZES_. The port's own defaults (below) are overridden the same way,
# e.g. "env": {"DACAN_VERIFY_NO_HOST": "0"} in the config.
set -euo pipefail
here=$(cd "$(dirname "$0")/../.." && pwd)                 # the repo
root=${DACAN_SYCL_ROOT:-$(dirname "$here")}
repo_in=/work/$(basename "$here")
name=${DACAN_SYCL_NAME:-dacan-sycl-serve}
docker rm -f "$name" >/dev/null 2>&1 || true              # a container left behind by a killed server
args=""
for a in "$@"; do args+=" $(printf '%q' "$a")"; done
# the port's run-time switches: the device-built verify plan, and no host handshakes in it. NO_HOST is for a card on
# the xe driver (the host<->GPU flag stores are not visible there); an i915 card (Arc A-series) runs without it
# (docs/INTEL.md)
declare -A setting=([DACAN_VERIFY_DEVICE_PLAN]=1 [DACAN_VERIFY_NO_HOST]=1 [DACAN_STAGER_THREADS]=12)
while IFS= read -r k; do
    case "$k" in
        DACAN_SYCL_*) ;;                                 # this script's own settings
        DACAN_*|ONEAPI_*|UR_*|IGC_*|SYCL_*|ZES_*|NEOReadDebugKeys|OverrideDefaultFP64Settings) setting[$k]=${!k} ;;
    esac
done < <(compgen -e)
envs=()
for k in "${!setting[@]}"; do
    # the engine tests the switches by presence: a value of 0 (or empty) means "not set", so it is not passed on
    case "${setting[$k]}" in 0|"") ;; *) envs+=(-e "$k=${setting[$k]}") ;; esac
done
exec docker run --rm -i --name "$name" --device /dev/dri --oom-score-adj 1000 --stop-timeout 30 --no-healthcheck \
    --ulimit memlock=-1 \
    -v "$root:/work" \
    "${envs[@]}" \
    "${DACAN_SYCL_IMAGE:-dacan-sycl-dev}" \
    "cd $repo_in && exec ${DACAN_SYCL_BIN:-build-sycl-aot/dacan}$args"
