#!/usr/bin/env bash
# Day 177: build, run, check and stop the model server's container. GitHub Actions runs this from the
# repository's root (.github/workflows/serve-container.yml); every line below carries its own comment.
set -uo pipefail                                                  # unset names are errors; a pipe fails if any part fails
B="${1:-build}"                                                   # the build folder, given as the first argument
W=week-26-mlops-serving-models                                    # this week's folder
IMG=adult-model:177                                               # the image's name and tag
status=0                                                          # the exit code at the end: 1 if a check fails
now() { python3 -c 'import time; print(f"{time.time():.3f}")'; }  # the time in seconds, as text
el() { python3 -c 'import sys; print(f"{float(sys.argv[2]) - float(sys.argv[1]):.2f}")' "$1" "$2"; }  # seconds between two times

echo "== the runner"                                              # section banner
echo "runner: $(uname -srm); $(docker --version)"                 # the machine and Docker
echo "== the build folder"                                        # section banner
python3 "$W/day177_exercise.py" --stage "$B"                      # Dockerfile, requirements and app/ with the 7 files

echo "== a cold build (nothing cached)"                           # section banner
t0=$(now)                                                         # the clock starts
docker build --no-cache --progress=plain -t "$IMG" "$B" > build1.log 2>&1 || status=1  # the whole build, logged
t1=$(now)                                                         # the clock stops
grep -E '^#[0-9]+ \[[0-9]+/[0-9]+\]|Successfully installed' build1.log | awk '!seen[$0]++'  # the steps, once each, and what pip installed
echo "cold build: $(el "$t0" "$t1") s"                            # how long it took
BASE=$(grep -m1 '^FROM' "$B/Dockerfile" | cut -d' ' -f2)          # the base image, as the Dockerfile names it (name:tag@digest)
BASE="${BASE%%:*}@${BASE##*@}"                                   # name@digest: how Docker stores an image pulled by digest
docker pull -q "$BASE" > /dev/null                                # the build pulled it into its own cache, not into docker's image list
echo "image size: $(docker image inspect "$IMG" --format '{{.Size}}') bytes; base image $(docker image inspect "$BASE" --format '{{.Size}}') bytes"  # both sizes
docker history --human=false --no-trunc --format '{{.Size}}|{{.CreatedBy}}' "$IMG" | cut -c1-150 | sed 's/^/layer /'  # every layer, newest first
docker run --rm "$IMG" python -c "import sys, numpy; print('inside the image: Python', sys.version.split()[0], 'numpy', numpy.__version__)"  # versions
echo "inside the image: $(docker run --rm "$IMG" python -I "$W/day177_exercise.py" --blas)"  # the CPU and the kernels OpenBLAS chose
echo "user inside the image: $(docker run --rm "$IMG" id)"        # not root

echo "== run it and send the golden requests"                     # section banner
start=$(now)                                                      # docker run starts here
docker run -d --name m1 -p 8000:8000 "$IMG" > /dev/null           # in the background, port 8000 published
python3 "$W/day177_ci_check.py" http://127.0.0.1:8000 "$W/day177_golden.json" "$start" || status=1  # the comparisons
last=""                                                           # the last health status printed
for i in $(seq 1 60); do                                          # up to 30 s, every half second
  h=$(docker inspect --format '{{.State.Health.Status}}' m1)       # docker's own view, from the HEALTHCHECK
  [ "$h" != "$last" ] && echo "docker's health status: $h at $(el "$start" "$(now)") s after docker run"  # each change
  last=$h; [ "$h" = healthy ] && break; sleep 0.5                 # stop once healthy
done                                                              # the loop ends

echo "== docker stop, with the SIGTERM handler"                   # section banner
t0=$(now); docker stop m1 > /dev/null; t1=$(now)                  # SIGTERM, then SIGKILL after 10 s if still running
echo "with the handler: stop took $(el "$t0" "$t1") s, exit code $(docker inspect --format '{{.State.ExitCode}}' m1)"  # how it ended
docker logs m1 2>&1 | grep -v '"GET /health' | tail -n 4          # the server's last lines, health polls left out
docker rm m1 > /dev/null                                          # removed

echo "== docker stop, with SIGTERM left unhandled"                # section banner
docker run -d --name m2 -p 8001:8000 "$IMG" python -I "$W/day177_exercise.py" --serve --host 0.0.0.0 --port 8000 --no-sigterm > /dev/null  # no handler
python3 "$W/day177_ci_check.py" http://127.0.0.1:8001 --wait      # until it answers
t0=$(now); docker stop m2 > /dev/null; t1=$(now)                  # Python as process 1 ignores SIGTERM without a handler
echo "without the handler: stop took $(el "$t0" "$t1") s, exit code $(docker inspect --format '{{.State.ExitCode}}' m2)"  # killed
docker rm m2 > /dev/null                                          # removed

echo "== the same image with OpenBLAS kernels forced"            # section banner
for core in Haswell SkylakeX; do                                  # the kernels this lesson's PC uses, then AVX-512 ones
  echo "forced $core: $(docker run --rm -e OPENBLAS_CORETYPE=$core "$IMG" python -I "$W/day177_exercise.py" --blas 2>&1 | tail -n 1)"  # what OpenBLAS reports
  docker run -d --name "k$core" -e OPENBLAS_CORETYPE=$core -p 8002:8000 "$IMG" > /dev/null  # the server with those kernels
  python3 "$W/day177_ci_check.py" http://127.0.0.1:8002 "$W/day177_golden.json" "$(now)" 2>&1 | grep -E "rows|not healthy" | sed "s/^/  $core: /"  # the comparison
  docker rm -f "k$core" > /dev/null                               # removed
done                                                              # both kernels
echo "== rebuild after a one-line code change"                    # section banner
echo "# a one-line change, to show which layers the cache keeps" >> "$B/app/$W/day177_exercise.py"  # the code changes
t0=$(now)                                                         # the clock starts
docker build --progress=plain -t "$IMG-b" "$B" > build2.log 2>&1 || status=1  # with the cache
t1=$(now)                                                         # the clock stops
grep -E '^#[0-9]+ (\[[0-9]+/[0-9]+\]|CACHED)' build2.log          # which steps ran and which came from the cache
echo "rebuild with cache: $(el "$t0" "$t1") s"                    # how long it took
echo "== done: exit status $status"                               # the result
exit "$status"                                                    # 1 fails the job
