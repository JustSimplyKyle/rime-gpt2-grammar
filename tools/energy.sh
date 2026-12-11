#!/usr/bin/env bash
# Energy and CPU time per key of pk_rerank configurations, typing at a human pace, against Rime alone.
#
#   tools/energy.sh REPLAY SCHEMA FORMAT LIMIT PACE_MS ENTRY... [-- REPLAY_ARGS...]
#
# ENTRY: projectkey, llama (device auto) or llama:DEVICE (a name from `pkscore --devices`: Vulkan0, SYCL0,
# CUDA0, an OpenVINO NPU…, CPU). GGML_BACKENDS (colon-separated libggml-*.so paths) adds ggml backends to the
# llama entries. The baseline is the same Rime, with the same 10 sentences, and no reranker.
#
# Every run types LIMIT dev sentences through REPLAY (pk-replay-rime --pace), a key every PACE_MS. A desktop's
# idle power drifts by watts, as much as the reranker costs, so each run is measured against the idle power
# next to it: SETTLE_S unmeasured seconds, IDLE_S measured idle seconds, the run; after the last run one more
# idle window. A run's idle power is the mean of the windows before and after it, and their difference is its
# error bar (±). ROUNDS repeats everything, the order reversed every other round, and averages.
#
# Measured:
#   GPU  every DRM card's hwmon: energy1_input (a counter) where the driver has one, else power1_average or
#        power1_input sampled at 10 Hz; summed over cards
#   CPU  the RAPL package (power/energy-pkg) through `perf stat -a`, when allowed (root, or
#        `sudo sysctl kernel.perf_event_paranoid=0`). On laptops it also holds the integrated GPU and the NPU,
#        which have no sensor of their own.
#   time user + system CPU time of the replay (all its threads: Rime, the filter, the backend)
set -euo pipefail
replay=$1 schema=$2 format=$3 limit=$4 pace=$5
shift 5
entries=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do entries+=("$1"); shift; done
[ $# -gt 0 ] && shift
extra=("$@")
[ ${#entries[@]} -gt 0 ] || entries=(projectkey llama)
rounds=${ROUNDS:-1} idle_s=${IDLE_S:-20} settle_s=${SETTLE_S:-10}
work=$(mktemp -d)
trap 'kill $(jobs -p) 2>/dev/null || true; rm -rf "$work"' EXIT

counters=() samplers=()
for hw in /sys/class/drm/card*/device/hwmon/hwmon*; do
  if [ -r "$hw/energy1_input" ]; then counters+=("$hw/energy1_input")
  elif [ -r "$hw/power1_average" ]; then samplers+=("$hw/power1_average")
  elif [ -r "$hw/power1_input" ]; then samplers+=("$hw/power1_input")
  fi
done
cpu_energy=0
if perf stat -a -e power/energy-pkg/ -x, -o /dev/null true 2>/dev/null; then cpu_energy=1; fi

sample() {  # "seconds microwatts" (summed over the sampled sensors) into $1 until killed
  while :; do
    local sum=0 v
    for f in "${samplers[@]}"; do read -r v < "$f"; sum=$((sum + v)); done
    printf '%s %s\n' "$(date +%s.%N)" "$sum"
    sleep 0.1
  done > "$1"
}
counter_sum() { local sum=0 v; for f in "${counters[@]}"; do read -r v < "$f"; sum=$((sum + v)); done; echo "$sum"; }
calc() { echo "$*" | bc -l; }

# measure ID COMMAND...: writes "gpu_J cpu_J wall_s cpu_time_s" to $work/ID.result.
measure() {
  local id=$1
  shift
  local sampler="" e0 e1 t0 t1 gpu cpu=0
  if [ ${#samplers[@]} -gt 0 ]; then sample "$work/$id.samples" & sampler=$!; fi
  e0=$(counter_sum)
  t0=$(date +%s.%N)
  local wrap=(/run/current-system/sw/bin/time -f '%U %S' -o "$work/$id.time")
  if [ $cpu_energy = 1 ]; then
    "${wrap[@]}" perf stat -a -e power/energy-pkg/ -x, -o "$work/$id.perf" -- "$@" > "$work/$id.out" 2> "$work/$id.err"
  else
    "${wrap[@]}" "$@" > "$work/$id.out" 2> "$work/$id.err"
  fi
  t1=$(date +%s.%N)
  e1=$(counter_sum)
  if [ -n "$sampler" ]; then kill "$sampler" 2>/dev/null || true; wait "$sampler" 2>/dev/null || true; fi
  gpu=$(calc "($e1 - $e0) / 1000000")
  if [ -s "$work/$id.samples" ]; then
    gpu=$(calc "$gpu + $(awk 'NR > 1 { j += ($1 - t) * (w + $2) / 2e6 } { t = $1; w = $2 } END { printf "%.6f", j }' "$work/$id.samples")")
  fi
  [ $cpu_energy = 1 ] && cpu=$(awk -F, '/energy-pkg/ {print $1}' "$work/$id.perf")
  echo "$gpu $cpu $(calc "$t1 - $t0") $(awk '{print $1 + $2}' "$work/$id.time")" > "$work/$id.result"
}

idle_window=0
idle() {  # a measured idle window after an unmeasured settle; prints its id
  sleep "$settle_s"
  idle_window=$((idle_window + 1))
  measure "idle$idle_window" sleep "$idle_s"
}

# Configurations: 0 is the baseline.
printf 'patch:\n  translator/max_sentences: 10\n  translator/sentence_cutoff_threshold: 0.3\n' > "$work/c0.yaml"
labels=("Rime alone")
for entry in "${entries[@]}"; do
  backend=${entry%%:*} device=auto
  [[ $entry == *:* ]] && device=${entry#*:}
  yaml="$work/c${#labels[@]}.yaml"
  printf 'patch:\n  __include: pk_rerank:/patch\n  pk_rerank/backend: %s\n  pk_rerank/device: "%s"\n' "$backend" "$device" > "$yaml"
  if [ -n "${GGML_BACKENDS:-}" ]; then
    echo "  pk_rerank/ggml_backends:" >> "$yaml"
    IFS=: read -ra libs <<< "$GGML_BACKENDS"
    for lib in "${libs[@]}"; do echo "    - \"$lib\"" >> "$yaml"; done
  fi
  labels+=("$entry")
done
n=${#labels[@]}

# runs: "round config idle_before idle_after"
runs=()
idle >&2
for ((r = 1; r <= rounds; r++)); do
  order=($(seq 0 $((n - 1))))
  ((r % 2 == 0)) && order=($(seq $((n - 1)) -1 0))
  for c in "${order[@]}"; do
    before=$idle_window
    echo "round $r/$rounds: typing $limit sentences, a key every $pace ms: ${labels[$c]}…" >&2
    measure "r${r}c$c" "$replay" --schema "$schema" --format "$format" "${extra[@]}" --set dev --limit "$limit" \
      --pace "$pace" --custom "$work/c$c.yaml"
    if ! grep -q paced_keys "$work/r${r}c$c.out"; then
      echo "${labels[$c]} failed:" >&2
      tail -5 "$work/r${r}c$c.err" >&2
      exit 1
    fi
    if grep -q 'falling back' "$work/r${r}c$c.err"; then
      echo "  ${labels[$c]}: $(grep -o 'llama backend: .*' "$work/r${r}c$c.err" | head -1)" >&2
      [[ ${labels[$c]} == *"fell back"* ]] || labels[$c]="${labels[$c]} (fell back to projectkey)"
    fi
    idle >&2
    runs+=("$r $c $before $idle_window")
  done
done
keys=$(sed -n 's/.*"paced_keys":\([0-9]*\).*/\1/p' "$work/r1c0.out")

# Per run: energy above its idle (GPU + CPU), ± from the two idle windows, and CPU time.
declare -A above uncert gpu_above cpu_above cputime
for run in "${runs[@]}"; do
  read -r r c i0 i1 <<< "$run"
  read -r gpu cpu wall time < "$work/r${r}c$c.result"
  read -r g0 p0 w0 _ < "$work/idle$i0.result"
  read -r g1 p1 w1 _ < "$work/idle$i1.result"
  gw=$(calc "($g0 / $w0 + $g1 / $w1) / 2") pw=$(calc "($p0 / $w0 + $p1 / $w1) / 2")
  gpu_above[$r,$c]=$(calc "$gpu - $gw * $wall")
  cpu_above[$r,$c]=$(calc "$cpu - $pw * $wall")
  above[$r,$c]=$(calc "${gpu_above[$r,$c]} + ${cpu_above[$r,$c]}")
  du=$(calc "($g0 / $w0 - $g1 / $w1) / 2") dp=$(calc "($p0 / $w0 - $p1 / $w1) / 2")
  uncert[$r,$c]=$(calc "sqrt($du ^ 2) * $wall + sqrt($dp ^ 2) * $wall")
  cputime[$r,$c]=$time
done

mean() { local s=0 k=0; for v in "$@"; do s=$(calc "$s + $v"); k=$((k + 1)); done; calc "$s / $k"; }
printf '\n%d key(s) per run, %d round(s); idle windows %ss after %ss of settling\n' "$keys" "$rounds" "$idle_s" "$settle_s"
[ $cpu_energy = 1 ] || echo "CPU energy not measured (perf needs RAPL access: sudo sysctl kernel.perf_event_paranoid=0): GPU only."
printf '\n%-36s %11s %11s %8s │ %20s %16s\n' "" "GPU J>idle" "CPU J>idle" "CPU s" "mJ/key over Rime" "CPU ms/key over"
for ((c = 0; c < n; c++)); do
  g=() p=() t=() d=() u=()
  for ((r = 1; r <= rounds; r++)); do
    g+=("${gpu_above[$r,$c]}") p+=("${cpu_above[$r,$c]}") t+=("${cputime[$r,$c]}")
    d+=("$(calc "1000 * (${above[$r,$c]} - ${above[$r,0]}) / $keys")")
    u+=("$(calc "1000 * (${uncert[$r,$c]} + ${uncert[$r,0]}) / $keys")")
  done
  if [ "$c" = 0 ]; then
    key="—" ms="—"
  else
    spread=0
    if [ "$rounds" -gt 1 ]; then
      lo=$(printf '%s\n' "${d[@]}" | sort -g | head -1) hi=$(printf '%s\n' "${d[@]}" | sort -g | tail -1)
      spread=$(calc "($hi - $lo) / 2")
    fi
    err=$(mean "${u[@]}")
    err=$(calc "if ($spread > $err) $spread else $err")
    key=$(printf '%.0f ± %.0f' "$(mean "${d[@]}")" "$err")
    ms=$(printf '%.1f' "$(calc "1000 * ($(mean "${t[@]}") - $(mean $(for ((r = 1; r <= rounds; r++)); do echo "${cputime[$r,0]}"; done))) / $keys")")
  fi
  cpu_col=n/a
  [ $cpu_energy = 1 ] && cpu_col=$(printf '%.1f' "$(mean "${p[@]}")")
  printf '%-36s %11.1f %11s %8.1f │ %20s %16s\n' "${labels[$c]}" "$(mean "${g[@]}")" "$cpu_col" "$(mean "${t[@]}")" "$key" "$ms"
done
[ ${#counters[@]} -eq 0 ] && [ ${#samplers[@]} -eq 0 ] && echo "No GPU power sensor found."
exit 0
