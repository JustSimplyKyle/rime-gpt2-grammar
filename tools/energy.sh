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
cpu_energy=0 rapl=()
if perf stat -a -e power/energy-pkg/ -x, -o /dev/null true 2>/dev/null; then
  cpu_energy=1
  # Every RAPL domain this CPU has: pkg (the package), and where present gpu (the integrated GPU, inside pkg)
  # and psys (the whole platform, on laptops).
  for domain in pkg gpu psys; do
    perf stat -a -e "power/energy-$domain/" -x, -o /dev/null true 2>/dev/null && rapl+=("$domain")
  done
fi
# Intel NPUs (intel_vpu, Linux 6.11+) report the time they spent running jobs, not their power.
npu_busy=$(ls /sys/bus/pci/drivers/intel_vpu/*/npu_busy_time_us 2>/dev/null | head -1 || true)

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

# measure ID COMMAND...: writes "gpu=J pkg=J [psys=J igpu=J] wall=s time=s npu=us" to $work/ID.result.
measure() {
  local id=$1
  shift
  local sampler="" e0 e1 t0 t1 gpu n0=0 n1=0
  if [ ${#samplers[@]} -gt 0 ]; then sample "$work/$id.samples" & sampler=$!; fi
  [ -n "$npu_busy" ] && read -r n0 < "$npu_busy"
  e0=$(counter_sum)
  t0=$(date +%s.%N)
  local wrap=(/run/current-system/sw/bin/time -f '%U %S' -o "$work/$id.time")
  if [ $cpu_energy = 1 ]; then
    local events=()
    for d in "${rapl[@]}"; do events+=(-e "power/energy-$d/"); done
    "${wrap[@]}" perf stat -a "${events[@]}" -x, -o "$work/$id.perf" -- "$@" > "$work/$id.out" 2> "$work/$id.err"
  else
    "${wrap[@]}" "$@" > "$work/$id.out" 2> "$work/$id.err"
  fi
  t1=$(date +%s.%N)
  e1=$(counter_sum)
  [ -n "$npu_busy" ] && read -r n1 < "$npu_busy"
  if [ -n "$sampler" ]; then kill "$sampler" 2>/dev/null || true; wait "$sampler" 2>/dev/null || true; fi
  gpu=$(calc "($e1 - $e0) / 1000000")
  if [ -s "$work/$id.samples" ]; then
    gpu=$(calc "$gpu + $(awk 'NR > 1 { j += ($1 - t) * (w + $2) / 2e6 } { t = $1; w = $2 } END { printf "%.6f", j }' "$work/$id.samples")")
  fi
  local line="gpu=$gpu"
  if [ $cpu_energy = 1 ]; then
    for d in "${rapl[@]}"; do
      line+=" $([ "$d" = gpu ] && echo igpu || echo "$d")=$(awk -F, -v e="energy-$d/" 'index($3, e) {print $1}' "$work/$id.perf")"
    done
  else
    line+=" pkg=0"
  fi
  echo "$line wall=$(calc "$t1 - $t0") time=$(awk '{print $1 + $2}' "$work/$id.time") npu=$((n1 - n0))" > "$work/$id.result"
}
field() { sed -n "s/.*\b$2=\([^ ]*\).*/\1/p" "$work/$1.result"; }  # field ID NAME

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

# Per run and channel: energy above the run's idle (the mean power of the windows before and after it), and
# an error bar from their difference. Channels: gpu (discrete GPUs' hwmon), pkg (CPU package, with any
# integrated GPU and NPU), igpu (the integrated GPU, inside pkg), psys (the platform, around pkg).
channels=(gpu pkg)
for d in "${rapl[@]}"; do [ "$d" = gpu ] && channels+=(igpu); [ "$d" = psys ] && channels+=(psys); done
declare -A above err total total_err cputime npu
for run in "${runs[@]}"; do
  read -r r c i0 i1 <<< "$run"
  id="r${r}c$c" wall=$(field "r${r}c$c" wall)
  w0=$(field "idle$i0" wall) w1=$(field "idle$i1" wall)
  for ch in "${channels[@]}"; do
    p0=$(calc "$(field "idle$i0" "$ch") / $w0") p1=$(calc "$(field "idle$i1" "$ch") / $w1")
    above[$r,$c,$ch]=$(calc "$(field "$id" "$ch") - ($p0 + $p1) / 2 * $wall")
    err[$r,$c,$ch]=$(calc "sqrt((($p0 - $p1) / 2) ^ 2) * $wall")
  done
  total[$r,$c]=$(calc "${above[$r,$c,gpu]} + ${above[$r,$c,pkg]}")
  total_err[$r,$c]=$(calc "${err[$r,$c,gpu]} + ${err[$r,$c,pkg]}")
  cputime[$r,$c]=$(field "$id" time)
  npu[$r,$c]=$(field "$id" npu)
done

mean() { local s=0 k=0; for v in "$@"; do s=$(calc "$s + $v"); k=$((k + 1)); done; calc "$s / $k"; }
over_rounds() {  # over_rounds ARRAY C [CH]: mean over rounds
  local values=() r
  for ((r = 1; r <= rounds; r++)); do
    if [ $# -gt 2 ]; then values+=("$(eval "echo \${$1[$r,$2,$3]}")"); else values+=("$(eval "echo \${$1[$r,$2]}")"); fi
  done
  mean "${values[@]}"
}

printf '\n%d key(s) per run, %d round(s); idle windows %ss after %ss of settling\n' "$keys" "$rounds" "$idle_s" "$settle_s"
[ $cpu_energy = 1 ] || echo "CPU energy not measured (perf needs RAPL access: sudo sysctl kernel.perf_event_paranoid=0): GPU only."
[ -n "$npu_busy" ] || echo "No Intel NPU (intel_vpu) busy-time counter."
printf '\nJ above idle per run:\n%-36s' ""
for ch in "${channels[@]}"; do printf ' %9s' "$ch"; done
printf ' %8s %8s │ %18s %12s\n' "CPU s" "NPU ms" "mJ/key over Rime" "CPU ms/key"
for ((c = 0; c < n; c++)); do
  printf '%-36s' "${labels[$c]}"
  for ch in "${channels[@]}"; do
    [ "$ch" != gpu ] && [ $cpu_energy = 0 ] && { printf ' %9s' n/a; continue; }
    printf ' %9.1f' "$(over_rounds above "$c" "$ch")"
  done
  printf ' %8.1f %8.0f' "$(over_rounds cputime "$c")" "$(calc "$(over_rounds npu "$c") / 1000")"
  if [ "$c" = 0 ]; then
    printf ' │ %18s %12s\n' "—" "—"
    continue
  fi
  d=() u=()
  for ((r = 1; r <= rounds; r++)); do
    d+=("$(calc "1000 * (${total[$r,$c]} - ${total[$r,0]}) / $keys")")
    u+=("$(calc "1000 * (${total_err[$r,$c]} + ${total_err[$r,0]}) / $keys")")
  done
  spread=0
  if [ "$rounds" -gt 1 ]; then
    lo=$(printf '%s\n' "${d[@]}" | sort -g | head -1) hi=$(printf '%s\n' "${d[@]}" | sort -g | tail -1)
    spread=$(calc "($hi - $lo) / 2")
  fi
  e=$(mean "${u[@]}")
  e=$(calc "if ($spread > $e) $spread else $e")
  ms=$(calc "1000 * ($(over_rounds cputime "$c") - $(over_rounds cputime 0)) / $keys")
  printf ' │ %18s %12.1f\n' "$(printf '%.0f ± %.0f' "$(mean "${d[@]}")" "$e")" "$ms"
done
echo
echo "mJ/key over Rime: (gpu + pkg) above idle, minus Rime alone's, per key. pkg holds integrated GPUs and NPUs;"
echo "NPU ms is the NPU's busy time per run (intel_vpu), which shows whether it did the work."
[ ${#counters[@]} -eq 0 ] && [ ${#samplers[@]} -eq 0 ] && echo "No discrete GPU power sensor found."
exit 0
