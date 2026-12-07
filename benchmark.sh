#!/bin/bash

if [ "$#" -lt 2 ]; then
    echo "Error: Missing arguments."
    echo "Usage:   $0 <source.cu> <model1.bin [model2.bin ...]> [num_runs] [steps]"
    echo "Example: $0 run_new.cu llama2_7b.bin 5 256"
    echo "Example: $0 run_uma.cu stories15M.bin stories42M.bin stories110M.bin 30"
    exit 1
fi

SRC="$1"
if [[ ! "$SRC" == *.cu ]]; then
    echo "Error: First argument must be a CUDA source file ending in .cu"
    exit 1
fi
shift

# Parse one or more .bin model files followed by optional [num_runs] and [steps]
MODELS=()
EXTRA_ARGS=()
for arg in "$@"; do
    if [[ "$arg" == *.bin ]]; then
        MODELS+=("$arg")
    else
        EXTRA_ARGS+=("$arg")
    fi
done

if [ "${#MODELS[@]}" -eq 0 ]; then
    echo "Error: At least one .bin model file must be specified."
    echo "Usage: $0 <source.cu> <model1.bin [model2.bin ...]> [num_runs] [steps]"
    exit 1
fi

NUM_RUNS="${EXTRA_ARGS[0]:-3}"
STEPS="${EXTRA_ARGS[1]:-256}"

BASE_NAME=$(basename "$SRC")
BIN="./${BASE_NAME//./}"

# Generation Configuration
PROMPT="One day, Lily met a Shoggoth"
TEMP=0.8
TOP_P=0.9
SEED=42

# 1. Compile targeting the DGX Spark GB10 architecture (-DUSE_CUDA supports original run.cu too)
echo "Compiling $SRC for NVIDIA DGX Spark..."
nvcc -O3 --use_fast_math -arch=native -DUSE_CUDA -DUSE_ANON_SWAP "$SRC" -o "$BIN" -lm -lcublas
if [ $? -ne 0 ]; then
    echo "Compilation failed! Please check arguments and/or CUDA toolkit installation."
    exit 1
fi

echo "===================================================================================================="
echo "Starting Inference Benchmarks on NVIDIA DGX Spark"
echo "  Binary: $BIN | Models: ${MODELS[*]} | Runs: $NUM_RUNS | Steps: $STEPS"
echo "===================================================================================================="

for model in "${MODELS[@]}"; do
    if [ ! -f "$model" ]; then
        echo "Model file $model not found! Skipping..."
        continue
    fi

    model_size_bytes=$(stat -c%s "$model" 2>/dev/null || stat -f%z "$model")
    model_size_mb=$(awk "BEGIN {printf \"%.2f\", $model_size_bytes / (1024 * 1024)}")

    # Adapt warm-up steps and polling interval if model exceeds 100 GiB (out-of-core swap)
    is_huge=$(awk "BEGIN {print ($model_size_bytes > 100 * 1024 * 1024 * 1024) ? 1 : 0}")
    if [ "$is_huge" -eq 1 ]; then
        WARMUP_STEPS=2
        POLL_MS=200
    else
        WARMUP_STEPS="$STEPS"
        POLL_MS=20
    fi

    echo ""
    echo "----------------------------------------------------------------------------------------------------"
    echo "Model: $model | Size: ${model_size_mb} MiB | Steps: $STEPS | Runs: $NUM_RUNS"
    echo "----------------------------------------------------------------------------------------------------"

    echo "Running warm-up pass ($WARMUP_STEPS steps)..."
    $BIN "$model" -n "$WARMUP_STEPS" -t "$TEMP" -p "$TOP_P" -s "$SEED" -i "$PROMPT" > /dev/null 2>&1

    sum_speed=0
    sum_bw=0
    sum_itl=0
    sum_ttft=0
    sum_power=0
    sum_energy=0
    sum_mem=0
    peak_mem=0
    peak_swap=0

    for ((i=1; i<=NUM_RUNS; i++)); do
        rm -f /tmp/gpu_power.log /tmp/gpu_mem.log /tmp/rss_run.log /tmp/run_stderr.log /tmp/swap_run.log

        # Start background pollers for GPU power, CUDA memory, and OS SwapUsed
        nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits -lms "$POLL_MS" > /tmp/gpu_power.log 2>/dev/null &
        power_pid=$!
        nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits -lms "$POLL_MS" > /tmp/gpu_mem.log 2>/dev/null &
        mem_pid=$!
        (while true; do awk '/SwapTotal/ {t=$2} /SwapFree/ {f=$2} END {printf "%.1f\n", (t-f)/1024}' /proc/meminfo >> /tmp/swap_run.log; sleep 0.1; done) &
        swap_pid=$!

        sleep 0.2

        start_ns=$(date +%s%N)
        if [ "$is_huge" -eq 1 ]; then
            # Stream stderr live for huge out-of-core runs so step progress is visible
            /usr/bin/time -f "%M" -o /tmp/rss_run.log $BIN "$model" -n "$STEPS" -t "$TEMP" -p "$TOP_P" -s "$SEED" -i "$PROMPT" 2>&1 >/dev/null | tee /tmp/run_stderr.log >&2
        else
            # Capture stderr quietly for normal in-memory runs
            /usr/bin/time -f "%M" -o /tmp/rss_run.log $BIN "$model" -n "$STEPS" -t "$TEMP" -p "$TOP_P" -s "$SEED" -i "$PROMPT" >/dev/null 2>/tmp/run_stderr.log
        fi
        end_ns=$(date +%s%N)

        # Stop background pollers
        kill $power_pid $mem_pid $swap_pid 2>/dev/null
        wait $power_pid $mem_pid $swap_pid 2>/dev/null

        # 1. Extract unrounded raw_speed for accurate math; use 4 decimals if < 10 tok/s, else 2 decimals
        raw_speed=$(awk '/achieved tok\/s:/ {print $3}' /tmp/run_stderr.log | tail -n 1)
        if [ -z "$raw_speed" ]; then raw_speed=0; fi
        speed=$(awk "BEGIN {printf ($raw_speed > 0 && $raw_speed < 10) ? \"%.4f\" : \"%.2f\", $raw_speed}")

        # 2. BW (GB/s) = (Model Size in Bytes * raw_speed) / 1e9
        bw=$(awk "BEGIN {printf \"%.2f\", ($model_size_bytes * $raw_speed) / 1e9}")

        # 3. ITL (ms) = 1000 / raw_speed
        itl=$(awk "BEGIN {printf \"%.2f\", ($raw_speed > 0) ? (1000 / $raw_speed) : 0}")

        # 4. TTFT (ms) = Total Wall Time - Timed Generation Time for (STEPS - 1) tokens
        ttft=$(awk "BEGIN {
            wall_ms = ($end_ns - $start_ns) / 1e6;
            gen_ms = ($raw_speed > 0) ? ((($STEPS - 1) * 1000) / $raw_speed) : 0;
            diff = wall_ms - gen_ms;
            printf \"%.2f\", (diff > 0) ? diff : 0
        }")

        # 5. Power (W) averaged across active samples
        power=$(awk '$1 ~ /^[0-9.]+$/ {sum+=$1; c++} END {printf "%.2f", (c>0) ? sum/c : 0}' /tmp/gpu_power.log)

        # 6. Energy (J/tok) = Power / raw_speed
        energy=$(awk "BEGIN {printf \"%.4f\", ($raw_speed > 0) ? ($power / $raw_speed) : 0}")

        # 7. Mem (MiB) = Host Peak RSS + CUDA Compute App Allocation (plus Peak Swap tracked separately)
        rss_mib=$(awk '$1 ~ /^[0-9]+$/ {printf "%.1f", $1 / 1024}' /tmp/rss_run.log)
        if [ -z "$rss_mib" ]; then rss_mib=0; fi
        cuda_mib=$(awk '$1 ~ /^[0-9.]+$/ {if ($1>max) max=$1} END {printf "%.1f", max+0}' /tmp/gpu_mem.log)
        swap_mib=$(awk '$1 ~ /^[0-9.]+$/ {if ($1>max) max=$1} END {printf "%.1f", max+0}' /tmp/swap_run.log)
        mem=$(awk "BEGIN {printf \"%.1f\", $rss_mib + $cuda_mib}")

        peak_mem=$(awk "BEGIN {printf \"%.1f\", ($mem > $peak_mem) ? $mem : $peak_mem}")
        peak_swap=$(awk "BEGIN {printf \"%.1f\", ($swap_mib > $peak_swap) ? $swap_mib : $peak_swap}")

        echo "  Run $i | Speed: ${speed} tok/s | BW: ${bw} GB/s | ITL: ${itl} ms | TTFT: ${ttft} ms | Power: ${power} W | Energy: ${energy} J/tok | Mem: ${mem} MiB (RSS: ${rss_mib}, CUDA: ${cuda_mib}, Swap: ${swap_mib})"

        sum_speed=$(awk "BEGIN {print $sum_speed + $raw_speed}")
        sum_bw=$(awk "BEGIN {print $sum_bw + $bw}")
        sum_itl=$(awk "BEGIN {print $sum_itl + $itl}")
        sum_ttft=$(awk "BEGIN {print $sum_ttft + $ttft}")
        sum_power=$(awk "BEGIN {print $sum_power + $power}")
        sum_energy=$(awk "BEGIN {print $sum_energy + $energy}")
        sum_mem=$(awk "BEGIN {print $sum_mem + $mem}")

        sleep 1
    done

    avg_speed=$(awk "BEGIN {avg = $sum_speed / $NUM_RUNS; printf (avg > 0 && avg < 10) ? \"%.4f\" : \"%.2f\", avg}")
    avg_bw=$(awk "BEGIN {printf \"%.2f\", $sum_bw / $NUM_RUNS}")
    avg_itl=$(awk "BEGIN {printf \"%.2f\", $sum_itl / $NUM_RUNS}")
    avg_ttft=$(awk "BEGIN {printf \"%.2f\", $sum_ttft / $NUM_RUNS}")
    avg_power=$(awk "BEGIN {printf \"%.2f\", $sum_power / $NUM_RUNS}")
    avg_energy=$(awk "BEGIN {printf \"%.4f\", $sum_energy / $NUM_RUNS}")
    avg_mem=$(awk "BEGIN {printf \"%.1f\", $sum_mem / $NUM_RUNS}")

    echo "===================================================================================================="
    echo "Summary ($model):"
    echo "  Speed:  $avg_speed tok/s"
    echo "  BW:     $avg_bw GB/s"
    echo "  ITL:    $avg_itl ms"
    echo "  TTFT:   $avg_ttft ms"
    echo "  Power:  $avg_power W"
    echo "  Energy: $avg_energy J/tok"
    echo "  Mem:    $avg_mem MiB (Peak RAM: $peak_mem MiB | Peak Swap: $peak_swap MiB)"
    echo "===================================================================================================="
done

rm -f /tmp/gpu_power.log /tmp/gpu_mem.log /tmp/rss_run.log /tmp/run_stderr.log /tmp/swap_run.log
