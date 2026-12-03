#!/bin/bash
# Stress test of the trained flocking policies (results/flocking/<native|robustness>/agents/<no_wind|wind>/)
# under other wind, gusts and numbers of agents. Output: results/flocking/stresstest/seed_<N>/*.json
# Usage: bash stresstest.sh <config file>

SEEDS=(30 31 32 33 34)
MODES=(rho none)
N_AGENTS=(3 4 5 6)
WIND_TRAINED=(False)
WIND_STRENGTH=(0 0.17 0.19 0.22 0.25)
WIND_GUSTS=(0.17 0.19 0.22 0.25)   # removed 0 so (0, 0) isn't run twice
TAU_FLOCKING=(0 1)

if [ -z "$1" ]; then
    echo "Error: No config file specified."
    echo "Usage: ./stresstest.sh <config_name_without_yaml>"
    return 1 2>/dev/null || exit 1
fi

CONFIG_PATH="${1%.yaml}.yaml"
mkdir -p "local_logs"

run_one() {
    local mode="$1"
    local n_agents="$2"
    local seed="$3"
    local wind_trained="$4"
    local wind_strength="$5"
    local wind_gusts="$6"
    local tau_flocking="$7"

    local name="${mode}_trained_${wind_trained}_tau_${tau_flocking}_n_${n_agents}_w_${wind_strength}_g_${wind_gusts}_seed_${seed}"
    local log="local_logs/${name}.log"

    echo "[$(date +%H:%M:%S)] START $name -> $log"
    uv run -m src.experiments.experiment \
        --exp "$CONFIG_PATH" \
        --train False \
        --mode "$mode" \
        --n_agents "$n_agents" \
        --seed "$seed" \
        --wind_trained "$wind_trained" \
        --wind_strength "$wind_strength" \
        --tau_flock "$tau_flocking" \
        --wind_gust_strength "$wind_gusts" 2>&1 | tee "$log"
}

TOTAL=$(( ${#SEEDS[@]} * ${#MODES[@]} * ${#N_AGENTS[@]} * ${#WIND_TRAINED[@]} * ${#TAU_FLOCKING[@]} * (${#WIND_STRENGTH[@]} + ${#WIND_GUSTS[@]}) ))
echo "Total test runs to execute: $TOTAL"

for mode in "${MODES[@]}"; do
    for n in "${N_AGENTS[@]}"; do
        for seed in "${SEEDS[@]}"; do
            for trained in "${WIND_TRAINED[@]}"; do
                for tau in "${TAU_FLOCKING[@]}"; do
                    for wind_strength in "${WIND_STRENGTH[@]}"; do
                        run_one "$mode" "$n" "$seed" "$trained" "$wind_strength" 0 "$tau"
                    done
                    for wind_gust in "${WIND_GUSTS[@]}"; do
                        run_one "$mode" "$n" "$seed" "$trained" 0 "$wind_gust" "$tau"
                    done
                done
            done
        done
    done
done
