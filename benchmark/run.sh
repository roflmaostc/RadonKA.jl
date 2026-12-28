#!/usr/bin/env bash
# Installs and runs all benchmarks, see README.md
#
#   ./run.sh setup [julia] [cpu] [gpu] [leap] [tvam]     install the environments, by default julia and cpu
#   ./run.sh [cpu] [gpu] [full]                          run the benchmarks, by default cpu and gpu with small arrays
#
# Environment variables:
#   JULIA      command to start Julia, e.g. JULIA="julia +1.13"
#   THREADS    number of threads for Julia, by default half of the available ones (all of them with `full`)
#   MEMORY     maximum RAM of the benchmarks, by default 50%. They are stopped before the computer runs out of memory
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

read -ra JULIA <<< "${JULIA:-julia}"
ENVS="$PWD/.envs"
JL=("${JULIA[@]}" --startup-file=no --project="$PWD")

has() { local x=$1; shift; [[ " $* " == *" $x "* ]]; }

setup() {
    local mamba name
    if has julia "$@"; then
        "${JL[@]}" -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'
    fi
    for name in cpu tvam; do
        has $name "$@" || continue
        python3 -m venv "$ENVS/$name"
        "$ENVS/$name/bin/pip" install --quiet -r "environments/requirements-$name.txt"
    done
    for name in gpu leap; do
        has $name "$@" || continue
        mamba=${MAMBA_EXE:-$(type -P micromamba || type -P mamba || type -P conda)} || { echo "$name requires mamba or conda" >&2; exit 1; }
        # micromamba would ask
        local yes=(); [[ $mamba == *micromamba ]] && yes=(--yes)
        "$mamba" env create "${yes[@]}" -p "$ENVS/$name" -f "environments/$name.yml"
    done
}

# Low priority and limited memory, so the computer stays usable
limited() {
    if systemd-run --user --scope --quiet true 2> /dev/null; then
        systemd-run --user --scope --quiet -p MemoryMax="${MEMORY:-50%}" -p MemorySwapMax=0 nice -n 10 "$@"
    else
        nice -n 10 "$@"
    fi
}

# title, name of the environment or `julia`, script, arguments
run() {
    local title=$1 environment=$2; shift 2
    echo -e "\n## $title\n"
    if [[ $environment == julia ]]; then
        limited "${JL[@]}" -t "$THREADS" "$@" || echo "failed"
    elif [[ -x "$ENVS/$environment/bin/python" ]]; then
        limited "$ENVS/$environment/bin/python" -W ignore "$@" || echo "failed"
    else
        echo "Not installed, use \`./run.sh setup $environment\`"
    fi
}

if [[ ${1:-} == setup ]]; then
    shift
    [[ $# == 0 ]] && set -- julia cpu
    setup "$@"
    exit
fi

for argument in "$@"; do
    has "$argument" cpu gpu full || { sed -n '2,10s/^# \?//p' "${BASH_SOURCE[0]}"; exit 1; }
done
FULL=""; has full "$@" && FULL=full
has cpu "$@" || has gpu "$@" || set -- "$@" cpu gpu
if [[ -z ${THREADS:-} ]]; then
    THREADS=$(nproc)
    [[ -n $FULL ]] || THREADS=$(( (THREADS + 1) / 2 ))
fi
# an error instead of a full GPU
export JULIA_CUDA_HARD_MEMORY_LIMIT=${JULIA_CUDA_HARD_MEMORY_LIMIT:-60%}

mkdir -p results
OUTPUT="results/$(date +%Y-%m-%d_%H-%M-%S)${FULL:+_full}.md"
{
    echo "# RadonKA.jl benchmark, $(date +%Y-%m-%d), commit $(git rev-parse --short HEAD 2> /dev/null || echo unknown)"
    if has cpu "$@"; then
        run "CPU: RadonKA.jl, $THREADS threads" julia comparison.jl $FULL
        run "CPU: ASTRA, scikit-image, SciPy" cpu comparison.py cpu $FULL
        run "CPU: geometries" julia geometries.jl $FULL
        run "CPU: in-place and gradients" julia features.jl $FULL
    fi
    if has gpu "$@"; then
        if nvidia-smi > /dev/null 2>&1; then
            run "GPU: RadonKA.jl" julia comparison.jl cuda $FULL
            run "GPU: torch-radon, ASTRA, TIGRE" gpu comparison.py gpu $FULL
            run "GPU: LEAP" leap comparison.py leap $FULL
            run "GPU: geometries" julia geometries.jl cuda $FULL
            run "GPU: printing, Dr.TVAM" tvam printing.py $FULL
            run "GPU: printing, RadonKA.jl" julia printing.jl cuda $FULL
            run "GPU: in-place, gradients and memory" julia features.jl cuda $FULL
        elif [[ "$(rocminfo 2> /dev/null)" =~ Device\ Type:\ *GPU ]]; then
            # the other libraries require CUDA
            run "GPU: RadonKA.jl" julia comparison.jl amdgpu $FULL
            run "GPU: geometries" julia geometries.jl amdgpu $FULL
            run "GPU: printing, RadonKA.jl" julia printing.jl amdgpu $FULL
            run "GPU: in-place and gradients" julia features.jl amdgpu $FULL
        else
            echo -e "\nNo NVIDIA or AMD GPU found"
        fi
    fi
} | tee "$OUTPUT"
echo -e "\nSaved as benchmark/$OUTPUT"
