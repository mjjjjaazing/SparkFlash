#!/usr/bin/env bash
# Four trusted hosts with Bash, timeout, Docker, NVIDIA runtime and an existing
# local CUDA/libibverbs image. Run --dry-run to inspect example commands offline.
# HOSTS is an ordered CSV of SSH aliases. RING_PEERS is a matching host:port CSV
# for TCP control. Adapt VERBS and nodes-ring4.local.json to your RoCEv2 links.
# MODEL_DIR contains pack_manifest.json, tokenizer.json and rank{0..3}.ds41.
# DS41_RUN_DIR contains ds41-serve, libds41_fast.so and nodes-ring4.local.json.
# Use the same absolute paths on all hosts. Set GLP_PATH only to enable steering.
# --env and --arg are repeatable. Keep secrets out of command lines and dry runs.
# The HTTP listener is loopback-only. Restrict peer ports to your trusted fabric.
set -euo pipefail
umask 077

HOSTS=${HOSTS:-rank0,rank1,rank2,rank3}
RING_PEERS=${RING_PEERS:-192.0.2.10:29610,192.0.2.11:29610,192.0.2.12:29610,192.0.2.13:29610}
MODEL_DIR=${MODEL_DIR:-/srv/ds41/pack}
DS41_RUN_DIR=${DS41_RUN_DIR:-/srv/ds41/run}
GLP_PATH=${GLP_PATH:-}
API_KEY_FILE=${API_KEY_FILE:-}
ARM=${ARM:-lossless}
DOCKER_IMAGE=${DOCKER_IMAGE:-ds41-runtime:example}
PORT=${PORT:-8199}
CONTAINER_NAME=${CONTAINER_NAME:-sparkflash}
VERBS=${VERBS:-rocep1s0f0:3,roceP2p1s0f0:3}
CPUSET_CPUS=${CPUSET_CPUS:-}
replace=0
dry=0
extra_env=()
extra_args=()
die() { printf '%s\n' "$1" >&2; exit 2; }
while (( $# )); do
    case "$1" in
        --help|-h)
            cat <<'HELP'
Usage: launch_ds41.example.sh [--dry-run] [--replace-existing]
  [--arm lossless|turbo] [--hosts CSV] [--ring-peers CSV] [--model-dir PATH]
  [--run-dir PATH] [--glp-path FILE] [--api-key-file FILE] [--docker-image IMAGE]
  [--port PORT] [--container-name NAME] [--verbs CSV] [--cpuset-cpus SET]
  [--env NAME=VALUE]... [--arg ARG]...
--replace-existing force-removes only the exact configured container on each host.
--arm lossless (default) enables the shared v9 flags plus the 0-ULP Lossless set;
--arm turbo adds the OEA Turbo, BF16 RS and Turbo prefill flags instead.
HELP
            exit 0 ;;
        --replace-existing) replace=1; shift; continue ;;
        --dry-run) dry=1; shift; continue ;;
    esac
    (( $# >= 2 )) || die "Expected option and value"
    case "$1" in
        --arm) ARM=$2 ;;
        --hosts) HOSTS=$2 ;;
        --ring-peers) RING_PEERS=$2 ;;
        --model-dir) MODEL_DIR=$2 ;;
        --run-dir|--ds41-run-dir) DS41_RUN_DIR=$2 ;;
        --glp-path) GLP_PATH=$2 ;;
        --api-key-file) API_KEY_FILE=$2 ;;
        --docker-image) DOCKER_IMAGE=$2 ;;
        --port) PORT=$2 ;;
        --container-name) CONTAINER_NAME=$2 ;;
        --verbs) VERBS=$2 ;;
        --cpuset-cpus) CPUSET_CPUS=$2 ;;
        --env|-e) [[ $2 =~ ^[A-Za-z_][A-Za-z0-9_]*= ]] || die 'Expected NAME=VALUE'
            extra_env+=(-e "$2") ;;
        --arg) extra_args+=("$2") ;;
        *) die "Unknown option: $1" ;;
    esac
    shift 2
done

valid_port() { [[ $1 =~ ^[1-9][0-9]{0,4}$ ]] && (( $1 <= 65535 )); }
valid_port "$PORT" || die 'Invalid HTTP port'
[[ $CONTAINER_NAME =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]+$ ]] || die 'Invalid container name'
[[ $DOCKER_IMAGE =~ ^[a-zA-Z0-9][a-zA-Z0-9_./:@-]*$ ]] || die 'Invalid image'
[[ -z $CPUSET_CPUS || $CPUSET_CPUS =~ ^[0-9,-]+$ ]] || die 'Invalid CPU set'
[[ $ARM == lossless || $ARM == turbo ]] || die 'ARM must be lossless or turbo'
for path in "$MODEL_DIR" "$DS41_RUN_DIR" "${GLP_PATH:-/unused}" "${API_KEY_FILE:-/unused}"; do
    [[ $path == /* && $path != / && $path != *[,\"]* && $path != *$'\n'* ]] || die 'Invalid mount path'
done
[[ $HOSTS$RING_PEERS != *$'\n'* && $HOSTS != *, && $RING_PEERS != *, ]] || die 'Invalid CSV'
IFS=, read -r -a hosts <<< "$HOSTS"
IFS=, read -r -a peers <<< "$RING_PEERS"
(( ${#hosts[@]} == 4 && ${#peers[@]} == 4 )) || die 'Expected four hosts and four peers'
for r in 0 1 2 3; do
    [[ ${hosts[r]} =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.@-]*$ ]] || die 'Invalid SSH alias'
    [[ ${peers[r]} =~ ^[a-zA-Z0-9][a-zA-Z0-9.-]*:[0-9]+$ ]] && valid_port "${peers[r]##*:}" || die 'Invalid peer'
    for ((i=0; i<r; i++)); do
        [[ ${hosts[i]} != "${hosts[r]}" && ${peers[i]} != "${peers[r]}" ]] || die 'Duplicate host or peer'
    done
done
if (( !dry )); then
    [[ $RING_PEERS != *192.0.2.* && $DOCKER_IMAGE != ds41-runtime:example ]] || die 'Configure RING_PEERS and DOCKER_IMAGE or use --dry-run'
    command -v timeout >/dev/null || die 'GNU timeout required'
fi

# Feed Bash over stdin so the SSH login shell sees only a fixed command.
# Each value crosses the shell boundary exactly once as a quoted Bash word.
remote() {
    local host=$1
    shift
    if (( dry )); then
        printf '# %s\n' "$host"
        cat
    else
        timeout 55 ssh -o BatchMode=yes -o ConnectTimeout=5 -- "$host" 'timeout 45 bash -seuo pipefail'
    fi
}
emit() { printf '%q ' "$@"; printf '\n'; }

launch() {
    local r=$1
    # Host networking exposes the RoCE interfaces and peer addresses directly.
    # Host IPC shares the host's shared-memory namespace for local CUDA IPC.
    # --gpus all exposes the GPU. Verbs uses /dev/infiniband and pinned memory
    # for RoCEv2. /dev/cpu_dma_latency lets the server hold a low C-state latency
    # target while it runs. These flags reduce isolation. Use only a trusted image.
    local cmd=(docker run -d --pull=never --name "$CONTAINER_NAME"
        --net=host --ipc=host --gpus all --device=/dev/infiniband
        --device=/dev/cpu_dma_latency:/dev/cpu_dma_latency
        --cap-add=IPC_LOCK --ulimit memlock=-1:-1
        --mount "type=bind,src=$DS41_RUN_DIR,dst=/ds41run,readonly"
        --mount "type=bind,src=$MODEL_DIR,dst=/pack,readonly"
        --entrypoint /ds41run/ds41-serve
        -e LD_LIBRARY_PATH=/ds41run:/usr/local/cuda/lib64:/usr/local/nvidia/lib64
        -e "DS41_RANK=$r" -e DS41_WORLD_SIZE=4 -e "DS41_PEERS=$RING_PEERS" -e "DS41_VERBS=$VERBS"
        -e DS41_PACK_DIR=/pack -e DS41_PACK_MANIFEST=/pack/pack_manifest.json
        -e DS41_TOKENIZER=/pack/tokenizer.json -e DS41_SPARKNET_MAP=/ds41run/nodes-ring4.local.json
        -e DS41_MAX_SLOTS=64 -e DS41_KV_TOKENS=16777216 -e DS41_MAX_MODEL_LEN=1048576
        -e DS41_MIN_FREE_MIB=3072 -e DS41_ENGRAM_CACHE_MIB=10240
        -e DS41_ENGRAM_SAFETY_FLOOR_MIB=4096 -e DS41_KV_PACKED_ONLY=1
        -e DS41_SPEC_K=5 -e DS41_PREFIX_PARK=1 -e DS41_DRIVER_BURST_CAP_US=12000
        -e DS41_BATCH_INVARIANT_EXACT=1 -e DS41_HOST_WFET=1 -e DS41_PF_SCRATCH=1
        # v0.9.0 0-ULP decode, prefill and scheduling levers.
        -e DS41_C1_MOE_PDL_REDASYNC=1 -e DS41_DSPARK_MOE_M3_PDL=1
        -e DS41_KV_WRITE_SIDE_STREAM=1 -e DS41_MHC_SHARDED=1
        -e DS41_PREFILL_PAIRED_32K_W1W3=1 -e DS41_P38A_WAIT_PDL=1
        -e DS41_C1_C2T_CALIB=1 -e DS41_C1_TREE_MAX_FORKS=4
        -e DS41_C1_GREEDY_FLOOR_MS=26.5 -e DS41_C1_GREEDY_SLOPE_MS=2.15
        # v8/v8.1/v9 0-ULP certified kernels and scheduling, shared by both arms.
        -e DS41_V7_M256_CLIFF_FIX=1 -e DS41_PREFILL_GLP_FUSED_FOLD=1
        -e DS41_PREFILL_BALANCED_CHUNKS=1
        -e DS41_COPY_MAX=63 -e DS41_ENGRAM_DRAFT_PREFETCH_L14=1
        -e DS41_V8_MHC_N24=2 -e DS41_V8_FLASH_SLICE=64 -e DS41_V8_ROUTER_WIDE=1
        -e DS41_V8_INT8_HEAD_WREUSE=1 -e DS41_V8_F2B_CERT_HEAD=1 -e DS41_SHARD_QKV_MAX_M=128
        -e DS41_V8_WOB_T128=1 -e DS41_V8_WOB_T128_MIN_M=65 -e DS41_V8_QB_T128=1 -e DS41_V8_QB_T128_MIN_M=65
        -e DS41_V8_WOA_T128=1 -e DS41_V8_W1W3_CONC=1 -e DS41_V8_RSQRT_CERT_MASK=0x3
        -e DS41_V8_WIDE_COPY_T1=1 -e DS41_V8_AR_M256=0x3 -e DS41_V8_AR_M256_MIN_M=64
        -e DS41_V8_DSPARK_TURBO_MASK=0x3 -e DS41_V8_DSPARK_FAST_MASK=0x3
        -e DS41_V81_L2PF_C1=0x2 -e DS41_V81_DSPARK_C1=0x3 -e DS41_V81_WOB_WAVE_ORDER=1
        -e SPARKNET_ROCE_PROXY_CPU=fast -e SPARKNET_ROCE_QP_TIMEOUT=10
        -e SPARKNET_ROCE_TRAFFIC_CLASS=106 -e DS41_RDMA_TRAFFIC_CLASS=106 -e SPARKNET_ROCE_HOST_WAKE=0)
    if [[ $ARM == turbo ]]; then
        cmd+=(-e DS41_W2_DECOUPLED_TX=0
            -e DS41_OEA_CAP_PROFILE=reg_u52 -e DS41_OEA_VMODE=3 -e DS41_OEA_K0=2
            -e DS41_OEA_ALPHA=0.40 -e DS41_OEA_SURV_BETA=0.0 -e DS41_TURBO_BF16_RS=1
            -e DS41_DRAFT_OEA_CAP=32 -e DS41_TURBO_CONCAVE=46,0.90,64,0.28,128,0.28,256
            -e DS41_OEA_U_MIN=x0.35 -e DS41_OEA_U_MAX=x1.35
            -e DS41_OEA_TAU_MASS=0.8602,0.6919,0.7914,0.7975,0.8631,0.8548,0.8675,0.8443,0.8494,0.8761,0.9259,0.8342,0.8468,0.8444,0.6447,0.6713,0.7592,0.7600,0.8203,0.8544,0.7904,0.7679,0.8242,0.7803,0.8726,0.9380,0.9397,0.8613,0.8726,0.8393,0.8926,0.9390,0.8817,0.8149,0.7962,0.7942,0.8998,0.9211,0.9500,0.9460
            -e DS41_V8_M256_MASK=0x09 -e DS41_V8_W2_SUPER=2 -e DS41_V8_W2_SUPER_PF=0
            -e DS41_V8_W2_SUPER_MIN_M=160 -e DS41_V8_MIDM_CLIFFS_MASK=0x7 -e DS41_V8_MIDM_GATE_PF_MAX_M=63
            -e DS41_TURBO_PREFILL=1 -e DS41_V8_PREFILL_V2_MASK=0x3)
    else
        # Lossless: 0-ULP on every token. No OEA, no BF16 RS, no Turbo prefill.
        cmd+=(-e DS41_W2_DECOUPLED_TX=2
            -e DS41_V8_M256_MASK=0x01 -e DS41_V8_MIDM_CLIFFS_MASK=0x4
            -e DS41_V8_MIDM_GATE_PF_MAX_M=63 -e DS41_V8_PREFILL_V2_MASK=0x2
            -e DS41_TURBO_CONCAVE=48,1.50,48,1.05,64,0.75,128,0.55,256 -e DS41_TURBO_MAX_ROWS=128)
    fi
    local args=(--lib /ds41run/libds41_fast.so --rank "$r" --world-size 4
        --pack "/pack/rank$r.ds41" --max-slots 64 --peers "$RING_PEERS" --verbs "$VERBS")
    if [[ -n $CPUSET_CPUS ]]; then cmd+=(--cpuset-cpus "$CPUSET_CPUS"); fi
    if [[ -n $GLP_PATH ]]; then
        cmd+=(--mount "type=bind,src=$GLP_PATH,dst=/glp/vector.gguf,readonly")
        args+=(--glp /glp/vector.gguf --glp-alpha 0.65)
    fi
    if (( r == 0 )); then
        args+=(--tokenizer /pack/tokenizer.json --bind "127.0.0.1:$PORT")
        if [[ -n $API_KEY_FILE ]]; then
            cmd+=(--mount "type=bind,src=$API_KEY_FILE,dst=/run/secrets/ds41_api_key,readonly")
            args+=(--api-key-file /run/secrets/ds41_api_key)
        fi
    else args+=(--worker); fi
    {
        if (( replace )); then
            printf 'name=%q\n' "$CONTAINER_NAME"
            cat <<'REMOTE'
id=$(docker container ls -a --no-trunc --format '{{.ID}} {{.Names}}' | awk -v n="$name" '"x" $2 == "x" n {print $1}')
if [[ -n $id ]]; then docker container rm -f -- "$id"; fi
REMOTE
        fi
        emit "${cmd[@]}" ${extra_env[@]+"${extra_env[@]}"} "$DOCKER_IMAGE" "${args[@]}" ${extra_args[@]+"${extra_args[@]}"}
    } | remote "${hosts[r]}"
}

pids=()
for r in 0 1 2 3; do
    if (( dry )); then launch "$r"
    else launch "$r" & pids+=("$!"); fi
done
if (( dry )); then exit 0; fi
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
(( !failed )) || die 'Launch failed. Check all ranks for partially started containers.'
printf 'Containers started. Check http://127.0.0.1:%s/health on rank 0 for readiness.\n' "$PORT"
