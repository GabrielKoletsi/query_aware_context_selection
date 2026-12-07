#!/bin/bash
# Presentation demo: the 4B served normally (left) and behind the selector (right), side by side in tmux.
#
#   bash scripts/demo.sh start     # 3 RTX 5000s: normal 4B :8000 | reader 4B :8001 | selector proxy :8100; waits until up
#   bash scripts/demo.sh status    # the three servers, and how many 128k chats a 4B's KV cache holds
#   bash scripts/demo.sh single [k]  # one user, one 128k chat history, the same question on both sides (k: which sample)
#   bash scripts/demo.sh batch     # 24 users, each with their own 128k history, one arriving every 0.5 s
#   bash scripts/demo.sh users     # 12 users x 3 questions in rounds (prefix cache on: it helps only while resident)
#   bash scripts/demo.sh cached    # one user, 5 questions on the same history, 15 s apart (the prefix cache's best case)
#   bash scripts/demo.sh ask [k]   # type your own questions about one 128k history (k); both answer side by side
#   bash scripts/demo.sh mixed [k] [n]  # ask, on history k with the evidence of n more dataset questions put in it
#   bash scripts/demo.sh sweep     # load sweep, both sides at once, no display (~30-45 min; run before the talk)
#   bash scripts/demo.sh table     # the sweep's table
#   bash scripts/demo.sh stop
#
# Every scene first empties both 4Bs' prefix caches, so it starts cold however often it is rerun. In a scene: the
# panes end with "press Enter"; Ctrl-b d leaves tmux, `tmux kill-session -t qkv` closes it.
cd "$(dirname "$0")/.." || exit 1
S=${S:-/project/gkoletsi/big}
PART=${PART:-bigTiger}
GPU=${GPU:-rtx_5000}
PY=.venv/bin/python
NODE_FILE=results/demo_node
JOB=qkv-demo

node() { cat $NODE_FILE 2>/dev/null; }

up() {  # 0 when all three servers answer
    local n; n=$(node); [ -n "$n" ] || return 1
    for p in 8000 8001 8100; do curl -s -m 3 "http://$n:$p/v1/models" > /dev/null || return 1; done
}

reset_caches() {
    local n code; n=$(node)
    for p in 8000 8001; do
        code=$(curl -s -m 10 -o /dev/null -w "%{http_code}" -X POST "http://$n:$p/reset_prefix_cache")
        [ "$code" = 200 ] || echo "warning: :$p prefix cache not reset (HTTP $code): restart with 'demo.sh stop; demo.sh start'"
    done
}

pair() {  # pair "<scene title>" <grid args shared by both sides...>
    local title=$1; shift
    local n; n=$(node)
    up || { echo "servers not up: bash scripts/demo.sh start"; exit 1; }
    [ "$NO_RESET" = 1 ] || reset_caches
    local left=("$PY" -m qkvsel.demo grid --url "http://$n:8000" "$@" --screen --title "Full context | $title")
    local right=("$PY" -m qkvsel.demo grid --url "http://$n:8100" --metrics "http://$n:8001" "$@" --screen
                 --title "Selector + reader | $title")
    local l r; printf -v l '%q ' "${left[@]}"; printf -v r '%q ' "${right[@]}"
    if ! command -v tmux > /dev/null; then
        echo "no tmux: run these in two terminals"; echo "$l"; echo "$r"; return
    fi
    tmux kill-session -t qkv 2> /dev/null
    tmux new-session -d -s qkv -x "$(tput cols)" -y "$(tput lines)" "cd $PWD; $l"
    tmux split-window -h -t qkv "cd $PWD; $r"
    tmux select-layout -t qkv even-horizontal
    tmux set -t qkv synchronize-panes on  # Enter at the end closes both
    if [ -n "$TMUX" ]; then tmux switch-client -t qkv; else tmux attach -t qkv; fi
}

case $1 in
start)
    if up; then echo "already up on $(node)"; exit 0; fi
    mkdir -p results
    cat > results/demo_servers.sh << EOF
#!/bin/bash
IFS=, read -ra G <<< "\$CUDA_VISIBLE_DEVICES"; hostname > $NODE_FILE
export HF_HOME=$PWD/.hf_cache HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_SERVER_DEV_MODE=1 \\
    VLLM_CACHE_ROOT=$S/cache/vllm TRITON_CACHE_DIR=$S/cache/triton PYTHONUNBUFFERED=1
V="$S/venv-vllm/bin/vllm serve Qwen/Qwen3.5-4B --max-model-len 140000 --gpu-memory-utilization 0.9 --host 0.0.0.0"
CUDA_VISIBLE_DEVICES=\${G[0]} \$V --port 8000 > results/demo_full.log 2>&1 &
CUDA_VISIBLE_DEVICES=\${G[1]} \$V --port 8001 > results/demo_reader.log 2>&1 &
CUDA_VISIBLE_DEVICES=\${G[2]} $PY -m qkvsel.demo proxy --upstream http://localhost:8001 \\
    --scorer rrevb2=enc:results/encoders/rrevb2 --port 8100 > results/demo_proxy.log 2>&1 &
wait
EOF
    rm -f $NODE_FILE
    sbatch -J $JOB -p "$PART" --gres=gpu:$GPU:3 --cpus-per-task=24 --mem=128G --time=${TIME:-12:00:00} \
        --output=results/demo_%j.out results/demo_servers.sh || exit 1
    echo -n "waiting for the servers (loading takes 2-4 min once the job runs)"
    for _ in $(seq 120); do up && { echo; echo "up on $(node)"; exit 0; }; echo -n .; sleep 10; done
    echo; echo "not up after 20 min: squeue -u \$USER -n $JOB; tail results/demo_*.log"; exit 1 ;;
status)
    n=$(node); echo "node: ${n:-none}"
    for p in 8000 8001 8100; do
        echo -n ":$p "; curl -s -m 3 "http://$n:$p/v1/models" > /dev/null && echo up || echo down
    done
    grep -h "Maximum concurrency" results/demo_full.log 2> /dev/null | tail -1 | sed 's/^.*\] /normal 4B: /' ;;
stop)
    scancel -u "$USER" -n $JOB; tmux kill-session -t qkv 2> /dev/null; rm -f $NODE_FILE ;;
single)
    pair "one user, 128k history" --data data/lme/lme_ssu_131072.jsonl --skip "${2:-5}" --n 1 --max_tokens 150 \
        --lines 8 ;;
batch)
    pair "24 users, own 128k histories" --data 'data/lme/lme_*_131072.jsonl' --skip 300 --n 24 --every 0.5 \
        --max_tokens 100 ;;
users)
    pair "12 users x 3 questions" --data 'data/lme/lme_*_131072.jsonl' --skip 100 --n 12 \
        --followups "What have I told you about my job?" "What hobbies have I mentioned?" --every 1 \
        --max_tokens 80 --lines 2 ;;
cached)
    $PY -c "
import json; from qkvsel.scorers import question_text
s = [json.loads(l) for l in open('data/lme/lme_ssu_131072.jsonl')][20]
open('results/demo_doc.txt', 'w').write(s['context']); open('results/demo_q.txt', 'w').write(question_text(s))"
    pair "one history, 5 questions (prefix cache)" --doc results/demo_doc.txt \
        --question "$(cat results/demo_q.txt)" "What have I told you about my job?" \
        "Which places have I traveled to or planned to visit?" "What hobbies have I mentioned?" \
        "What have I bought recently?" --n 5 --every 15 --max_tokens 100 --lines 3 ;;
ask)  # one terminal, no tmux; the full side reads each history once and answers from its prefix cache
    up || { echo "servers not up: bash scripts/demo.sh start"; exit 1; }
    n=$(node)
    $PY -m qkvsel.demo ask --full "http://$n:8000" --sel "http://$n:8100" --sel_reader "http://$n:8001" \
        --data "${DATA:-data/lme/lme_ssu_131072.jsonl}" --skip "${2:-5}" --max_tokens "${MAXTOK:-300}" ;;
mixed)  # one 128k history that answers 1 + n dataset questions (listed with their answers; type a number to ask one)
    up || { echo "servers not up: bash scripts/demo.sh start"; exit 1; }
    n=$(node)
    $PY -m qkvsel.demo mix --k "${2:-5}" --n "${3:-12}" --out results/demo_mix.jsonl > /dev/null || exit 1
    $PY -m qkvsel.demo ask --full "http://$n:8000" --sel "http://$n:8100" --sel_reader "http://$n:8001" \
        --data results/demo_mix.jsonl --max_tokens "${MAXTOK:-300}" ;;
sweep)
    up || { echo "servers not up: bash scripts/demo.sh start"; exit 1; }
    n=$(node); k=0
    for g in 20 10 6 4 3 2; do  # mean gap between arrivals (s): 3 to 30 chats per minute
        reset_caches
        echo "$(date +%T) $((60 / g)) chats/min"
        $PY -m qkvsel.demo grid --url "http://$n:8000" --data 'data/lme/lme_*_131072.jsonl' --skip $((200 + 15 * k)) \
            --n 15 --followups "What have I told you about my job?" --every $g --poisson --seed $k --max_tokens 80 \
            --plain --out results/sweep_full_$g.json > /dev/null &
        $PY -m qkvsel.demo grid --url "http://$n:8100" --metrics "http://$n:8001" --data 'data/lme/lme_*_131072.jsonl' \
            --skip $((200 + 15 * k)) --n 15 --followups "What have I told you about my job?" --every $g --poisson \
            --seed $k --max_tokens 80 --plain --out results/sweep_sel_$g.json > /dev/null &
        wait; k=$((k + 1))
    done
    "$0" table ;;
table)
    $PY -c "
import json, os
print(f\"{'':22}{'chats/min':>10}{'first token: median':>21}{'p90':>8}{'max':>8}{'all done (s)':>14}\")
for side, name in (('full', 'full context'), ('sel', 'selector + reader')):
    for g in (20, 10, 6, 4, 3, 2):
        p = f'results/sweep_{side}_{g}.json'
        if os.path.exists(p):
            s = json.load(open(p))['summary']
            print(f\"{name:22}{s['arrivals_per_min']:>10}{s['ttft_s_median']:>21}{s['ttft_s_p90']:>8}{s['ttft_s_max']:>8}\"
                  f\"{s['wall_s']:>14}\")
    print()" ;;
*)
    sed -n '2,17p' "$0" | sed 's/^# \{0,1\}//' ;;
esac
