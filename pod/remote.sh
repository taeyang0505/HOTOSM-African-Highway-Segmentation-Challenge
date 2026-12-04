#!/usr/bin/env bash
# Run the usual commands on the pod from this Mac (one ssh call each).
#
#   export POD_HOST=203.0.113.7 POD_PORT=40123 [POD_KEY=~/.ssh/id_ed25519]
#   bash pod/remote.sh setup                         # pod/setup.sh: packages, machine report, self-check
#   bash pod/remote.sh dry pod/wave1.yaml            # print every command the queue would run
#   bash pod/remote.sh start pod/wave1.yaml [queue options, e.g. --per-gpu 2 --skip-dups]
#   bash pod/remote.sh status                        # running / pending / done, GPU load, results table
#   bash pod/remote.sh tail [N]                      # last N lines of the queue's own log (default 40)
#   bash pod/remote.sh log w1_base_f0 [N]            # last N lines of one job's console log
#   bash pod/remote.sh skip NAME [NAME ...]          # drop pending jobs while the queue runs
#   bash pod/remote.sh stop                          # stop the queue and its running steps (finished steps are kept)
#   bash pod/remote.sh run 'any command'             # in /workspace/hotosm/code
#
# The queue is started detached (nohup + setsid), so it keeps running when this connection closes.
set -euo pipefail

: "${POD_HOST:?set POD_HOST}"
: "${POD_PORT:?set POD_PORT}"
POD_KEY="${POD_KEY:-$HOME/.ssh/id_ed25519}"
POD_ROOT="${POD_ROOT:-/workspace/hotosm}"
case "$POD_HOST" in *@*) TARGET="$POD_HOST" ;; *) TARGET="root@$POD_HOST" ;; esac
SSH_OPTS="-p $POD_PORT -i $POD_KEY -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30"
remote() { ssh $SSH_OPTS "$TARGET" "$@"; }
PRE="cd '$POD_ROOT/code' && PY=\$(command -v python3 || command -v python) && export POD_ROOT='$POD_ROOT'"

quote_args() {            # shell-quote the remaining arguments for the remote side
  local out="" a
  for a in "$@"; do out="$out $(printf '%q' "$a")"; done
  echo "$out"
}

CMD="${1:-status}"
[ $# -gt 0 ] && shift
case "$CMD" in
  setup)
    remote "$PRE && bash pod/setup.sh$(quote_args "$@")" ;;
  dry)
    remote "$PRE && \$PY pod/queue.py$(quote_args "$@") --dry-run" ;;
  start)
    [ $# -ge 1 ] || { echo "usage: bash pod/remote.sh start JOBFILE [queue options]"; exit 2; }
    remote "$PRE && mkdir -p '$POD_ROOT/runs' && (setsid nohup \$PY pod/queue.py$(quote_args "$@") >> '$POD_ROOT/runs/queue.log' 2>&1 < /dev/null &) && sleep 3 && tail -n 8 '$POD_ROOT/runs/queue.log'" ;;
  status)
    remote "$PRE && \$PY pod/queue.py --status; echo; nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null; echo; tail -n 6 '$POD_ROOT/runs/queue.log' 2>/dev/null" ;;
  tail)
    remote "tail -n ${1:-40} '$POD_ROOT/runs/queue.log'" ;;
  log)
    [ $# -ge 1 ] || { echo "usage: bash pod/remote.sh log RUN_FOLDER [N]"; exit 2; }
    remote "tail -n ${2:-40} '$POD_ROOT/runs/$1/console.log'" ;;
  skip)
    [ $# -ge 1 ] || { echo "usage: bash pod/remote.sh skip NAME [NAME ...]"; exit 2; }
    remote "printf '%s\n'$(quote_args "$@") >> '$POD_ROOT/runs/pod_skip.txt' && cat '$POD_ROOT/runs/pod_skip.txt'" ;;
  stop)
    remote "if [ -f '$POD_ROOT/runs/.pod_queue.lock' ]; then kill -TERM \$(cat '$POD_ROOT/runs/.pod_queue.lock') && echo 'stop sent'; else echo 'no queue is running'; fi" ;;
  run)
    remote "$PRE && $*" ;;
  *)
    echo "unknown command: $CMD (setup | dry | start | status | tail | log | skip | stop | run)"; exit 2 ;;
esac
