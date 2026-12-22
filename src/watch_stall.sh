#!/bin/bash
# exits with a message if a running job's log stops growing for 12 min, shows an error, or the job ends. usage: watch_stall.sh JOB:LOG ...
cd /scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08
while true; do for x in "$@"; do j=${x%%:*}; l=${x#*:}; st=$(squeue -j $j -h -o %T 2>/dev/null)
 [ "$st" = RUNNING ] || { echo "$(date) job $j state '$st'"; tail -3 $l | cut -c1-300; exit; }
 grep -H "Traceback\|SKIP nonfinite\|out of memory" $l | tail -2 | grep . && { tail -5 $l | cut -c1-300; exit; }
 a=$(( $(date +%s) - $(stat -c %Y $l) )); [ $a -gt 720 ] && { echo "$(date) $l quiet for $a s"; tail -3 $l | cut -c1-300; exit; }
done; sleep 60; done
