#!/bin/bash
# reports when the VJ2R3 continuations have resumed and logged an epoch, or when something goes wrong
cd /scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08
while [ -n "$(squeue -j 26858347 -h -o %T 2>/dev/null)" ]; do grep -q "TRAIN END" logs/v2s-VJ2R3-s1[56]-in26858347.out && { echo "VJ2R3 ended early"; exit; }; sleep 60; done
echo "26858347 ended $(date)"
for i in $(seq 1 240); do a=$(grep -hc "^EPOCH" logs/v2s-VJ2R3-s15-26885360.out 2>/dev/null || echo 0); b=$(grep -hc "^EPOCH" logs/v2s-VJ2R3-s16-26885361.out 2>/dev/null || echo 0); [ "${a:-0}" -ge 1 ] && [ "${b:-0}" -ge 1 ] && { echo "BOTH RESUMED"; break; }; grep -q "Traceback\|OutOfMemory" logs/v2s-VJ2R3-s15-26885360.out logs/v2s-VJ2R3-s16-26885361.out 2>/dev/null && { echo "CONTINUATION ERROR"; break; }; sleep 60; done
date; squeue -u $USER -o "%i %j %T %R" | grep v2s; tail -qn 2 logs/v2s-VJ2R3-s1?-2688536?.out | cut -c1-250
