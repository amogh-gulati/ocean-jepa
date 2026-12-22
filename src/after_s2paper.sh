cd /scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08; L=logs/v2s-S2PAPER-$1.out
while ! grep -q "SHORT PAPER DONE" $L 2>/dev/null; do grep -A0 "Traceback" $L 2>/dev/null && { tail -4 $L; exit 1; }; st=$(sacct -j $1 -X -n -P -o state); [[ $st =~ RUNNING|PENDING|REQUEUED ]] || { echo "job $st"; tail -4 $L; exit 1; }; sleep 30; done
find results/samudra2_paper_ckpt -maxdepth 3 -name "*.csv" | head
