#!/bin/bash
# run inside an existing allocation: vj2r3_in_job.sh NAME GPUS   (resumes from last.pt when it exists)
C=/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08; cd $C/scripts; N=$1; export CUDA_VISIBLE_DEVICES=$2 OMP_NUM_THREADS=1 NCCL_P2P_DISABLE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True JEPA_WORKERS=1 PYTHONUNBUFFERED=1
R=; [ -f $C/results/$N/last.pt ] && R=--resume; hostname; date
/scratch/ag11542/ocean/replay_buffer/Samudra/.venv/bin/torchrun --standalone --nproc_per_node=2 train.py --config $C/configs/$N.json $R; echo "TRAIN END $N $? $(date)"
