#!/bin/bash
# One training run of the official Koopman code (Huang et al.), extended with controls.
# usage: run_one.sh DATASET MODEL OPT MODE VERSION SEED
#   DATASET  mnist | cifar10
#   MODEL    mnist: mnist_mlp (FCN-dropout) | fcnet (FCN);  cifar10: fcn (ConvNet) | alexnet_cifar
#   OPT      adam | adamw
#   MODE     plain   : the optimiser alone for the whole budget, constant lr (the paper's baseline)
#            koopman : official per-neuron operators
#            shared  : symmetry-aware shared operators (one per layer chunk, pooled over output units)
#            lrdrop  : same schedule as the Koopman run but the jump is never applied (control)
#   VERSION  paper : jump substitutes predicted weights AND Adam states, lr unchanged (paper version, per authors)
#            old   : jump substitutes weights only, fresh optimiser at 0.25 x lr (public demo code)
#   SEED     integer
set -e
D=$1; M=$2; O=$3; MODE=$4; V=$5; S=$6
WD=0.0; [ "$O" = "adamw" ] && WD=0.01
if [ "$V" = "paper" ]; then RESTORE=1; CLR=1e-3; else RESTORE=0; CLR=2.5e-4; fi
if [ "$D" = "mnist" ]; then
  ARGS="--batch-size 64 --max-epochs 22 --record-stride 8 --t-pred 100 --evaluation-stride 10"; RIDGE=1e-4; EP=22
else
  STRIDE=2; [ "$M" = "alexnet_cifar" ] && STRIDE=4
  ARGS="--batch-size 128 --max-epochs 40 --record-stride $STRIDE --t-pred 50 --evaluation-stride 5"; RIDGE=1e-3; EP=40
  # AlexNet's two 4096-wide FC layers make per-neuron operators infeasible in memory; record the conv layers only
  [ "$M" = "alexnet_cifar" ] && ARGS="$ARGS --koopman-record-layers layer0,layer1,layer2,layer3,layer4"
fi
EXTRA=""; [ "$MODE" = "plain" ] && EXTRA="--warmup-epochs $EP --warmup-start-record-epoch $EP"
OUT=${RUNS:-runs}/${D}_${M}_${O}_${MODE}_${V}_s${S}
mkdir -p $OUT
KOOP_NOSAFEGUARD=${KOOP_NOSAFEGUARD:-0} KOOP_MODE=$MODE KOOP_RESTORE=$RESTORE KOOP_SEED=$S KOOP_RIDGE=$RIDGE KOOP_BLOCK=${KOOP_BLOCK:-32} KOOP_WORKERS=${KOOP_WORKERS:-4} \
python -m src.train --dataset $D --model $M --optimizer $O --initial-lr 1e-3 --continue-lr $CLR --weight-decay $WD \
  $ARGS --output-dir $OUT $EXTRA > $OUT/log.txt 2>&1
echo "done $OUT"
