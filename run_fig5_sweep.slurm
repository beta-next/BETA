#!/bin/bash
#SBATCH --job-name=beta_fig5
#SBATCH --output=fig5_logs/slurm_%j.log
#SBATCH --error=fig5_logs/slurm_%j.err
#SBATCH --partition=a30
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00

set -e
export WANDB_MODE=disabled
source /work/axl220095/envs/beta_env/bin/activate
cd /work/axl220095/BETA
mkdir -p fig5_logs

COMMON_ARGS="--corruption rendition --data_rendition /work/axl220095/datasets/imagenet-r --model vitb16 --local_helper vits16 --bvr_lr 0.01 --norm_lr 0.00002 --batch_size 64 --seed 2020"

run_exp() {
    local tag=$1
    shift
    local logfile="fig5_logs/${tag}.txt"
    if [ -f "$logfile" ] && grep -q "Mean acc:" "$logfile"; then
        echo "Skipping $tag (already done)"
        return
    fi
    echo "=== Running $tag ==="
    python main.py $COMMON_ARGS "$@" > "$logfile" 2>&1
}

# 1. Horizontal reference lines (Source, TENT, LAME)
run_exp "base_source" --algorithm no_adapt
run_exp "base_tent"   --algorithm tent
run_exp "base_lame"   --algorithm lame

# 2. Shared default configuration (alpha=0.40, kl_weight=50, margin_e0=0.9, pad_size=16)
run_exp "beta_default" --algorithm beta --alpha 0.40 --kl_weight 50 --margin_e0 0.9 --pad_size 16

# 3. (a) Fusion Weight alpha sweep
for a in 0.20 0.25 0.30 0.35 0.45 0.50; do
    run_exp "a_alpha_${a}" --algorithm beta --alpha $a --kl_weight 50 --margin_e0 0.9 --pad_size 16
done

# 4. (b) KL Reg. Weight lambda sweep
for kl in 0 5 10 20 30 100; do
    run_exp "b_kl_${kl}" --algorithm beta --alpha 0.40 --kl_weight $kl --margin_e0 0.9 --pad_size 16
done

# 5. (c) Entropy Margin epsilon sweep
for m in 0.4 0.5 0.6 0.7 0.8 1.0; do
    run_exp "c_margin_${m}" --algorithm beta --alpha 0.40 --kl_weight 50 --margin_e0 $m --pad_size 16
done

# 6. (d) Prompt Size sweep
for p in 8 10 12 14 18 20; do
    run_exp "d_pad_${p}" --algorithm beta --alpha 0.40 --kl_weight 50 --margin_e0 0.9 --pad_size $p
done
