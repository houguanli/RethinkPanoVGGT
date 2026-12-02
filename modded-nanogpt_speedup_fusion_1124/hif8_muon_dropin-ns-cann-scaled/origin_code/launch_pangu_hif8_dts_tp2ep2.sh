rm -rf /dev/shm/*

if npu-smi info 2>/dev/null | grep -qE '\bpython|pretrain'; then
    echo "[WARN] 仍有进程占用本机 NPU，请确认是否为残留：" >&2
    npu-smi info 2>/dev/null | grep -E 'Process id|python' >&2
fi


export ASCEND_LAUNCH_BLOCKING=0
export GPUS_PER_NODE=4
# export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export ASCEND_RT_VISIBLE_DEVICES=4,5,6,7
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/host-lib64:/usr/host-lib;
# export PYTHONPATH=../third_party/MindSpeed/:$PYTHONPATH
# export PYTHONPATH=../third_party/Megatron-LM/:$PYTHONPATH
export VC_WORKER_HOSTS=localhost
# export HCCL_OP_EXPANSION_MODE="CCU_SCHED" 
export TORCH_NPU_LEGACY_IMPL_LIST=randomness
export TORCH_NPU_DEVICE_CAPABILITY=8.0


# # ============================================================
# # Muon optimizer-state quantization
# # ============================================================
# export HIF8_MUON_STATE=1
# export HIF8_MUON_GROUP_SIZE=128


# # 是否开启 companding
# export HIF8_MUON_COMPANDING=1
# export HIF8_MUON_COMPANDING_GAMMA=2.5


# # 是否分段 warmup
# LR_WARMUP_SAMPLES=12000
# GLOBAL_BATCH_SIZE=32
# export HIF8_MUON_WARMUP_STEPS=$((LR_WARMUP_SAMPLES / GLOBAL_BATCH_SIZE))
# # export HIF8_MUON_WARMUP_STEPS=300


# ============================================================
# Muon drop-in configuration
# ============================================================
# export HIF8_MUON_CONFIG=/tmp/hif8_muon_dropin-main/configs/baseline.json
# export HIF8_MUON_CONFIG=/tmp/hif8_muon_dropin-main/configs/hif8_native.json
# export HIF8_MUON_CONFIG=/tmp/hif8_muon_dropin-main/configs/hif8_fused.json
export HIF8_MUON_CONFIG=/tmp/hif8_muon_dropin-a5-nan-diagnostics/configs/diagnose_fused_hif8.json
# export HIF8_MUON_CONFIG=/tmp/hif8_muon_dropin-a5-nan-diagnostics/configs/fp32_fused.json
export HIF8_MUON_TARGET=a5
export HIF8_MUON_BUILD_DIR=/home/ma-user/.cache/hif8_muon_dropin/a5_v020
# 避免旧版环境变量造成理解混乱
unset HIF8_MUON_STATE
unset HIF8_MUON_GROUP_SIZE
unset HIF8_MUON_COMPANDING
unset HIF8_MUON_COMPANDING_GAMMA
unset HIF8_MUON_WARMUP_STEPS

# BASE_HIF8_CONFIG=/tmp/hif8_muon_dropin-a5-nan-diagnostics/configs/diagnose_fused_hif8.json
# RUN_HIF8_CONFIG=/tmp/diagnose_fused_hif8_w375.json

# python - <<PY
# import json

# src = "${BASE_HIF8_CONFIG}"
# dst = "${RUN_HIF8_CONFIG}"

# with open(src) as f:
#     cfg = json.load(f)

# cfg["momentum"]["warmup_steps"] = 375

# with open(dst, "w") as f:
#     json.dump(cfg, f, indent=2)

# print("backend =", cfg["momentum"]["backend"])
# print("warmup_steps =", cfg["momentum"]["warmup_steps"])
# print("ns backend =", cfg["ns"]["backend"])
# print("config =", dst)
# PY

# export HIF8_MUON_CONFIG=${RUN_HIF8_CONFIG}

# timing
export MUON_TIMING_ENABLE=1
export MUON_TIMING_START=201
export MUON_TIMING_END=300
# 只用最后 10 步做逐 shape Event profiling
export MUON_SHAPE_PROFILE_ENABLE=1
export MUON_SHAPE_PROFILE_START=291
export MUON_SHAPE_PROFILE_END=300

python -u launch.py \
    --data-url /home/ma-user/work/s3-asset-g-gy-test-a5-exp/l30070726/data/2026_01_23_1d5B_V2_zhiziv4_4K_1Ttokens_withBos_exp5/data_0 \
    --tokenizer-model /home/ma-user/work/s3-asset-g-gy-test-a5-exp/l30070726/tokenizer/Pangu_Vocab_LLM-4 \
    --device C \
    --log-throughput \
    --sequence-lens 4K \
    --global-batch-size 32 \
    --micro-batch-size 4 \
    --model moe_34B_A3B_local \
    --train-samples 96000 \
    --lr-warmup-samples 12000 \
    --lr-decay-samples 120000 \
    --num-layers 6 \
    --post-norm-layers 1,5 \
    --swa-layers 2,3,5,6 \
    --swa-sliding-window 511,511,511,2047 \
    --moe-layers-replaced-as-dense 0 \
    --mtp-num-total-tokens 2 \
    --tensor-model-parallel-size 2 \
    --expert-model-parallel-size 2 \
    --expert-model-parallel-inner-size 4 \
    --fp8 \
    --fp8-recipe hif8-dts \
    --fp8-amax-history-len 16 \
    --fp8-amax-compute-algo max \
    --fp8-dts-interval 10 \
    --use-deter-comp \
    --port 6008 \
    --no-interval-pre-check \
    --save-bf16-model \
    --fp8-param-gather \
    --fp8-hif8-quant-a2a \
    --hif8-quant-a2a-bytes \
    --use-fused-muon \
    --train_url /home/ma-user/work/s3-asset-g-gy-test-a5-exp/f84454966/ckpt/mbs4_hif_dts_tp2ep2 \
    2>&1 | tee logs/log_g128_hif8fused_wu0_profile_1105.log

    # log_1001_g512_gamma3.log

    # --save-bf16-model \
    # --fp8-param-gather \
    # --use-hyper-dcp \
    # --quant-swiglu fused \
    # --quant-rmsnorm fused \
    # --module-names-quant-rmsnorm q_layernorm,k_layernorm,input_layernorm \
    # --module-names-in-bf16 linear_qb,linear_kvb \
    # --no-gradient-accumulation-fusion \
    # --use-ascend-mc2 \
    # --bf16-layers-list 1,3 \
    # --load-ckpt-path /home/ma-user/work/s3-asset-g-gy-test-a5-exp/z84436606/ckpt/0920_mbs4_hif_dts_tp2ep2_ckpttestdcp \
    # --quant-rmsnorm-grad fused \
    # --module-names-quant-rmsnorm-grad post_self_attn_layernorm \
    # --use-gpt-oss-sink \
    # --fp8-hif8-quant-a2a \
    # --hif8-quant-a2a-bytes \
    # --no-hif8-quant-a2a-roundtrip \
    # --use-group-quant-dual-axis \
    # --num-layer-list 2,2,2,0 \
    # --pipeline-model-parallel-size 2 \
    # --virtual-pipeline-model-parallel-size 2 \
    # --context-parallel-size 2 \