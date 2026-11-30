#!/usr/bin/env bash
set -euo pipefail

: "${MODEL:?Set MODEL to the Qwen3-VL checkpoint}"
: "${XLRS_DATA:?Set XLRS_DATA to the XLRS dataset}"
: "${LRS_DATA:?Set LRS_DATA to the LRS dataset}"
: "${MME_RS_DATA:?Set MME_RS_DATA to the MME-RealWorld dataset}"

output_root="${OUTPUT_ROOT:-outputs}"

for dataset in xlrs lrs mme-rs; do
  case "$dataset" in
    xlrs) data_path="$XLRS_DATA"; run_name="xlrs_l17_p80" ;;
    lrs) data_path="$LRS_DATA"; run_name="lrs_l17_p80" ;;
    mme-rs) data_path="$MME_RS_DATA"; run_name="mme_rs_l17_p80" ;;
  esac
  python -m rsprune \
    --model "$MODEL" --data "$data_path" --dataset "$dataset" \
    --layer 17 --prune-percent 80 --max-image-pixels 4194304 \
    --dtype bf16 --max-new-tokens 32 \
    --output-dir "$output_root/$run_name" "$@"
done
