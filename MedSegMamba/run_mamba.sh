#!/bin/bash

INPUT_DIR=~/FastSurfer/FS_Preprocessed
OUTPUT_DIR=~/MedSegMamba/Output
MODEL_PATH=~/MedSegMamba/weights/MedSegMamba_aseg.epoch15.pt
SCRIPT_DIR=~/MedSegMamba

for case_dir in $INPUT_DIR/BraTS2021_*/; do
    case_name=$(basename $case_dir)

    if [[ $case_name == *"_t1ce"* ]]; then
        continue
    fi

    nu_mgz="$case_dir/mri/nu.mgz"
    prob_out="$OUTPUT_DIR/$case_name/probs.npy"

    if [ -f "$prob_out" ]; then
        echo "Skipping $case_name (already done)"
        continue
    fi

    if [ ! -f "$nu_mgz" ]; then
        echo "nu.mgz not found for $case_name, skipping"
        continue
    fi

    echo "Processing $case_name..."
    mkdir -p "$OUTPUT_DIR/$case_name"

    cd $SCRIPT_DIR
    python MedSegMamba_recon_aseg_hsf.py \
        --input_path "$nu_mgz" \
        --output_aseg_path "$OUTPUT_DIR/$case_name/aseg.mgz" \
        --output_prob_path "$prob_out" \
        --aseg_model_path "$MODEL_PATH" \
        --gpu_id 0

    if [ $? -eq 0 ]; then
        echo "Done: $case_name"
    else
        echo "FAILED: $case_name"
    fi
done

