#!/bin/bash

INPUT_DIR=~/FastSurfer/Input
OUTPUT_DIR=~/FastSurfer/FS_Preprocessed
MAX_JOBS=6

for case_dir in $INPUT_DIR/BraTS2021_*/; do
    case_name=$(basename $case_dir)
    t1_file="$case_dir/${case_name}_t1.nii.gz"

    if [ -f "$OUTPUT_DIR/$case_name/mri/nu.mgz" ]; then
        echo "Skipping $case_name (already done)"
        continue
    fi

    if [ ! -f "$t1_file" ]; then
        echo "T1 not found for $case_name, skipping"
        continue
    fi

    echo "Processing $case_name..."
    recon-all -i "$t1_file" \
              -s "$case_name" \
              -sd "$OUTPUT_DIR" \
              -autorecon1 \
              -notal-check &

    while [ $(jobs -r | wc -l) -ge $MAX_JOBS ]; do
        sleep 10
    done
done
