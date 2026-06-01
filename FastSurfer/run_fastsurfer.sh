#!/bin/bash

INPUT_DIR="/home/chris/FastSurfer/Input"
OUTPUT_DIR="/home/chris/FastSurfer/Output"
source ~/FastSurfer/fastsurfer_env/bin/activate

for SUBJECT_PATH in "${INPUT_DIR}"/BraTS2021_*; do
    SUBJECT=$(basename "$SUBJECT_PATH")

    T1_FILE=$(find "$SUBJECT_PATH" -maxdepth 1 -type f \
        \( -iname "*_t1.nii.gz" -o -iname "*_t1.nii" \) | head -n 1)

    if [ -z "$T1_FILE" ]; then
        echo "Keine T1-Datei gefunden für $SUBJECT"
        continue
    fi

    if [ -f "$OUTPUT_DIR/${SUBJECT}/mri/aparc.DKTatlas+aseg.deep.mgz" ]; then
        echo "Skipping $SUBJECT (already done)"
        continue
    fi

    echo "Processing $SUBJECT"
    echo "  T1: $T1_FILE"

    ~/FastSurfer/run_fastsurfer.sh \
        --py "$(which python)" \
        --t1 "$T1_FILE" \
        --sid "${SUBJECT}" \
        --fs_license "/home/chris/FastSurfer/Lizenz/license.txt" \
        --sd "$OUTPUT_DIR" \
        --seg_only \
        --threads 4 \
        --no_cereb --no_hypothal

    if [ $? -eq 0 ]; then
        echo "Done: $SUBJECT"
    else
        echo "FAILED: $SUBJECT"
    fi
done

