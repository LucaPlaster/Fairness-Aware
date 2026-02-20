#!/bin/bash
# VisDrone Dataset Download Script
# Downloads VisDrone-DET (Detection) dataset for fairness degradation study
#
# Dataset: VisDrone-DET-2019
# URL: https://github.com/VisDrone/VisDrone-Dataset
# Size: ~2.5GB total

set -e

# Configuration
DATA_DIR="${1:-./data/visdrone}"
MIRROR="${2:-github}"  # Options: github, gdrive

echo "===================================================="
echo "VisDrone Dataset Download Script"
echo "===================================================="
echo "Output directory: $DATA_DIR"
echo ""

# Create directories
mkdir -p "$DATA_DIR"
cd "$DATA_DIR"

# VisDrone-DET download URLs (from official sources)
# GitHub releases
TRAIN_URL="https://github.com/VisDrone/VisDrone-Dataset/releases/download/v1.0/VisDrone2019-DET-train.zip"
VAL_URL="https://github.com/VisDrone/VisDrone-Dataset/releases/download/v1.0/VisDrone2019-DET-val.zip"
TEST_DEV_URL="https://github.com/VisDrone/VisDrone-Dataset/releases/download/v1.0/VisDrone2019-DET-test-dev.zip"

echo "Downloading VisDrone-DET-train..."
if [ ! -f "VisDrone2019-DET-train.zip" ]; then
    wget -q --show-progress "$TRAIN_URL" || curl -L -o "VisDrone2019-DET-train.zip" "$TRAIN_URL"
else
    echo "  Train archive already exists, skipping download."
fi

echo "Downloading VisDrone-DET-val..."
if [ ! -f "VisDrone2019-DET-val.zip" ]; then
    wget -q --show-progress "$VAL_URL" || curl -L -o "VisDrone2019-DET-val.zip" "$VAL_URL"
else
    echo "  Val archive already exists, skipping download."
fi

echo "Downloading VisDrone-DET-test-dev..."
if [ ! -f "VisDrone2019-DET-test-dev.zip" ]; then
    wget -q --show-progress "$TEST_DEV_URL" || curl -L -o "VisDrone2019-DET-test-dev.zip" "$TEST_DEV_URL"
else
    echo "  Test-dev archive already exists, skipping download."
fi

# Extract archives
echo ""
echo "Extracting archives..."

for archive in VisDrone2019-DET-*.zip; do
    if [ -f "$archive" ]; then
        dirname="${archive%.zip}"
        if [ ! -d "$dirname" ]; then
            echo "  Extracting $archive..."
            unzip -q "$archive"
        else
            echo "  $dirname already extracted, skipping."
        fi
    fi
done

# Create symlinks for consistency
echo ""
echo "Setting up directory structure..."

# Rename if needed (VisDrone uses different naming conventions)
[ -d "VisDrone2019-DET-train" ] || mv VisDrone2019-DET-train* VisDrone2019-DET-train 2>/dev/null || true
[ -d "VisDrone2019-DET-val" ] || mv VisDrone2019-DET-val* VisDrone2019-DET-val 2>/dev/null || true
[ -d "VisDrone2019-DET-test" ] || mv VisDrone2019-DET-test-dev* VisDrone2019-DET-test 2>/dev/null || true

# Print dataset statistics
echo ""
echo "===================================================="
echo "Dataset Statistics"
echo "===================================================="

for split in train val test; do
    dir="VisDrone2019-DET-$split"
    if [ -d "$dir/images" ]; then
        n_images=$(ls "$dir/images" | wc -l)
        echo "$split: $n_images images"
    fi
done

echo ""
echo "Download complete!"
echo "Run 'python scripts/prepare_data.py' to convert to YOLO format."
echo "===================================================="
