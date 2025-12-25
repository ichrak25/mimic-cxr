#!/usr/bin/env bash

# ====================================================================
# Download Images for Text Model Samples
# ====================================================================
# Downloads chest X-ray images for the EXACT same 15k samples
# used in your text-only model training
# ====================================================================

# ------------------------
# 🔐 PhysioNet credentials
# ------------------------
USERNAME=""
PASSWORD=""

# ------------------------
# 📁 Output folders
# ------------------------
BASE_DIR="D:/SUPCOM/newTutore/mimic-cxr-multilabel"
IMAGES_DIR="$BASE_DIR/images"

mkdir -p "$IMAGES_DIR"

# ------------------------
# 📄 CSV file - SAME samples as text model!
# ------------------------
CSV="$BASE_DIR/stratified_sample_15000.csv"

# Check if CSV exists
if [ ! -f "$CSV" ]; then
    echo "❌ ERROR: CSV file not found: $CSV"
    echo "📝 This should be the same file used for text model!"
    exit 1
fi

# ------------------------
# 🌐 Base URL for images
# ------------------------
BASE_IMG_URL="https://physionet.org/files/mimic-cxr-jpg/2.1.0/files"

# ------------------------
# 📊 Progress tracking
# ------------------------
TOTAL_LINES=$(tail -n +2 "$CSV" | wc -l)
CURRENT=0
SUCCESS=0
FAILED=0

# Create log file
LOG_FILE="$BASE_DIR/image_download_log_$(date +%Y%m%d_%H%M%S).txt"
touch "$LOG_FILE"

echo "================================================================"
echo "🏥 MIMIC-CXR Image Downloader (Same samples as text model)"
echo "================================================================"
echo "📋 Total studies to download: $TOTAL_LINES"
echo "📂 CSV file: $CSV"
echo "💾 Images will be saved to: $IMAGES_DIR"
echo "📝 Log file: $LOG_FILE"
echo ""
echo "⚠️  NOTE: This will download the EXACT same studies as your"
echo "    text model (15,000 samples) to ensure perfect alignment!"
echo "================================================================"
echo ""
echo "📊 Estimated download size: ~15-20 GB"
echo "⏱️  Estimated time: 4-8 hours (depends on network)"
echo ""
read -p "Press ENTER to start downloading..."
echo ""
echo "🚀 Starting download..."
echo ""

# Skip header line and process each row
tail -n +2 "$CSV" | while IFS=, read -r subject_id study_id split rest
do
    ((CURRENT++))

    # Extract p## from subject_id
    pxx="p${subject_id:0:2}"

    # Progress indicator
    PERCENT=$((CURRENT * 100 / TOTAL_LINES))
    echo "[$CURRENT/$TOTAL_LINES] ($PERCENT%) Processing study $study_id (subject $subject_id, split: $split)..."

    # ------------------------
    # 🖼️ Image download
    # ------------------------
    IMG_URL="$BASE_IMG_URL/$pxx/p$subject_id/s$study_id/"

    # Create split-specific directory structure
    SPLIT_DIR="$IMAGES_DIR/$split/$pxx/p$subject_id/s$study_id"
    mkdir -p "$SPLIT_DIR"

    # Check if already downloaded (skip if has .jpg files)
    EXISTING_IMAGES=$(find "$SPLIT_DIR" -name "*.jpg" 2>/dev/null | wc -l)
    if [ "$EXISTING_IMAGES" -gt 0 ]; then
        echo "   ⏭️  Already downloaded ($EXISTING_IMAGES images), skipping..."
        ((SUCCESS++))
        continue
    fi

    # Download images with retry logic
    MAX_RETRIES=3
    RETRY=0
    DOWNLOAD_SUCCESS=false

    while [ $RETRY -lt $MAX_RETRIES ] && [ "$DOWNLOAD_SUCCESS" = false ]; do
        # Use wget to download all .jpg files from the directory
        if wget --user "$USERNAME" --password "$PASSWORD" \
                --recursive \
                --no-parent \
                --no-host-directories \
                --cut-dirs=5 \
                --accept "*.jpg" \
                --reject "index.html*" \
                --directory-prefix="$SPLIT_DIR" \
                --quiet \
                --timeout=30 \
                --tries=2 \
                "$IMG_URL" 2>&1; then

            # Verify we got images
            DOWNLOADED_IMAGES=$(find "$SPLIT_DIR" -name "*.jpg" 2>/dev/null | wc -l)

            if [ "$DOWNLOADED_IMAGES" -gt 0 ]; then
                echo "   ✅ Downloaded $DOWNLOADED_IMAGES image(s)"
                ((SUCCESS++))
                DOWNLOAD_SUCCESS=true
                echo "$(date '+%Y-%m-%d %H:%M:%S') SUCCESS $study_id $DOWNLOADED_IMAGES images" >> "$LOG_FILE"
            else
                echo "   ⚠️  No images found, retrying..."
                ((RETRY++))
            fi
        else
            ((RETRY++))
            if [ $RETRY -lt $MAX_RETRIES ]; then
                echo "   ⚠️  Download failed, retrying ($RETRY/$MAX_RETRIES)..."
                sleep 2
            fi
        fi
    done

    # If all retries failed
    if [ "$DOWNLOAD_SUCCESS" = false ]; then
        echo "   ❌ Failed after $MAX_RETRIES attempts"
        ((FAILED++))
        echo "$(date '+%Y-%m-%d %H:%M:%S') FAILED $study_id $IMG_URL" >> "$LOG_FILE"
    fi

    # Progress summary every 50 downloads
    if [ $((CURRENT % 50)) -eq 0 ]; then
        echo ""
        echo "📊 Progress Update:"
        echo "   ✅ Successful: $SUCCESS"
        echo "   ❌ Failed: $FAILED"
        echo "   ⏱️  Remaining: $((TOTAL_LINES - CURRENT))"
        ELAPSED=$((CURRENT * 100 / TOTAL_LINES))
        echo "   📈 Progress: $ELAPSED%"
        echo ""
    fi
done

# ------------------------
# 📊 Final Summary
# ------------------------
echo ""
echo "================================================================"
echo "🎉 DOWNLOAD COMPLETE!"
echo "================================================================"
echo "📊 Final Statistics:"
echo "   Total processed: $TOTAL_LINES"
echo "   ✅ Successful: $SUCCESS"
echo "   ❌ Failed: $FAILED"
echo "   Success rate: $(awk "BEGIN {printf \"%.2f\", ($SUCCESS/$TOTAL_LINES)*100}")%"
echo ""
echo "📂 Images organized by split:"
echo "   📸 Train images: $IMAGES_DIR/train/"
echo "   📸 Val images:   $IMAGES_DIR/val/"
echo "   📸 Test images:  $IMAGES_DIR/test/"
echo ""
echo "📝 Full log saved to: $LOG_FILE"
echo ""
echo "🚀 Next steps:"
echo "   1. Run verify_image_download.py to check data quality"
echo "   2. Run organize_image_dataset.py to prepare for training"
echo "   3. Start training your image-only model!"
echo "================================================================"