#!/usr/bin/env bash

# ====================================================================
# Download MIMIC-CXR Reports Only (Text-Only Model)
# ====================================================================
# Downloads radiology reports for the stratified 15k sample
# Skips images to save time and storage (100+ GB saved!)
# ====================================================================

# ------------------------
# 🔐 PhysioNet credentials
# ------------------------
USERNAME=""  # ✅ Your PhysioNet username
PASSWORD=""  # ✅ Your PhysioNet password

# ------------------------
# 📁 Output folders
# ------------------------
BASE_DIR="D:/SUPCOM/newTutore/mimic-cxr-multilabel"
REPORTS_DIR="$BASE_DIR/reports"

mkdir -p "$REPORTS_DIR"

# ------------------------
# 📄 CSV file
# ------------------------
CSV="$BASE_DIR/stratified_sample_15000.csv"

# Check if CSV exists
if [ ! -f "$CSV" ]; then
    echo "❌ ERROR: CSV file not found: $CSV"
    echo "📝 Please run stratified_sampler.py first!"
    exit 1
fi

# ------------------------
# 🌐 Base URL for reports
# ------------------------
BASE_REPORT_URL="https://physionet.org/files/mimic-cxr/2.0.0/files"

# ------------------------
# 📊 Progress tracking
# ------------------------
TOTAL_LINES=$(tail -n +2 "$CSV" | wc -l)
CURRENT=0
SUCCESS=0
FAILED=0

# Create log file
LOG_FILE="$BASE_DIR/download_log_$(date +%Y%m%d_%H%M%S).txt"
touch "$LOG_FILE"

echo "================================================================"
echo "🏥 MIMIC-CXR Reports Downloader (Text-Only Model)"
echo "================================================================"
echo "📋 Total studies to download: $TOTAL_LINES"
echo "📂 CSV file: $CSV"
echo "💾 Reports will be saved to: $REPORTS_DIR"
echo "📝 Log file: $LOG_FILE"
echo "================================================================"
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
    # 📜 Report download
    # ------------------------
    REPORT_URL="$BASE_REPORT_URL/$pxx/p$subject_id/s$study_id.txt"

    # Create split-specific directory
    SPLIT_DIR="$REPORTS_DIR/$split"
    mkdir -p "$SPLIT_DIR"

    REPORT_DEST="$SPLIT_DIR/s${study_id}.txt"

    # Skip if already downloaded
    if [ -f "$REPORT_DEST" ]; then
        echo "   ⏭️  Already exists, skipping..."
        ((SUCCESS++))
        continue
    fi

    # Download with retry logic
    MAX_RETRIES=3
    RETRY=0
    DOWNLOAD_SUCCESS=false

    while [ $RETRY -lt $MAX_RETRIES ] && [ "$DOWNLOAD_SUCCESS" = false ]; do
        if wget --user "$USERNAME" --password "$PASSWORD" \
                --quiet \
                --timeout=30 \
                --tries=2 \
                -O "$REPORT_DEST" \
                "$REPORT_URL" 2>&1; then

            # Verify file is not empty
            if [ -s "$REPORT_DEST" ]; then
                echo "   ✅ Downloaded successfully"
                ((SUCCESS++))
                DOWNLOAD_SUCCESS=true
                echo "$(date '+%Y-%m-%d %H:%M:%S') SUCCESS $study_id" >> "$LOG_FILE"
            else
                echo "   ⚠️  Downloaded but file is empty, removing..."
                rm -f "$REPORT_DEST"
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
        echo "$(date '+%Y-%m-%d %H:%M:%S') FAILED $study_id $REPORT_URL" >> "$LOG_FILE"
    fi

    # Progress summary every 100 downloads
    if [ $((CURRENT % 100)) -eq 0 ]; then
        echo ""
        echo "📊 Progress Update:"
        echo "   ✅ Successful: $SUCCESS"
        echo "   ❌ Failed: $FAILED"
        echo "   ⏱️  Remaining: $((TOTAL_LINES - CURRENT))"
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
echo "📂 Reports organized by split:"
echo "   📄 Train reports: $REPORTS_DIR/train/"
echo "   📄 Val reports:   $REPORTS_DIR/val/"
echo "   📄 Test reports:  $REPORTS_DIR/test/"
echo ""
echo "📝 Full log saved to: $LOG_FILE"
echo ""
echo "🚀 Next steps:"
echo "   1. Run verify_sample_distribution.py to check data quality"
echo "   2. Start training your text-only model!"
echo "================================================================"