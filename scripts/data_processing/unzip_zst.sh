#!/bin/zsh

# Usage: ./unzip_zst.sh [folder] [output_folder]
FOLDER="${1:-/Volumes/Mom Drive/Bachelor-Thesis/XNAS-20260328-ERQ4PKDLEA}"
OUTPUT="${2:-/Volumes/Mom Drive/Bachelor-Thesis/XNAS-20260328-ERQ4PKDLEA/decompressed}"

if [ ! -d "$FOLDER" ]; then
    echo "Error: '$FOLDER' is not a valid directory"
    exit 1
fi

mkdir -p "$OUTPUT"

FILES=()
while IFS= read -r -d '' file; do
    FILES+=("$file")
done < <(find "$FOLDER" -name "*.zst" -not -name "._*" -type f -print0)

if [ ${#FILES[@]} -eq 0 ]; then
    echo "No .zst files found in '$FOLDER'"
    exit 0
fi

echo "Found ${#FILES[@]} .zst file(s). Decompressing into '$OUTPUT'..."

for file in "${FILES[@]}"; do
    outfile="$OUTPUT/$(basename "${file%.zst}")"
    echo "Decompressing: $(basename $file)"
    zstd -d -f "$file" -o "$outfile"
done

echo "Done."
