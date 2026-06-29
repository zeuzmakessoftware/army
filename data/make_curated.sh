#!/bin/sh
# Combine the local curated corpora into one plain-text training file.
# Usage: sh data/make_curated.sh [output]
set -eu
cd "$(dirname "$0")"

OUT="${1:-curated_train.txt}"
TMP="$OUT.tmp"

: > "$TMP"
for file in curated_general.txt textbook_transformer.txt nanoeuler_tasks.txt; do
  {
    printf '\n\n===== BEGIN %s =====\n\n' "$file"
    cat "$file"
    printf '\n\n===== END %s =====\n' "$file"
  } >> "$TMP"
done

mv "$TMP" "$OUT"
printf 'wrote %s | %s bytes\n' "$OUT" "$(wc -c < "$OUT")"

