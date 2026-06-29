#!/bin/sh
# Download a slice of FineWeb-Edu (high-quality educational web text) as plain text,
# using the DuckDB CLI (a single static binary -- no Python, no libraries) to read the
# Hugging Face parquet files directly via the hf:// scheme and export the text column.
#
#   sh data/get_web.sh [N_DOCS]
#
# N_DOCS defaults to 300000 (~1 GB, ~250M tokens). Pass a larger number to scale up;
# DuckDB reads parquet row-groups lazily, so a LIMIT only downloads what it needs.
cd "$(dirname "$0")"
DOCS="${1:-300000}"

# locate duckdb, or install the single-binary CLI (official installer, no Python)
DUCKDB="$(command -v duckdb 2>/dev/null)"
[ -z "$DUCKDB" ] && [ -x "$HOME/.duckdb/cli/latest/duckdb" ] && DUCKDB="$HOME/.duckdb/cli/latest/duckdb"
if [ -z "$DUCKDB" ]; then
  echo "installing the duckdb cli (single binary)..."
  curl -fsSL https://install.duckdb.org | sh
  DUCKDB="$HOME/.duckdb/cli/latest/duckdb"
fi

echo "exporting $DOCS FineWeb-Edu documents -> web.txt (this downloads a few GB) ..."
"$DUCKDB" -c "
  INSTALL httpfs; LOAD httpfs;
  COPY (
    SELECT text
    FROM 'hf://datasets/HuggingFaceFW/fineweb-edu/sample/10BT/*.parquet'
    LIMIT $DOCS
  ) TO 'web.txt' (HEADER false, QUOTE '', DELIMITER E'\n');
"
printf 'web corpus: %s bytes\n' "$(wc -c < web.txt 2>/dev/null || echo 0)"
echo "next: combine with the books -> cat gutenberg.txt web.txt > pretrain.txt"
