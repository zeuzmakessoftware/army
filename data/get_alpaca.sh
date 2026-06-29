#!/bin/sh
# Download the Alpaca instruction-tuning dataset (52k instruction/input/output triples,
# public domain CC0). Produces data/alpaca.json, consumed by `./army_cuda s`.
cd "$(dirname "$0")"
URL="https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/main/alpaca_data.json"
printf 'fetching alpaca_data.json ... '
if wget -q --timeout=120 -O alpaca.json "$URL"; then
  printf 'ok | %s bytes\n' "$(wc -c < alpaca.json)"
else
  echo 'failed'; rm -f alpaca.json; exit 1
fi
