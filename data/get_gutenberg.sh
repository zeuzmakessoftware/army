#!/bin/sh
# Build a pretraining corpus from public-domain Project Gutenberg books.
# Produces data/gutenberg.txt. Re-runnable. No dependencies beyond wget.
# Unknown/removed IDs are skipped, so the list can be edited freely.
cd "$(dirname "$0")"
# A broad spread of public-domain classics in English. Multi-MB works
# (War and Peace, Les Miserables, the complete Shakespeare, Ulysses,
# Middlemarch, Don Quixote, the Karamazovs...) dominate the size.
IDS="
1342 84 1661 2701 11 98 1400 1232 76 345 2542 1080 5200 1260 768 2600 1184 174 2814 1952
158 161 105 141 121
74 86 3176
164 103 1268
35 36 5230
1023 766 580 730 963 786
244 2097 108 834 2852
2554 600 28054
1399
1257 1259
120 43
215 910
12
145 550
110
969
33 77
1727 6130
1497 1656
2680 1998 4363 205
1322
100 1513 1524 1533 1522
219
4300
844 902
514
289
113 17396
271
16
521 370
829
996
135
2413
26
131
1228
61
3300
23
408
203
73
209 2833
284
45
236 2226
55
41
2147
16328
21
2591
1597
"
: > gutenberg.txt
n=0
for id in $IDS; do
  printf 'fetching %s ... ' "$id"
  if wget -q --timeout=60 -O "book_$id.txt" "https://www.gutenberg.org/cache/epub/$id/pg$id.txt"; then
    # Strip the Project Gutenberg license header/footer: keep only the text
    # between the "*** START ... ***" and "*** END ... ***" markers. Books
    # without the markers are kept whole (guarded by grep) so none are lost.
    if grep -q 'START OF TH.* PROJECT GUTENBERG' "book_$id.txt"; then
      awk '/START OF TH.* PROJECT GUTENBERG/{p=1;next} /END OF TH.* PROJECT GUTENBERG/{p=0} p' "book_$id.txt" >> gutenberg.txt
    else
      cat "book_$id.txt" >> gutenberg.txt
    fi
    rm -f "book_$id.txt"; n=$((n+1)); echo "ok"
  else
    echo "skip"; rm -f "book_$id.txt"
  fi
done
printf 'fetched %s books | corpus size: %s bytes\n' "$n" "$(wc -c < gutenberg.txt)"
