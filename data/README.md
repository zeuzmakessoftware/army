# Data

This directory contains small original corpora and scripts for larger external
corpus experiments.

Local curated corpora:

- `curated_general.txt` contains compact, high-signal prose about data cleaning,
  algorithms, numerical checks, debugging, and systems habits.
- `textbook_transformer.txt` explains the transformer pieces used by this
  project in a textbook style.
- `nanoeuler_tasks.txt` contains project-specific instruction examples,
  command examples, review prompts, troubleshooting notes, and prompt seeds.

Build the combined local corpus with:

```sh
sh data/make_curated.sh
```

Then train with:

```sh
./army train small 500 data/curated_train.txt
```

The generated `curated_train.txt` file is ignored because it can be rebuilt from
the source corpora above. The larger downloader scripts produce these generated
files:

- `get_gutenberg.sh` -> `gutenberg.txt`
- `get_web.sh` -> `web.txt`
- `get_alpaca.sh` -> `alpaca.json`

