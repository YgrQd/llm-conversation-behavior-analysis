# Raw Data

The original dataset consists of public ChatGPT conversation exports in nested JSON/JSONL form. Full files are intentionally not included because they are large and may contain user-authored text that should not be republished without reviewing the source terms and privacy requirements.

## Expected local files

Place the source files under `data/raw/`, for example:

```text
data/raw/
├── chatlogs.jsonl
├── chatlogs-v2.jsonl
└── fastchat_cleaned.json
```

The available source may differ by distribution. Confirm the dataset license and schema before use. The data-understanding notebook inspects the available JSON/JSONL structure before reconstruction.

## Preparation

1. Obtain the public conversation dataset from its original distribution source.
2. Review its license, usage terms, and privacy requirements.
3. Place files in `data/raw/` without committing them.
4. Run `notebooks/01_data_understanding.ipynb` and the subsequent notebooks in order.

No API key or private platform export is required by the repository code.
