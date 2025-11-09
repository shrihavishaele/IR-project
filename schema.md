# Shared Data Structures (Contracts)

These are the **canonical** structures shared across the team.

### Document store (lightweight)

- File: `doc_store.jsonl` — one JSON per line
```json
{
  "doc_id": 12345,
  "title": "Over 4 Million Americans Roll Up Sleeves For Omicron-Targeted COVID Boosters",
  "date": "2022-09-23",
  "category": "U.S. NEWS",
  "link": "https://www.huffpost.com/entry/..."
}
```

### Inverted index

- File: `inverted_index.pkl` (Python pickle)
- Python object: `Dict[str, Dict[int, Dict[str, Any]]]`

For each term:
```python
{
  "covid": {
    0: {"tf": 2, "pos": [3, 17]},   # positions optional if disabled
    42: {"tf": 1, "pos": [8]}
  },
  ...
}
```

### Term stats

- File: `term_stats.json`
```json
{
  "df": {"covid": 1234, "booster": 567},
  "idf": {"covid": 4.21, "booster": 7.02}
}
```

### Document stats

- File: `doc_stats.json`
```json
{
  "N": 150000,
  "avgdl": 28.4,
  "doc_len": {"0": 31, "1": 22, "2": 17}
}
```

> All doc_ids are **ints**. Keys can appear as strings in JSON (since JSON requires string keys); consumers must cast to int on load.
