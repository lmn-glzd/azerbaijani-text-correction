# Data

The Facebook comments and YouTube ASR transcripts used in the paper were provided by
MegaSec AI LLC and are not publicly available. The code expects the following files:

```
data/pairs/facebook/train.jsonl
data/pairs/facebook/validation.jsonl
data/pairs/facebook/test.jsonl
data/pairs/asr/train.jsonl
data/pairs/asr/validation.jsonl
data/pairs/asr/test.jsonl
```

Each line is one JSON object with two fields:

```json
{"input": "source text as written or transcribed", "ground_truth": "corrected reference text"}
```

`input` is the text given to the model and `ground_truth` is the reference used for
training targets and for scoring. The field names are set in
`src/sft/configs/data/*.yaml` and `src/evaluator/configs/dataset/*/*.yaml`.

The paper's test sets contain 6,932 Facebook examples and 21,114 ASR transcript segments.
Any corpus in this format can be used in their place.
