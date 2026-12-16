# OpenAI VLM inference with Batch API

Set the API key before submitting a batch.

```bash
export OPENAI_API_KEY="your-api-key"
```

## Create batch inputs

The following example creates two Batch API input files.

```bash
uv run python scripts/api/make_batches.py \
  --model gpt-6.1-terra \
  --dataset candvg \
  --target-mode candidates \
  --reasoning-effort medium \
  --num-batches 2
```

The inputs are written under the timestamped experiment directory:

```text
outputs/candvg_candidates/gpt-6.1-terra_medium/[timestamp]/
├── batch1/batch_input.jsonl
├── batch2/batch_input.jsonl
└── run_config.json
```

## Run batch inference

Run each batch directory separately. 
The script waits for completion and writes `batch_output.jsonl` beside its input file.

```bash
bash scripts/api/batch_inference.sh \
  outputs/candvg_candidates/gpt-6.1-terra_medium/[timestamp]/batch1

bash scripts/api/batch_inference.sh \
  outputs/candvg_candidates/gpt-6.1-terra_medium/[timestamp]/batch2
```

## Process and evaluate outputs

Merge the completed batch outputs, create the standard prediction artifacts,
and run evaluation.

```bash
uv run python scripts/api/process_batch.py \
  --dataset candvg \
  --target-mode candidates \
  --exp-dir outputs/candvg_candidates/gpt-6.1-terra_medium/[timestamp]
```

This writes `inference_outputs.jsonl`, `predictions/`, `metrics.json`, and
`evaluation_outputs.jsonl` into the experiment directory.

## Summarize API cost

Calculate the estimated Batch API cost for each output file. A
`cost_summary.json` file is written into the corresponding batch directory.

```bash
uv run python scripts/api/summarize_batch_cost.py \
  outputs/candvg_candidates/gpt-6.1-terra_medium/[timestamp]/batch1

uv run python scripts/api/summarize_batch_cost.py \
  outputs/candvg_candidates/gpt-6.1-terra_medium/[timestamp]/batch2
```
