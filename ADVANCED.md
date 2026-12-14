# Original pipeline tools

These are the tools used for our corpus. Adapt the prompts and source to your domain; retraining on another corpus requires rebuilding both datasets and both models.

## Atomize papers

Create a TSV with one `paper_id<TAB>pdf_url` per line. The pipeline writes `blog.md`, `ideas.json`, and `refined_ideas.json` for each paper and resumes existing outputs.

The original stages call Gemini through LiteLLM. Set `GEMINI_API_KEY` in your environment (never commit it), then run:

```bash
python alien.py atomize papers.tsv --output-dir papers --max-papers 10
```

Remove `--max-papers` for the full corpus. LLM calls incur provider costs. The extraction/refinement model constants remain in `atomization/stages/`; prompts are in `atomization/prompts.py`. The initial stage sends PDF content to the model, so changing providers may require adapting that request format.

## Cluster and reassign noise

```bash
python alien.py cluster --papers-dir papers --output papers/clusters.json
python alien.py reassign-noise --clusters papers/clusters.json \
  --embeddings-path papers/clusters.npy --checkpoints 0.80 --output-dir papers/reassigned
```

Clustering uses BGE embeddings, UMAP, HDBSCAN, and Gemini for canonical cluster text. Reassignment uses the saved embeddings and original centroids, assigning the most confident noise atoms first. Keep the embeddings paired with the clustering run. The second command writes `papers/reassigned/clusters_0.80.json`.

## Rebuild training data

For availability, supply the SQLite paper/author metadata described in [DATA.md](DATA.md); the PDF TSV alone does not supply author identities. These commands create new output directories:

```bash
python alien.py make-datasets --clusters papers/reassigned/clusters_0.80.json \
  --vocab data/vocab.json --split 0.9 --output-dir data/coherence_dataset_rebuilt
python alien.py make-availability --clusters papers/reassigned/clusters_0.80.json \
  --db data/llm-papers.db \
  --token-mapping data/coherence_dataset_rebuilt/token_mapping.json \
  --output-dir data/availability_dataset_rebuilt
```

Availability preparation streams compact records instead of retaining all examples in memory. Add `--export-jsonl` if you also want raw JSONL. It preserves the original subset/complement sampling policy and drops empty complements through its training/validation indices. Paper IDs must resolve to the supplied database; author display names are not identity keys.

Use the training commands from the README with these rebuilt paths, then pass both retrained model directories to `sample`. Models from a different atom catalogue cannot be mixed with these datasets.

## Rebuild the frozen 2024 vocabulary

The temporal test in the README uses a vocabulary built only from papers published through 2024. To rebuild it, cluster those papers (no LLM naming is needed), reassign noise to 80% coverage, then project the 2025 atoms onto the frozen centroids. A 2025 atom joins its nearest atom only if its cosine similarity reaches the lowest similarity accepted during noise reassignment (τ = 0.808 for the released vocabulary); otherwise it stays noise.

```bash
mkdir -p data/temporal_rebuilt
python alien.py cluster --papers-dir papers --max-venue-year 2024 --skip-naming \
  --min-cluster-size 15 --min-samples 15 --umap-neighbors 30 --umap-components 10 \
  --output data/temporal_rebuilt/clusters.json
python alien.py reassign-noise --clusters data/temporal_rebuilt/clusters.json \
  --embeddings-path data/temporal_rebuilt/clusters.npy --checkpoints 0.80 \
  --output-dir data/temporal_rebuilt
python alien.py project --clusters data/temporal_rebuilt/clusters_0.80.json \
  --embeddings data/temporal_rebuilt/clusters.npy \
  --output data/temporal_rebuilt/clusters_2024.json
```

`project` reads every atom from `papers/clusters_80.json` and venue years from `data/llm-papers.db`. The training data come from the pre-2025 file, so no 2025 paper enters either model:

```bash
python alien.py make-datasets --clusters data/temporal_rebuilt/clusters_0.80.json \
  --vocab data/vocab.json --split 0.9 --output-dir data/temporal_rebuilt/coherence_2024
python alien.py make-availability --clusters data/temporal_rebuilt/clusters_0.80.json \
  --token-mapping data/temporal_rebuilt/coherence_2024/token_mapping.json \
  --output-dir data/temporal_rebuilt/availability_2024
python alien.py train-coherence \
  --train data/temporal_rebuilt/coherence_2024/coherence_train.jsonl \
  --val data/temporal_rebuilt/coherence_2024/coherence_val.jsonl \
  --token-mapping data/temporal_rebuilt/coherence_2024/token_mapping.json \
  --output-dir models/temporal_coherence_retrained \
  --epochs 30 --batch-size 64 --gradient-accumulation-steps 1 \
  --learning-rate 0.0001 --warmup-steps 1000 --max-seq-len 32
python alien.py train-availability --dataset data/temporal_rebuilt/availability_2024 \
  --output-dir models/temporal_availability_retrained --batch-size 4096 --epochs 100
python alien.py temporal --clusters data/temporal_rebuilt/clusters_2024.json \
  --coherence-model models/temporal_coherence_retrained \
  --availability-model models/temporal_availability_retrained --device cuda
```

These are the settings of the released temporal models. UMAP and HDBSCAN results depend on the machine and library versions, so a rebuilt vocabulary can differ from the released one in its number and numbering of atoms; compare the results, not atom IDs. `project --threshold` tests stricter projection thresholds.
