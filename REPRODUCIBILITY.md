# Reproducibility Checklist

Step-by-step guide to reproduce all experiments from the ASOC-D-24-07102 revision.

## Environment

- [ ] Python 3.11+ installed
- [ ] Virtual environment created: `python -m venv spoiler_env`
- [ ] Environment activated: `source spoiler_env/bin/activate`
- [ ] Dependencies installed: `pip install -r requirements.txt`
- [ ] Verify TensorFlow: `python -c "import tensorflow as tf; print(tf.__version__)"`  → 2.18.x
- [ ] Verify Transformers: `python -c "import transformers; print(transformers.__version__)"` → 4.49.x
- [ ] Verify GPU: `python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"`

## Data

- [ ] Download TV Tropes Movies dataset → place CSVs in `data/`
- [ ] Download TV Tropes Books dataset → place `.json.gz` files in `data/`
- [ ] Download Goodreads dataset → place `.json.gz` files in `data/`
- [ ] Verify: `ls data/` should show 9 files (3 per dataset: train/val/test)

## Hardware Requirements

| Dataset | Min RAM | Min Disk (free) | Approx. Training Time (per model) |
|---------|---------|-----------------|-------------------------------------|
| TV Tropes Movies (~12K samples) | 8 GB | 5 GB | ~5 min/epoch |
| TV Tropes Books (~530K samples) | 16 GB | 10 GB | ~30 min/epoch |
| Goodreads (~2.5M samples) | 32 GB | 50 GB | ~4 hrs/epoch |

**Apple Silicon note:** Clear Metal shader caches between long runs: `rm -rf ~/Library/Caches/com.apple.Metal/* /tmp/mpsgraph-*`

## Experiments

### 1. Transformer Training (10 runs)

- [ ] Run all 10 training commands from README (Training section)
- [ ] Rename each checkpoint after training: `mv checkpoint.weights.h5 checkpoint_<name>.h5`
- [ ] Verify 10 checkpoint files exist: `ls checkpoint_*.h5 | wc -l` → 10

Expected checkpoints:
```
checkpoint_bert_movies.h5
checkpoint_albert_movies.h5
checkpoint_electra_movies.h5
checkpoint_roberta_movies.h5
checkpoint_roberta_books.h5
checkpoint_roberta_goodreads.h5
checkpoint_electra_books.h5
checkpoint_bert_goodreads.h5
checkpoint_bert_goodreads_genre.h5
checkpoint_bert_goodreads_genrevotes.h5
```

### 2. TF-IDF Baseline

- [ ] Run: `python baseline_tfidf.py`
- [ ] Verify output shows results for all 3 datasets

### 3. Test Evaluation

- [ ] Run `test.py` for each of the 10 checkpoints (see README for commands)
- [ ] Record all metrics (loss, AUC, PR-AUC, accuracy, F1, TP, FP, TN, FN)

### 4. Statistical Significance Tests

- [ ] Run: `python save_predictions.py` (saves predictions for all models + TF-IDF)
- [ ] Verify: `ls predictions/*.npy | wc -l` → 26 files (13 models × 2 files each)
- [ ] Run: `python statistical_tests.py`
- [ ] Verify output file: `statistical_tests_results.txt`

### 5. Error Analysis

- [ ] Run: `python error_analysis.py` (requires predictions from step 4)
- [ ] Verify output file: `error_analysis_results.txt`

### 6. Learning Rate Heuristic Validation

- [ ] Run all 4 LR experiments from README (Learning Rate Heuristic section)
- [ ] Compare best val_AUC across runs A, B, C, D
- [ ] Verify: Run B (scaled) outperforms Run C (not scaled) at same batch size

## Verification

- [ ] All 10 test evaluations produce metrics
- [ ] TF-IDF baseline produces metrics for 3 datasets
- [ ] Statistical tests complete without errors
- [ ] Error analysis produces output with examples
- [ ] LR heuristic shows proportional scaling advantage

## Known Issues

1. **SscModel + ELECTRA on Apple Metal**: Crashes due to TFElectraMainLayer shape inference bug. Use CUDA hardware.
2. **Goodreads memory**: May require 64GB+ RAM. If OOM occurs, the best-epoch checkpoint is still saved by ModelCheckpoint callback.
3. **Disk space on Goodreads**: Metal shader cache + TF temp files can fill disk. Clear caches between runs.
4. **Batch size 512**: Hangs on Apple Metal with the legacy optimizer. Use batch_size=32.
