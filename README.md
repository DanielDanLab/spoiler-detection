# Spoiler Detection Using Machine Learning

MSc thesis by Paweł Rzepiński under the supervision of Anna Wróblewska, Ph.D. Eng.
Revised for ASOC-D-24-07102.

The objective is to design automated methods for detecting sentences containing spoilers using transformer-based models and traditional ML baselines.

## Prerequisites

- UNIX-based system (tested on macOS 26.3.1 / Apple M2 Max and Linux)
- Python 3.11+
- pip

## Datasets

Download and place in `data/`:

- [TV Tropes Movies](http://umiacs.umd.edu/~jbg/downloads/spoilers.tar.gz) → `tvtropes_movie-{train.balanced,dev1.balanced,test.balanced}.csv`
- [TV Tropes Books](https://github.com/rzepinskip/tvtropes-books) → `tvtropes_books-{train,val,test}.json.gz`
- [Goodreads](https://sites.google.com/eng.ucsd.edu/ucsdbookgraph/home) → `goodreads_balanced-{train,val,test}.json.gz`

## Setup

```bash
python -m venv spoiler_env
source spoiler_env/bin/activate
pip install -r requirements.txt
```

### Apple Silicon (Metal GPU) Notes

The codebase has been patched for TF 2.18 + Apple Metal compatibility. Key changes from the original code:

1. `tensorflow_addons` imports are wrapped in try/except (the package is deprecated)
2. `AdamWeightDecay` uses the legacy Keras optimizer base class for Metal compatibility
3. `SscModel` train/test steps use `tf.GradientTape` directly (replaces deprecated internal APIs)
4. `test.py` uses `model()` instead of `model.call()` to trigger variable creation before `load_weights()`

**Known limitation:** SscModel does not work with ELECTRA on Apple Metal due to a shape inference bug in HuggingFace's `TFElectraMainLayer`. Use CUDA hardware for SscModel runs.

## Training

All training commands use `--offline 1` to disable Weights & Biases logging. Remove this flag to enable W&B tracking.

### Transformer Models

```bash
# 1. BERT — TV Tropes Movies
python train.py --model_name SequenceModel --dataset_name TvTropesMovieSingleDataset \
  --model_type bert-base-uncased --learning_rate 2e-6 --batch_size 32 \
  --max_length 96 --loss wbce --epochs 4 --offline 1 --seed 44
mv checkpoint.weights.h5 checkpoint_bert_movies.h5

# 2. ALBERT — TV Tropes Movies
python train.py --model_name SequenceModel --dataset_name TvTropesMovieSingleDataset \
  --model_type albert-base-v2 --learning_rate 2e-6 --batch_size 32 \
  --max_length 96 --loss wbce --epochs 4 --offline 1 --seed 44
mv checkpoint.weights.h5 checkpoint_albert_movies.h5

# 3. ELECTRA — TV Tropes Movies
python train.py --model_name SequenceModel --dataset_name TvTropesMovieSingleDataset \
  --model_type google/electra-base-discriminator --learning_rate 2e-6 --batch_size 32 \
  --max_length 96 --loss wbce --epochs 4 --offline 1 --seed 44
mv checkpoint.weights.h5 checkpoint_electra_movies.h5

# 4. RoBERTa — TV Tropes Movies
python train.py --model_name SequenceModel --dataset_name TvTropesMovieSingleDataset \
  --model_type roberta-base --learning_rate 2e-6 --batch_size 32 \
  --max_length 96 --loss wbce --epochs 4 --offline 1 --seed 44
mv checkpoint.weights.h5 checkpoint_roberta_movies.h5

# 5. RoBERTa — TV Tropes Books
python train.py --model_name SequenceModel --dataset_name TvTropesBookSingleDataset \
  --model_type roberta-base --learning_rate 2e-6 --batch_size 32 \
  --max_length 96 --loss wbce --epochs 4 --offline 1 --seed 44
mv checkpoint.weights.h5 checkpoint_roberta_books.h5

# 6. RoBERTa — Goodreads
python train.py --model_name SequenceModel --dataset_name GoodreadsSingleDataset \
  --model_type roberta-base --learning_rate 2e-6 --batch_size 32 \
  --max_length 96 --loss wbce --epochs 4 --offline 1 --seed 44
mv checkpoint.weights.h5 checkpoint_roberta_goodreads.h5

# 7. ELECTRA — TV Tropes Books
python train.py --model_name SequenceModel --dataset_name TvTropesBookSingleDataset \
  --model_type google/electra-base-discriminator --learning_rate 2e-6 --batch_size 32 \
  --max_length 96 --loss wbce --epochs 4 --offline 1 --seed 44
mv checkpoint.weights.h5 checkpoint_electra_books.h5

# 8. BERT — Goodreads (single sentence)
python train.py --model_name SequenceModel --dataset_name GoodreadsSingleDataset \
  --model_type bert-base-uncased --learning_rate 3e-5 --batch_size 32 \
  --max_length 96 --loss wbce --epochs 4 --offline 1 --seed 44
mv checkpoint.weights.h5 checkpoint_bert_goodreads.h5

# 9. BERT — Goodreads (genre appended)
python train.py --model_name SequenceModel --dataset_name GoodreadsSingleGenreAppendedDataset \
  --model_type bert-base-uncased --learning_rate 3e-5 --batch_size 32 \
  --max_length 96 --loss wbce --epochs 4 --offline 1 --seed 44
mv checkpoint.weights.h5 checkpoint_bert_goodreads_genre.h5

# 10. BERT — Goodreads (genre votes)
python train.py --model_name SequenceModel --dataset_name GoodreadsSingleDataset \
  --model_type bert-base-uncased --learning_rate 3e-5 --batch_size 32 \
  --max_length 96 --loss wbce --use_genres 1 --epochs 4 --offline 1 --seed 44
mv checkpoint.weights.h5 checkpoint_bert_goodreads_genrevotes.h5
```

### TF-IDF + Logistic Regression Baseline

```bash
python baseline_tfidf.py
```

Runs on all 3 datasets sequentially. No GPU required.

## Evaluation

### Test Set Metrics

```bash
# Example for BERT Movies (repeat for each checkpoint with matching arguments)
python test.py --checkpoint checkpoint_bert_movies.h5 --model_name SequenceModel \
  --dataset_name TvTropesMovieSingleDataset --model_type bert-base-uncased \
  --batch_size 32 --max_length 96 --loss wbce --seed 44
```

See `results/all_results.xlsx` for complete test results across all models and datasets.

### Statistical Significance Tests

```bash
# Step 1: Save per-sample predictions (required first)
python save_predictions.py

# Step 2: Run McNemar's test and bootstrap CIs
python statistical_tests.py
```

### Error Analysis

```bash
python error_analysis.py
```

Requires predictions from Step 1 above.

### Learning Rate Heuristic Validation

```bash
# Run A: batch=32, lr=2e-6 (reference)
python train.py --model_name SequenceModel --dataset_name TvTropesMovieSingleDataset \
  --model_type google/electra-base-discriminator --learning_rate 2e-6 --batch_size 32 \
  --max_length 96 --loss wbce --epochs 4 --offline 1 --seed 44

# Run B: batch=64, lr=4e-6 (proportionally scaled)
python train.py --model_name SequenceModel --dataset_name TvTropesMovieSingleDataset \
  --model_type google/electra-base-discriminator --learning_rate 4e-6 --batch_size 64 \
  --max_length 96 --loss wbce --epochs 4 --offline 1 --seed 44

# Run C: batch=64, lr=2e-6 (NOT scaled — control)
python train.py --model_name SequenceModel --dataset_name TvTropesMovieSingleDataset \
  --model_type google/electra-base-discriminator --learning_rate 2e-6 --batch_size 64 \
  --max_length 96 --loss wbce --epochs 4 --offline 1 --seed 44

# Run D: batch=16, lr=1e-6 (proportionally scaled down)
python train.py --model_name SequenceModel --dataset_name TvTropesMovieSingleDataset \
  --model_type google/electra-base-discriminator --learning_rate 1e-6 --batch_size 16 \
  --max_length 96 --loss wbce --epochs 4 --offline 1 --seed 44
```

## Results

All results are in the `results/` directory:

- `all_results.xlsx` — Complete results workbook with all metrics, baselines, LR validation, and statistical tests
- `statistical_tests_results.txt` — Full McNemar's and bootstrap test output
- `error_analysis_results.txt` — Detailed error analysis with examples

## Reproducibility Checklist

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for a step-by-step checklist.

## Repository Structure

```
spoiler-detection/
├── train.py                    # Training script
├── test.py                     # Test evaluation script
├── baseline_tfidf.py           # TF-IDF + LogReg baseline
├── save_predictions.py         # Save per-sample predictions for stat tests
├── statistical_tests.py        # McNemar's test and bootstrap CIs
├── error_analysis.py           # Error analysis script
├── generate_tfrecords.py       # TFRecord generation (optional)
├── requirements.txt            # Python dependencies
├── setup.py                    # Package setup
├── REPRODUCIBILITY.md          # Reproducibility checklist
├── data/                       # Dataset files (not tracked in git)
├── results/                    # All experimental results
├── predictions/                # Saved model predictions (not tracked)
└── spoiler_detection/          # Main package
    ├── __init__.py
    ├── optimization.py         # AdamWeightDecay optimizer + LR schedule
    ├── utils.py                # WeightedBinaryCrossEntropy loss
    ├── datasets/               # Dataset loaders
    │   ├── goodreads.py
    │   ├── tvtropes_books.py
    │   ├── tvtropes_movies.py
    │   └── utils.py
    └── models/                 # Model architectures
        ├── single_sentence.py  # SequenceModel, PooledModel
        └── multi_sentence.py   # SscModel
```
