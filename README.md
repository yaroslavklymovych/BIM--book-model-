# N-gram Language Models on Project Gutenberg Books

Count-based n-gram language models (n = 1..4) with add-one (Laplace) smoothing,
trained on a public-domain book from Project Gutenberg. Works on words or on letters.

## What is implemented

- **Step 1:** download a book, clean the Gutenberg header/footer, split 90% train / 10% test.
- **Step 2:** n-gram models built by counting, with add-one smoothing (no zero probabilities).
- **Evaluation statistics** for n = 1..4: cross-entropy, perplexity, mean squared error,
  accuracy and timings.
- **Text generation** with a temperature parameter (used for step 3).
- **Mode comparison & plotting (step 4):** side-by-side evaluation of `word` vs `char`
  models across `n`, with normalized bits-per-character (`BPC`) and optional matplotlib
  charts via `compare_modes.py`.

## Files

| File | Purpose |
|---|---|
| `book_data.py` | Downloads and cleans the book, tokenizes it, splits train/test, builds the vocabulary, provides the PyTorch `Dataset` and `DataLoader`s. |
| `ngram_model.py` | The n-gram model, evaluation metrics, text generation and the command-line runner. |
| `compare_modes.py` | Side-by-side comparison of `word` vs `char` modes (metrics, normalized BPC, generation samples, and comparison plots). |
| `requirements.txt` | Python dependencies. |

## Requirements

- Python 3.10 or newer (check with `python --version`).
- Internet access on the first run (the book is downloaded once and cached in `data/`).

## Installation

From the project folder:

```bash
pip install -r requirements.txt
```

If you have several Python versions installed, use:

```bash
python -m pip install -r requirements.txt
```

No GPU is needed. To save disk space you can install the CPU-only build of PyTorch instead:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install matplotlib
```

## Quick start

1. Check that the data pipeline works (downloads *Alice's Adventures in Wonderland*
   and prints dataset sizes and an example batch):

   ```bash
   python book_data.py
   ```

2. Train and evaluate the models for n = 1, 2, 3, 4 on words:

   ```bash
   python ngram_model.py --book alice --mode word --max-n 4
   ```

3. Same, but also print generated text at temperatures 0.5, 1 and 2:

   ```bash
   python ngram_model.py --book alice --mode word --max-n 4 --generate
   ```

4. Bonus: letters instead of words:

   ```bash
   python ngram_model.py --book alice --mode char --max-n 4
   ```

5. Compare `word` vs `char` modes side-by-side (add `--generate` for sample outputs and `--plot` to save `comparison_<book>.png`):

   ```bash
   python compare_modes.py --book alice --max-n 4
   python compare_modes.py --book alice --max-n 4 --generate --plot
   ```

## Command-line options

| Option | Default | Description |
|---|---|---|
| `--book` | `alice` | Book key (see below) or a direct URL to a plain-text Gutenberg file. |
| `--mode` | `word` | `word` for word-level tokens, `char` for letters. |
| `--max-n` | `4` | The models for n = 1..max-n are trained. |
| `--batch-size` | `1024` | Batch size of the DataLoaders (does not change the results). |
| `--generate` | off | Print generated samples at T = 0.5, 1, 2 for every n >= 2. |

Available book keys: `alice`, `looking_glass`, `frankenstein`, `pride_prejudice`,
`sherlock`, `moby_dick`.

Example with another book:

```bash
python ngram_model.py --book moby_dick --mode word --max-n 4
```

### `compare_modes.py` options

`compare_modes.py` accepts `--book`, `--max-n`, and `--batch-size` (same defaults as `ngram_model.py`), plus:

| Option | Default | Description |
|---|---|---|
| `--data-dir` | `data` (next to script) | Directory for cached book files. |
| `--generate` | off | Print generated text samples at T = 0.5, 1.0, 2.0 for both modes (`n >= 2`). |
| `--plot [PATH]` | off | Save a 2×2 comparison chart (perplexity, BPC, accuracy, runtime) to PNG; defaults to `comparison_<book>.png`. |

In addition to the standard table columns, the comparison table reports `gap` (`PPL test / PPL train`, an overfitting indicator) and `BPC (b/ch)` (bits per character, estimated as `CE_word / avg_chars_per_token` for `word` mode so both tokenizations can be compared on the same scale).

## Reading the output

The script first prints the dataset summary: number of tokens, train/test sizes,
vocabulary size V, and the share of unknown tokens in the test part. It also prints a
uniform baseline (perplexity = V). Then it prints one table row per n:

| Column | Meaning |
|---|---|
| contexts | Number of distinct (n-1)-token contexts seen in training. |
| PPL train / PPL test | Perplexity = 2^(cross-entropy in bits). Lower is better. |
| CE test, bits | Cross-entropy on the test part, in bits per token. |
| MSE test / RMSE | Mean over test tokens of the sum over the vocabulary of (p(w) - 1[w = target])^2 (Brier score), and its square root. |
| acc | Share of test tokens where the most probable word was the correct one. |
| fit, s / eval, s | Training (counting) time and test evaluation time in seconds. |

Perplexity on the test part is the main metric. MSE is an extra diagnostic.

## Notes

- The split is contiguous (the first 90% of the text is train, the last 10% is test),
  not shuffled, so that n-grams stay real sequences and the test text is unseen.
- The vocabulary is built from the training part only. Unseen test tokens are mapped to
  `<unk>`.
- The book is cached in `data/<book>.txt`. If the download fails (for example, behind a
  firewall), download the file manually in a browser from `https://gutenberg.org/` or the
  mirror `https://gutenberg.pglaf.org/` and save it under that name, e.g. `data/alice.txt`.
- Use the same Python environment for installing and running (a virtual environment is
  recommended: `python -m venv venv`, then activate it before `pip install`).

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'torch'` | Run `pip install -r requirements.txt` in the same environment you use to run the script. |
| `TypeError: unsupported operand type(s) for \|` | Python is older than 3.10. Install a newer Python. |
| Download error / timeout | Place the book file manually in `data/` (see Notes) or try again later. |
| Very slow on large books or n = 4 | Expected: the counting runs in pure Python. Use a smaller book such as `alice`. |
