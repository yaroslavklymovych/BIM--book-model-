"""
Compare N-gram language models trained in 'word' vs 'char' tokenization modes.

Reuses the data pipeline from book_data.py and NGramModel from ngram_model.py,
evaluates both modes for n = 1..max_n on the same book, and prints a side-by-side
comparison of dataset statistics, per-token metrics, normalized bits-per-character
(BPC), overfitting ratios, and timings.

Run:
    python compare_modes.py
    python compare_modes.py --book alice --max-n 4 --generate --plot
"""
import argparse
import math
import random
import time
from pathlib import Path

from book_data import build_data
from ngram_model import NGramModel


DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data"


def evaluate_mode(book: str, mode: str, max_n: int, batch_size: int, data_dir: Path):
    """Build datasets and train/evaluate NGramModel for n = 1..max_n in one mode."""
    rows = []
    dataset_info = None
    vocab_size = None
    sample_seeds = {}

    for n in range(1, max_n + 1):
        t0 = time.perf_counter()
        train_loader, test_loader, vocab, info = build_data(
            book=book,
            mode=mode,
            n=n,
            batch_size=batch_size,
            data_dir=str(data_dir),
        )
        t_data = time.perf_counter() - t0

        if dataset_info is None:
            dataset_info = info
            vocab_size = len(vocab)

        model = NGramModel(n, len(vocab))
        t0 = time.perf_counter()
        model.fit(train_loader)
        t_fit = time.perf_counter() - t0

        train_metrics = model.evaluate(train_loader)
        test_metrics = model.evaluate(test_loader)

        if n >= 2 and model.counts:
            rng = random.Random(42 + n)
            seed = list(rng.choice(list(model.counts)))
            sep = " " if mode == "word" else ""
            gen_len = 25 if mode == "word" else 100
            samples = {}
            gen_rng = random.Random(100 + n)
            for temp in (0.5, 1.0, 2.0):
                toks = vocab.decode(model.generate(seed, gen_len, temperature=temp, rng=gen_rng))
                samples[temp] = sep.join(toks)
            sample_seeds[n] = samples

        rows.append({
            "n": n,
            "contexts": len(model.counts),
            "t_data": t_data,
            "t_fit": t_fit,
            "train": train_metrics,
            "test": test_metrics,
        })

    return {
        "mode": mode,
        "vocab_size": vocab_size,
        "info": dataset_info,
        "rows": rows,
        "samples": sample_seeds,
    }


def print_dataset_comparison(book: str, word_res: dict, char_res: dict):
    """Print side-by-side dataset and baseline statistics for word vs char."""
    w_info, c_info = word_res["info"], char_res["info"]
    w_v, c_v = word_res["vocab_size"], char_res["vocab_size"]
    chars_per_word = c_info["tokens"] / w_info["tokens"]

    print(f"=== Dataset & Baseline Comparison (book: '{book}') ===")
    header = f"{'Metric':<28} | {'word':>16} | {'char':>16} | {'word / char':>12}"
    print(header)
    print("-" * len(header))

    items = [
        ("Total tokens", f"{w_info['tokens']:,}", f"{c_info['tokens']:,}", f"{w_info['tokens'] / c_info['tokens']:.3f}x"),
        ("Train tokens (90%)", f"{w_info['train']:,}", f"{c_info['train']:,}", f"{w_info['train'] / c_info['train']:.3f}x"),
        ("Test tokens (10%)", f"{w_info['test']:,}", f"{c_info['test']:,}", f"{w_info['test'] / c_info['test']:.3f}x"),
        ("Vocabulary size V", f"{w_v:,}", f"{c_v:,}", f"{w_v / c_v:.1f}x"),
        ("Test OOV rate (<unk>)", f"{w_info['test_oov_rate']:.2%}", f"{c_info['test_oov_rate']:.2%}", "-"),
        ("Avg chars per token", f"{chars_per_word:.2f}", "1.00", f"{chars_per_word:.2f}x"),
        ("Uniform baseline PPL", f"{w_v:,}", f"{c_v:,}", f"{w_v / c_v:.1f}x"),
        ("Uniform baseline CE (bits)", f"{math.log2(w_v):.3f}", f"{math.log2(c_v):.3f}", f"{math.log2(w_v) / math.log2(c_v):.2f}x"),
    ]
    for label, w_val, c_val, ratio in items:
        print(f"{label:<28} | {w_val:>16} | {c_val:>16} | {ratio:>12}")
    print()
    return chars_per_word


def print_mode_comparison_table(word_res: dict, char_res: dict, chars_per_word: float):
    """Print per-n side-by-side comparison table across all evaluated metrics."""
    print("=== Model Results by N-gram Order (word vs char) ===")
    header = (
        f"{'n':>2} | {'mode':<4} | {'contexts':>9} | {'PPL train':>9} | {'PPL test':>9} | "
        f"{'gap':>6} | {'CE (b/tok)':>10} | {'BPC (b/ch)':>10} | {'MSE test':>8} | "
        f"{'acc':>6} | {'time, s':>7}"
    )
    print(header)
    print("-" * len(header))

    for w_row, c_row in zip(word_res["rows"], char_res["rows"]):
        for mode, row, bpc_div in (("word", w_row, chars_per_word), ("char", c_row, 1.0)):
            tr, te = row["train"], row["test"]
            gap = te["perplexity"] / tr["perplexity"]
            bpc = te["cross_entropy_bits"] / bpc_div
            total_t = row["t_fit"] + te["eval_time_s"]
            print(
                f"{row['n']:>2} | {mode:<4} | {row['contexts']:>9,} | "
                f"{tr['perplexity']:>9.1f} | {te['perplexity']:>9.1f} | "
                f"{gap:>5.2f}x | {te['cross_entropy_bits']:>10.3f} | {bpc:>10.3f} | "
                f"{te['mse']:>8.4f} | {te['accuracy']:>6.2%} | {total_t:>7.2f}"
            )
        print("-" * len(header))

    print(
        "Note: 'gap' = PPL_test / PPL_train (overfitting indicator); "
        "'BPC (b/ch)' = estimated bits per character (CE_word / avg_chars_per_token for word).\n"
    )


def print_summary(word_res: dict, char_res: dict, chars_per_word: float):
    """Print concise winners and trade-offs between word and char modes."""
    w_rows, c_rows = word_res["rows"], char_res["rows"]

    w_best_ppl = min(w_rows, key=lambda r: r["test"]["perplexity"])
    c_best_ppl = min(c_rows, key=lambda r: r["test"]["perplexity"])

    w_best_acc = max(w_rows, key=lambda r: r["test"]["accuracy"])
    c_best_acc = max(c_rows, key=lambda r: r["test"]["accuracy"])

    w_best_bpc = w_best_ppl["test"]["cross_entropy_bits"] / chars_per_word
    c_best_bpc = c_best_ppl["test"]["cross_entropy_bits"]

    w_time = sum(r["t_fit"] + r["test"]["eval_time_s"] for r in w_rows)
    c_time = sum(r["t_fit"] + r["test"]["eval_time_s"] for r in c_rows)

    print("=== Summary & Key Differences ===")
    print(
        f"- Best test PPL (word): n={w_best_ppl['n']} -> PPL={w_best_ppl['test']['perplexity']:.1f} "
        f"(CE={w_best_ppl['test']['cross_entropy_bits']:.3f} bits/word, ~{w_best_bpc:.3f} bits/char)"
    )
    print(
        f"- Best test PPL (char): n={c_best_ppl['n']} -> PPL={c_best_ppl['test']['perplexity']:.1f} "
        f"(CE={c_best_ppl['test']['cross_entropy_bits']:.3f} bits/char)"
    )
    print(
        f"- Best accuracy: word={w_best_acc['test']['accuracy']:.2%} (at n={w_best_acc['n']}) vs "
        f"char={c_best_acc['test']['accuracy']:.2%} (at n={c_best_acc['n']})"
    )
    print(
        f"- Normalized compression (BPC): "
        f"{'word' if w_best_bpc < c_best_bpc else 'char'} achieves lower bits/char "
        f"({min(w_best_bpc, c_best_bpc):.3f} vs {max(w_best_bpc, c_best_bpc):.3f})"
    )
    print(
        f"- Sparsity at max n={w_rows[-1]['n']}: word has {w_rows[-1]['contexts']:,} contexts "
        f"(gap {w_rows[-1]['test']['perplexity'] / w_rows[-1]['train']['perplexity']:.2f}x) vs "
        f"char has {c_rows[-1]['contexts']:,} contexts "
        f"(gap {c_rows[-1]['test']['perplexity'] / c_rows[-1]['train']['perplexity']:.2f}x)"
    )
    print(f"- Total compute time (fit + eval): word={w_time:.2f}s vs char={c_time:.2f}s\n")


def print_generation_comparison(word_res: dict, char_res: dict):
    """Print side-by-side generated samples for each n >= 2."""
    print("=== Text Generation Samples ===")
    for n in sorted(word_res["samples"]):
        print(f"--- n = {n} ---")
        for temp in (0.5, 1.0, 2.0):
            print(f"  [word | T={temp}] {word_res['samples'][n][temp]}")
            print(f"  [char | T={temp}] {char_res['samples'][n][temp]}")
        print()


def save_comparison_plot(book: str, word_res: dict, char_res: dict, chars_per_word: float, out_path: Path):
    """Plot word vs char metrics across n and save the figure to disk."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ns = [r["n"] for r in word_res["rows"]]
    w_ppl = [r["test"]["perplexity"] for r in word_res["rows"]]
    c_ppl = [r["test"]["perplexity"] for r in char_res["rows"]]
    w_bpc = [r["test"]["cross_entropy_bits"] / chars_per_word for r in word_res["rows"]]
    c_bpc = [r["test"]["cross_entropy_bits"] for r in char_res["rows"]]
    w_acc = [r["test"]["accuracy"] * 100 for r in word_res["rows"]]
    c_acc = [r["test"]["accuracy"] * 100 for r in char_res["rows"]]
    w_time = [r["t_fit"] + r["test"]["eval_time_s"] for r in word_res["rows"]]
    c_time = [r["t_fit"] + r["test"]["eval_time_s"] for r in char_res["rows"]]

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    fig.suptitle(f"N-gram Model Comparison: word vs char ({book})", fontsize=13)

    ax = axes[0, 0]
    ax.plot(ns, w_ppl, marker="o", label="word")
    ax.plot(ns, c_ppl, marker="s", label="char")
    ax.set_yscale("log")
    ax.set_title("Test Perplexity (log scale, lower is better)")
    ax.set_xlabel("n")
    ax.set_ylabel("Perplexity")
    ax.set_xticks(ns)
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[0, 1]
    ax.plot(ns, w_bpc, marker="o", label="word (est. BPC)")
    ax.plot(ns, c_bpc, marker="s", label="char (BPC)")
    ax.set_title("Normalized Cross-Entropy (bits / char)")
    ax.set_xlabel("n")
    ax.set_ylabel("Bits per character")
    ax.set_xticks(ns)
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[1, 0]
    ax.plot(ns, w_acc, marker="o", label="word")
    ax.plot(ns, c_acc, marker="s", label="char")
    ax.set_title("Next-Token Accuracy (%, higher is better)")
    ax.set_xlabel("n")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks(ns)
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[1, 1]
    ax.plot(ns, w_time, marker="o", label="word")
    ax.plot(ns, c_time, marker="s", label="char")
    ax.set_title("Fit + Eval Time (seconds)")
    ax.set_xlabel("n")
    ax.set_ylabel("Seconds")
    ax.set_xticks(ns)
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved comparison plot to: {out_path}")


def main():
    ap = argparse.ArgumentParser(description="Compare word vs char N-gram models.")
    ap.add_argument("--book", default="alice", help="Book key or Gutenberg URL (default: alice)")
    ap.add_argument("--max-n", type=int, default=4, help="Maximum n-gram order to evaluate (default: 4)")
    ap.add_argument("--batch-size", type=int, default=1024, help="DataLoader batch size (default: 1024)")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Directory for cached book text")
    ap.add_argument("--generate", action="store_true", help="Print generated text samples for both modes")
    ap.add_argument(
        "--plot",
        nargs="?",
        const="auto",
        default=None,
        help="Save comparison charts to PNG (optional output path; defaults to comparison_<book>.png)",
    )
    args = ap.parse_args()

    word_res = evaluate_mode(args.book, "word", args.max_n, args.batch_size, args.data_dir)
    char_res = evaluate_mode(args.book, "char", args.max_n, args.batch_size, args.data_dir)

    chars_per_word = print_dataset_comparison(args.book, word_res, char_res)
    print_mode_comparison_table(word_res, char_res, chars_per_word)
    print_summary(word_res, char_res, chars_per_word)

    if args.generate:
        print_generation_comparison(word_res, char_res)

    if args.plot is not None:
        out_path = (
            Path(__file__).resolve().parent / f"comparison_{args.book}.png"
            if args.plot == "auto"
            else Path(args.plot)
        )
        save_comparison_plot(args.book, word_res, char_res, chars_per_word, out_path)


if __name__ == "__main__":
    main()
