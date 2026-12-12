"""
N-gram model with counting and add-one smoothing + quality statistics.

Uses loaders from book_data.py:  batch = (context[B, n-1], target[B]).

    p(w | ctx) = (count(ctx, w) + 1) / (count(ctx) + V)

Run:
    python ngram_model.py --book alice --mode word --max-n 4
"""
import argparse
import math
import random
import time
from collections import Counter, defaultdict

from book_data import build_data


class NGramModel:
    def __init__(self, n: int, vocab_size: int):
        self.n, self.V = n, vocab_size
        self.counts = defaultdict(Counter)  # ctx(tuple) -> Counter(next_id)
        self.totals = Counter()             # ctx(tuple) -> how many times ctx was seen
        self.n_train = 0
        self._cache = {}                    # ctx -> (sum p^2, argmax id)

    
    def fit(self, loader):
        for ctx, tgt in loader:
            for c, w in zip(ctx.tolist(), tgt.tolist()):
                c = tuple(c)
                self.counts[c][w] += 1
                self.totals[c] += 1
                self.n_train += 1
        self._cache.clear()
        return self

    
    def prob(self, ctx: tuple, w: int) -> float:
        row = self.counts.get(ctx)
        c = row.get(w, 0) if row else 0
        return (c + 1) / (self.totals.get(ctx, 0) + self.V)

    def _ctx_stats(self, ctx: tuple):
        
        if ctx not in self._cache:
            row = self.counts.get(ctx, {})
            denom = self.totals.get(ctx, 0) + self.V
            # seen words: (c+1)^2, unseen: 1^2 each
            s = sum((c + 1) ** 2 for c in row.values()) + (self.V - len(row))
            best = max(row, key=row.get) if row else None
            self._cache[ctx] = (s / denom ** 2, best)
        return self._cache[ctx]

    
    def evaluate(self, loader) -> dict:
        """
        cross-entropy (bits/token), perplexity = 2^H,
        MSE = average Σ_w (p(w) - 1[w=target])^2  (Breyer's estimate),
        accuracy = the proportion of tokens where argmax p matched the true value.
        """
        t0 = time.perf_counter()
        nll = brier = 0.0
        hits = N = 0
        for ctx, tgt in loader:
            for c, w in zip(ctx.tolist(), tgt.tolist()):
                c = tuple(c)
                p = self.prob(c, w)
                sum_sq, best = self._ctx_stats(c)
                nll -= math.log2(p)
                brier += sum_sq - 2 * p + 1
                hits += best == w
                N += 1
        H = nll / N
        mse = brier / N
        return {
            "tokens": N,
            "cross_entropy_bits": H,
            "perplexity": 2 ** H,
            "mse": mse,
            "rmse": math.sqrt(mse),
            "accuracy": hits / N,
            "eval_time_s": time.perf_counter() - t0,
        }

   
    def generate(self, seed: list, length: int, temperature: float = 1.0,
                 rng: random.Random | None = None) -> list:
        assert len(seed) >= self.n - 1, "seed shorter than context"
        rng = rng or random
        out = list(seed)
        for _ in range(length):
            ctx = tuple(out[len(out) - (self.n - 1):]) if self.n > 1 else ()
            weights = [1.0] * self.V                     # add-one
            for w, c in self.counts.get(ctx, {}).items():
                weights[w] += c
            weights = [x ** (1.0 / temperature) for x in weights]
            weights[0] = 0.0                             # id 0 = <unk>, not generating
            out.append(rng.choices(range(self.V), weights=weights)[0])
        return out



def run(book="alice", mode="word", max_n=4, batch_size=1024, generate=False):
    rows = []
    for n in range(1, max_n + 1):
        t0 = time.perf_counter()
        train_loader, test_loader, vocab, info = build_data(
            book, mode=mode, n=n, batch_size=batch_size)
        t_data = time.perf_counter() - t0

        if n == 1:
            V = len(vocab)
            print(f"Book: {book} | mode: {mode} | tokens: {info['tokens']:,} "
                  f"(train {info['train']:,} / test {info['test']:,}) | "
                  f"vocabulary V = {V:,} | OOV in test: {info['test_oov_rate']:.2%}")
            print(f"Baseline (uniform): perplexity = {V}, "
                  f"cross-entropy = {math.log2(V):.3f} bits, "
                  f"MSE = {1 - 1 / V:.4f}\n")

        model = NGramModel(n, len(vocab))
        t0 = time.perf_counter()
        model.fit(train_loader)
        t_fit = time.perf_counter() - t0

        train_m, test_m = model.evaluate(train_loader), model.evaluate(test_loader)
        rows.append({"n": n, "contexts": len(model.counts), "t_data": t_data,
                     "t_fit": t_fit, "train": train_m, "test": test_m})

        if generate and n >= 2:
            sep = " " if mode == "word" else ""
            seed = list(random.choice(list(model.counts)))
            for T in (0.5, 1.0, 2.0):
                toks = vocab.decode(model.generate(seed, 30, T))
                print(f"[n={n}, T={T}] {sep.join(toks)}")
            print()

    header = (f"{'n':>2} | {'contexts':>10} | {'PPL train':>10} | {'PPL test':>10} | "
              f"{'CE test, bits':>12} | {'MSE test':>8} | {'RMSE':>6} | {'acc':>6} | "
              f"{'fit, s':>7} | {'eval, s':>7}")
    print(header)
    print("-" * len(header))
    for r in rows:
        tr, te = r["train"], r["test"]
        print(f"{r['n']:>2} | {r['contexts']:>10,} | {tr['perplexity']:>10.1f} | "
              f"{te['perplexity']:>10.1f} | {te['cross_entropy_bits']:>12.3f} | "
              f"{te['mse']:>8.4f} | {te['rmse']:>6.4f} | {te['accuracy']:>6.2%} | "
              f"{r['t_fit']:>7.2f} | {te['eval_time_s']:>7.2f}")
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--book", default="alice")
    ap.add_argument("--mode", choices=["word", "char"], default="word")
    ap.add_argument("--max-n", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--generate", action="store_true")
    a = ap.parse_args()
    run(a.book, a.mode, a.max_n, a.batch_size, a.generate)