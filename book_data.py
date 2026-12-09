"""
Two tokenization modes are supported:
  - "word": words (plus punctuation marks as separate tokens)
  - "char": letters (for the bonus task)

    download_book - Downloads the book (if it's not already on the disk) and returns the text.
    strip_guttenberg - Removes the Project Gutenberg license header and footer.
    normalize - Lowercase letters, consistent use of quotation marks, and removal of extra spaces.
    split_train_test - Split by position: the first 90% for training, the last 10% for testing.
                        The tokens must not be shuffled randomly: n-grams must remain
                        valid sequences, and the test set must not overlap with the training set.
    class Vocab - builds only with train data
    class NGramDatatset - A sliding window of length n over the stream id.
                            Element: (context, target), where context is the previous n-1 tokens
                            (an empty tensor for n=1), and target is the next token.

    build_data - Returns (train_loader, test_loader, vocab, info).
    
"""


import re
import urllib.request
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset


BOOKS = {
    "alice": "https://gutenberg.pglaf.org/1/11/11-0.txt",
    "looking_glass": "https://gutenberg.pglaf.org/1/12/12-0.txt",
    "frankenstein": "https://gutenberg.pglaf.org/8/84/84-0.txt",
    "pride_prejudice": "https://gutenberg.pglaf.org/1/3/4/1342/1342-0.txt",
    "sherlock": "https://gutenberg.pglaf.org/1/6/6/1661/1661-0.txt",
    "moby_dick": "https://gutenberg.pglaf.org/2/7/0/2701/2701-0.txt",
}

UNK, BOS, EOS = "<unk>", "<bos>", "<eos>"



def download_book(url: str, path: str | Path) -> str:
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as r:
            path.write_bytes(r.read())
    return path.read_text(encoding="utf-8-sig", errors="ignore")


def strip_gutenberg(text: str) -> str:
    
    start = re.search(r"\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG.*?\*\*\*", text)
    end = re.search(r"\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG.*?\*\*\*", text)
    if end:
        text = text[: end.start()]
    if start:
        text = text[start.end():]
    return text.strip()


def normalize(text: str) -> str:
    
    text = text.lower()
    text = (text.replace("\u2019", "'").replace("\u2018", "'")
                .replace("\u201c", '"').replace("\u201d", '"')
                .replace("_", ""))
    return re.sub(r"\s+", " ", text).strip()



def tokenize(text: str, mode: str = "word") -> list[str]:
    if mode == "word":
        return re.findall(r"[a-z]+(?:'[a-z]+)?|[.,;:!?]", text)
    if mode == "char":
        return list(text)
    raise ValueError(f"unknown mode: {mode}")


def split_train_test(tokens: list[str], train_frac: float = 0.9):
    cut = int(len(tokens) * train_frac)
    return tokens[:cut], tokens[cut:]



class Vocab:
    def __init__(self, train_tokens: list[str], min_freq: int = 1):
        counts = Counter(train_tokens)
        self.itos = [UNK] + sorted(t for t, c in counts.items() if c >= min_freq)
        self.stoi = {t: i for i, t in enumerate(self.itos)}
        self.unk_id = 0

    def __len__(self):
        return len(self.itos)

    def encode(self, tokens: list[str]) -> torch.Tensor:
        return torch.tensor([self.stoi.get(t, self.unk_id) for t in tokens],
                            dtype=torch.long)

    def decode(self, ids) -> list[str]:
        return [self.itos[int(i)] for i in ids]



class NGramDataset(Dataset):
    def __init__(self, ids: torch.Tensor, n: int):
        assert n >= 1
        self.ids, self.n = ids, n

    def __len__(self):
        return max(0, len(self.ids) - self.n + 1)

    def __getitem__(self, i):
        window = self.ids[i: i + self.n]
        return window[:-1], window[-1]



def build_data(book: str = "alice", mode: str = "word", n: int = 3,
               train_frac: float = 0.9, batch_size: int = 256,
               data_dir: str = "data", min_freq: int = 1):
    
    url = BOOKS.get(book, book)
    raw = download_book(url, Path(data_dir) / f"{book}.txt")
    text = normalize(strip_gutenberg(raw))

    tokens = tokenize(text, mode)
    train_tok, test_tok = split_train_test(tokens, train_frac)

    vocab = Vocab(train_tok, min_freq)
    train_ids, test_ids = vocab.encode(train_tok), vocab.encode(test_tok)

    train_ds, test_ds = NGramDataset(train_ids, n), NGramDataset(test_ids, n)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    oov = (test_ids == vocab.unk_id).float().mean().item()
    info = {"tokens": len(tokens), "train": len(train_tok), "test": len(test_tok),
            "vocab": len(vocab), "test_oov_rate": oov}
    return train_loader, test_loader, vocab, info


if __name__ == "__main__":
    for mode in ("word", "char"):
        tr, te, vocab, info = build_data("alice", mode=mode, n=3)
        ctx, tgt = next(iter(tr))
        print(f"[{mode}] {info}")
        print(f"  batch: context {tuple(ctx.shape)}, target {tuple(tgt.shape)}")
        print("  example:", vocab.decode(ctx[0]), "->", vocab.decode([tgt[0]]))