from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
from datasets import load_dataset, load_dataset_builder, get_dataset_split_names, Dataset
import numpy as np
import sys
import os
import math
import torch
from torch import nn
import torch.nn.functional as F
from dataclasses import dataclass

device = "cuda" if torch.cuda.is_available() else "cpu"
print(torch.cuda.is_available())
torch.manual_seed(42)

EOT = 0  


@dataclass
class Config:
    vocab_size: int = 8192
    block_size: int = 512
    n_layer: int = 8
    n_head: int = 8
    attention_dim: int = 512
    mlp_dim: int = 1536
    train_batch_size: int = 32


def get_rope_cos_sin(cfg, base=10000):
    head_size = cfg.attention_dim // cfg.n_head
    speeds = base ** (-torch.arange(0, head_size, 2) / head_size)
    positions = torch.arange(cfg.block_size)
    angles = torch.outer(positions, speeds)
    return angles.cos(), angles.sin()


def rope(x, cos, sin):
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.stack((
        x1 * cos - x2 * sin,
        x1 * sin + x2 * cos
    ), dim=-1)
    return out.flatten(-2).type_as(x)


class Attention(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        head_size = cfg.attention_dim // cfg.n_head
        self.qkv = nn.Linear(cfg.attention_dim, 3 * cfg.attention_dim, bias=False)
        self.proj = nn.Linear(cfg.attention_dim, cfg.attention_dim, bias=False)

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(self.cfg.attention_dim, dim=-1)
        q, k, v = [
            m.view(B, T, self.cfg.n_head, -1).transpose(1, 2)
            for m in (q, k, v)
        ]
        q, k = rope(q, cos, sin), rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).reshape(B, T, self.cfg.attention_dim)
        return self.proj(y)


class MLP(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.gate = nn.Linear(cfg.attention_dim, cfg.mlp_dim, bias=False)
        self.up = nn.Linear(cfg.attention_dim, cfg.mlp_dim, bias=False)
        self.down = nn.Linear(cfg.mlp_dim, cfg.attention_dim, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.attention = Attention(cfg)
        self.mlp = MLP(cfg)
        self.norm1 = nn.RMSNorm(cfg.attention_dim)
        self.norm2 = nn.RMSNorm(cfg.attention_dim)

    def forward(self, x, cos, sin):
        x = x + self.attention(self.norm1(x), cos, sin)
        x = x + self.mlp(self.norm2(x))
        return x


class ToyLLM(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.attention_dim)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.norm = nn.RMSNorm(cfg.attention_dim)
        self.head = nn.Linear(cfg.attention_dim, cfg.vocab_size, bias=False)
        self.head.weight = self.embedding.weight
        cos, sin = get_rope_cos_sin(cfg)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, idx, targets=None):
        x = self.embedding(idx)
        cos = self.cos[:x.size(1)]
        sin = self.sin[:x.size(1)]
        for block in self.blocks:
            x = block(x, cos, sin)
        logits = self.head(self.norm(x))
        if targets is None:
            return logits
        return F.cross_entropy(
            logits.reshape(-1, self.cfg.vocab_size),
            targets.reshape(-1),
            ignore_index=-1
        )


def get_tokenizer():
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    return tokenizer


def get_trainer(vocab_size):
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["<|endoftext|>", "<|user|>", "<|assistant|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
    )
    return trainer


def get_dataset(dataset_name: str):
    ds_builder = load_dataset_builder(dataset_name)
    print(ds_builder.info.description)
    print(ds_builder.info.features)
    dataset = load_dataset(dataset_name)
    splits = get_dataset_split_names(dataset_name)
    return dataset, splits


def batch_iterator(dataset: Dataset, batch_size: int = 1000):
    tok_dataset = dataset.select_columns("text")
    for batch in tok_dataset.iter(batch_size=batch_size):
        yield batch["text"]


def train_tokenizer(tokenizer, trainer, dataset, tokenizer_file="tokenizer.json"):
    tokenizer.train_from_iterator(batch_iterator(dataset), trainer=trainer)
    tokenizer.save(tokenizer_file)
    return tokenizer


def encode_to_bin(dataset, tokenizer, bin_file="train.bin"):
    eos_token_id = tokenizer.token_to_id("<|endoftext|>")
    with open(bin_file, "wb") as f:
        for batch in batch_iterator(dataset):
            ids = [
                token_id
                for text in batch
                for token_id in (tokenizer.encode(text).ids + [eos_token_id])
            ]
            np.array(ids, dtype=np.uint16).tofile(f)


def get_batch(data, cfg):
    """data is a numpy memmap of uint16 token ids."""
    max_start = len(data) - cfg.block_size - 1
    starting_points = torch.randint(0, max_start, (cfg.train_batch_size,)).tolist()
    batch = torch.stack([
        torch.from_numpy(data[i:i + cfg.block_size + 1].astype(np.int64))
        for i in starting_points
    ])
    x, y = batch[:, :-1], batch[:, 1:]
    return x.to(device), y.to(device)


def lr_at(step, n_steps=20000, cutoff=1000, max_lr=1e-3, min_lr=1e-4):
    if step < cutoff:
        return max_lr * (step + 1) / cutoff
    p = (step - cutoff) / (n_steps - cutoff)
    cos = 0.5 * (1 + math.cos(math.pi * p))
    return min_lr + (max_lr - min_lr) * cos


@torch.no_grad()
def infer(model, idx, max_new, context_window=512, temperature=0.8, topk=50):
    model.eval()
    for _ in range(max_new):
        logits = model(idx[:, -context_window:])[:, -1, :] / temperature
        topk_cutoff = torch.topk(logits, topk).values[:, [-1]]
        logits[logits < topk_cutoff] = float("-inf")
        sampled_token = torch.multinomial(logits.softmax(-1), 1)
        idx = torch.cat([idx, sampled_token], dim=1)
        if sampled_token.item() == EOT:
            break
    model.train()
    return idx


@torch.no_grad()
def val_loss(model, val_data, n=50, cfg=None):
    if cfg is None:
        cfg = model.cfg
    model.eval()
    total = 0.0
    for _ in range(n):
        x, y = get_batch(val_data, cfg)
        with torch.autocast(device_type=device, dtype=torch.bfloat16):
            total += model(x, y).item()
    model.train()
    return total / n


def train_loop(model, train_data, cfg, n_steps=20000, accumulator=2):
    decay = [p for p in model.parameters() if p.dim() >= 2]
    other = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1},
         {"params": other, "weight_decay": 0.0}],
        lr=1e-3, betas=(0.9, 0.95)
    )
    for step in range(n_steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, n_steps=n_steps)
        for _ in range(accumulator):
            x, y = get_batch(train_data, cfg)
            with torch.autocast(device_type=device, dtype=torch.bfloat16):
                loss = model(x, y) / accumulator
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % 100 == 0:
            print(f"step {step:5d} | loss: {loss.item() * accumulator:.4f}")


def main():
    global EOT

    dataset_name = "roneneldan/TinyStories"
    tokenizer_file = "tokenizer.json"
    train_ids_file = "train.bin"
    val_ids_file = "val.bin"

    cfg = Config()


    dataset, splits = get_dataset(dataset_name=dataset_name)
    print(f"Splits: {splits}")


    trainer = get_trainer(cfg.vocab_size)
    if os.path.exists(tokenizer_file):
        print("Tokenizer already exists, loading...")
        tokenizer = Tokenizer.from_file(tokenizer_file)
    else:
        print("Training new tokenizer...")
        tokenizer = get_tokenizer()
        if "train" in splits:
            tokenizer = train_tokenizer(tokenizer, trainer, dataset["train"], tokenizer_file)
        else:
            print("No train split found.")
            return 1

    EOT = tokenizer.token_to_id("<|endoftext|>")
    print(f"EOT token id: {EOT}")


    if not os.path.exists(train_ids_file):
        if "train" in splits:
            print("Encoding training data to bin...")
            encode_to_bin(dataset["train"], tokenizer, bin_file=train_ids_file)
        else:
            print("No train split.")
            return 1

    if not os.path.exists(val_ids_file):
        if "validation" in splits:
            print("Encoding validation data to bin...")
            encode_to_bin(dataset["validation"], tokenizer, bin_file=val_ids_file)
        elif "test" in splits:
            print("No validation split; using test split for val.")
            encode_to_bin(dataset["test"], tokenizer, bin_file=val_ids_file)
        else:
            print("No validation/test split found.")
            return 1

    train_data = np.memmap(train_ids_file, dtype=np.uint16)
    val_data = np.memmap(val_ids_file, dtype=np.uint16)
    print(f"Train tokens: {len(train_data):,} | Val tokens: {len(val_data):,}")


    model = ToyLLM(cfg).to(device)
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters")
    if device == "cuda":
        model = torch.compile(model)


    print("Starting training...")
    train_loop(model, train_data, cfg, n_steps=20000)

    torch.save(model.state_dict(), "toyllm.pt")
    vl = val_loss(model, val_data, n=20, cfg=cfg)
    print(f"Val loss: {vl:.4f}")


    prompt = "Once upon a time"
    prompt_ids = tokenizer.encode(prompt).ids
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    generated = infer(model, idx, max_new=100)

    print(f"\nPrompt: {prompt}")
    print(f"Generated: {tokenizer.decode(generated[0].tolist(), skip_special_tokens=True)}")

    return 0


if __name__ == "__main__":
    sys.exit(main())   