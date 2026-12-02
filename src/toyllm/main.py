from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
from datasets import load_dataset, load_dataset_builder, get_dataset_split_names, Dataset
import numpy as np
import sys
import os
import torch
from torch import nn
import torch.nn.functional as F   

device = "cuda" if torch.cuda.is_available() else "mps"
torch.manual_seed(42)



@dataclass
class Config:
    vocab_size: int = 8192
    block_size: int = 512  
    n_layer: int = 8
    n_head: int = 8
    attention_dim: int = 512 
    mlp_dim: int = 1536
    train_batch_size: int = 32


def get_rope_cos_sin(cfg, base = 10000):
    head_size = cfg.attention_dim // cfg.n_head
    speeds = base ** (-torch.arange(0, self.head_size, 2) / self.head_size)
    positions = torch.arange(self.cfg.model_dim)
    angles = torch.outer(positions, speeds)
    return angles.cos(), angles.sin()

def rope(x, cos, sin):
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.stack((
        x1 *cos - x2 * sin,
        x1 * sin + x2 *cos
    ), dim=-1)
    return out.flatten(-2).type_as(x)

class Attention(nn.Module):
    def __init__(self, cfg: Config):
        super.__init__()
        self.cfg = cfg


    def forward(self, x, cos, sin):
        q, k , v = self.qkv(x).split(self.cfg.model_dim, dim = -1)
        q, k , v = [
            matrix.view(self.cfg.train_batch_size, self.cfg.block_size, self.cfg.n_head, -1).transpose(1, 2) 
            for matrix in (q, k, v)
            ]
        q, k = rope(q, cos, sin), rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k , v, is_causal=True)
        y = y.transpose(1,2).reshape(self.cfg.train_batch_size, self.cfg.block_size, self.cfg.model_dim)

        return self.proj(y)

class MLP(nn.Module):
    def __init__(self, cfg: Config):
        super.__init__()
        self.cfg = cfg
        self.gate = nn.Linear(self.cfg.attention_dim, self.cfg.mlp_dim, bias=False)
        self.up = nn.Linear(self.cfg.attention_dim, self.cfg.mlp_dim, bias=False)
        self.down = nn.Linear(self.cfg.mlp_dim, self.cfg.attention_dim, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))

class Block(nn.Module):
    def __init__(self, cfg: Config):
        super.__init__()
        self.cfg = cfg
        self.attention = Attention(cfg=cfg)
        self.mlp = MLP(cfg=cfg)
        self.norm1 = nn.RMSNorm(cfg.attention_dim)
        self.norm2 = nn.RMSNorm(cfg.attention_dim)

    def forward(self, x, cos, sin):
        x = x + self.attention(self.norm1(x), cos, sin)
        x = x + self.mlp(self.norm2(x))

        return x


class ToyLLM(nn.Module):
    def __init__(self, cfg: Config):
        super.__init__()
        self.cfg = cfg
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.attention_dim)
        self.blocks = nn.ModuleList(
            [Block(cfg=cfg) for _ in range(cfg.n_layer)]
        )
        self.norm = nn.RMSNorm(cfg.attention_dim)
        self.head = nn.Linear(cfg.attention_dim, cfg.vocab_size, bias=False)
        self.head.weight = self.embedding.weight
        cos, sin = get_rope_cos_sin(cfg=cfg)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self.__init__)

    def forward(self, idx, targets=None):
        x = self.embedding(idx)
        for block in self.blocks:
            x = block(x, self.cos[:self.cfg.attention_dim], self.sin[:self.cfg.attention_dim])
        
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

    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False
    )

    tokenizer.decoder = decoders.ByteLevel()
    return tokenizer

def get_trainer(vocab_size):
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=[
            "<|endoftext|>",
            "<|user|>",
            "<|assistant|>"
        ],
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

def batch_iterator(dataset: Dataset, batch_size: int =1000):
    tok_dataset = dataset.select_columns("text")
    for batch in tok_dataset.iter(batch_size):
        yield batch["text"]

def train_tokenizer(tokenizer: Tokenizer, trainer: trainers.BpeTrainer, dataset: Dataset, tokenizer_file: str = "tokenizer.json"):

    
    tokenizer.train_from_iterator(batch_iterator(dataset=dataset), trainer=trainer)
    tokenizer.save(tokenizer_file)
    return tokenizer

def encode_to_bin(dataset, tokenizer: Tokenizer, bin_file = "train.bin"):
    eos_token_id = tokenizer.token_to_id("<|endoftext|>")
    with open(bin_file, "wb") as file:
        for batch in batch_iterator(dataset):
            ids = [
                token_id 
                for text in batch 
                for token_id in (tokenizer.encode(text).ids + [eos_token_id])
            ]
            np.array(ids, dtype=np.uint16).tofile(file)

        
def infer(model, idx, max_new, context_window = 512, temperature = 0.8, topk = 50):

    for _ in range(max_new):
        logits = model(idx[:, -context_window:])[:, -1, :] / temperature
        topk_cutoff = torch.topk(logits, 50).values[:, [-1]]
        logits[logits < topk_cutoff] = float("-inf")
        sampled_token = torch.multinomial(logits.softmax(-1), 1)
        idx = torch.cat([idx, sampled_token], dim=1)
        if sampled_token.item() == EOT:
            break

def get_batch(data, split, cfg):
    data = data[split]
    starting_points = torch.randint(len(data) - cfg.block_size -1, (cfg.train_batch_size,)).tolist()
    batch = torch.stack([torch.from_numpy(data[i : i + cfg.block_size + 1].astype(np.int64)) for i in starting_points])
    x, y = batch[:, :-1], batch[:, 1:]
    return x, y


def lr_at(step, n_steps = 20000, cutoff = 1000, max_lr=1e-3, min_lr=1e-4):
    if step < cutoff:
        return max_lr* (step + 1) / cutoff
    p = (step - cutoff) / (n_steps - cutoff)
    cos = 0.5 * (1 + math.cos(math.pi * p))
    return min_lr + (max_lr - min_lr) * cos





@torch.no_grad()
def infer(model, idx, max_new, context_window = 512, temperature = 0.8, topk = 50):

    for _ in range(max_new):
        logits = model(idx[:, -context_window:])[:, -1, :] / temperature
        topk_cutoff = torch.topk(logits, 50).values[:, [-1]]
        logits[logits < topk_cutoff] = float("-inf")
        sampled_token = torch.multinomial(logits.softmax(-1), 1)
        idx = torch.cat([idx, sampled_token], dim=1)
        if sampled_token.item() == EOT:
            break
    return idx


@torch.no_grad()
def val_loss(model, data, n = 50):

    model.eval()
    total = 0.0
    for _ in range(n):
        x, y = get_batch(data, validation, model.cfg)
        with torch.autocast(device_type=device, dtype=torch.bfloat16):
            total += model(x, y).item()
    model.train()
    return total/n


def example(tokenizer, prompt, story):
    p = [U] + tokenizer.encode(prompt).ids + [A]
    r = tokenizer.encode(story).ids + [EOT]
    ids, labels = p + r, [-1] * len(p) + r
    return ids[:-1], labels[1:]


def train_loop(model, train_data, cfg, n_steps = 20000, accumulator = 2):
    decay = [p for p in model.parameters() if p.dim() >= 2]
    other = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1},
        {"params": other, "weight_decay":0.0}],
        lr = 1e-3, betas = (0.9, 0.95)
    )
    for step in range(n_steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        for _ in range(accumulator):
            x, y = get_train_batch(train_data, cfg.block_size, cfg.train_batch_size)
            with torch.autocast(device_type=device, dtype=torch.bfloat16):
                loss = model(x, y) / accumulator
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)


def main():

    dataset_name = "roneneldan/TinyStories"
    tokenizer_file = "tokenizer.json"
    ids_file = "train.bin"

    dataset, splits = get_dataset(dataset_name=dataset_name)
    trainer = get_trainer(vocab_size)

    if os.path.exists(tokenizer_file):
        print("tokenizer already exists")
        tokenizer = Tokenizer.from_file(tokenizer_file)
    else:
        print("tokenizer file not found, training new tokenizer")
        tokenizer = get_tokenizer()
        if "train" in splits:
            tokenizer = train_tokenizer(tokenizer=tokenizer, trainer=trainer, dataset=dataset["train"], tokenizer_file=tokenizer_file)
        else:
            print("No train set in data set")

    if os.path.exists(ids_file):
        print("ids file already exists")
    else:
        if "train" in splits:
            encode_to_bin(dataset["train"], tokenizer, bin_file=ids_file)
        else:
            print("No train set in data set")
        if "validation" in splits:
            encode_to_bin(dataset["validation"], tokenizer, bin_file=ids_file)
        else:
            print("No validation set in data set")
        
    train_data = np.memmap(ids_file, dtype = np.uint16)


    cfg = Config()
    model = ToyLLM(cfg=cfg).to(device)
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters")
    model = torch.compile(model) if device == "cuda" else model 

    print(dataset)

    return 0



if __name__ == '__main__':
    sys.exit(main())
