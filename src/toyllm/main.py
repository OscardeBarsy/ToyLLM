from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
from datasets import load_dataset, load_dataset_builder, get_dataset_split_names, Dataset
import numpy as np
import sys
import os
import torch
from torch import nn

device = "cuda" if torch.cuda.is_available() else "mps"


class ToyLLM(nn.Module)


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


def get_train_batch(train_data, block_size, train_batch_size):
    starting_points = torch.randint(len(train_data) - block_size -1, (train_batch_size,)).tolist()
    batch = torch.stack([torch.from_numpy(data[i : i + block_size + 1].astype(np.int64)) for i in starting_points])
    x, y = batch[:, :-1], batch[:, 1:]
    return x, y


def main():

    vocab_size = 8192
    block_size = 512 
    n_layer = 8
    n_head = 8
    d_model = 512
    train_batch_size = 32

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
        
    train_data = np.memmap(ids_file, dtype = np.uint16)

    print(dataset)

    return 0



if __name__ == '__main__':
    sys.exit(main())
