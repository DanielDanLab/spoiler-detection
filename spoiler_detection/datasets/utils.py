
import os, hashlib, urllib.request

def cached_path(url):
    cache_dir = os.path.join(os.path.expanduser('~'), '.cache', 'spoiler_datasets')
    os.makedirs(cache_dir, exist_ok=True)
    filename = hashlib.md5(url.encode()).hexdigest() + '_' + url.split('/')[-1]
    filepath = os.path.join(cache_dir, filename)
    if not os.path.exists(filepath):
        print(f'Downloading {url}...')
        urllib.request.urlretrieve(url, filepath)
        print(f'Saved to {filepath}')
    return filepath

import numpy as np


def get_model_group(model_type):
    if model_type.startswith("bert"):
        name_split = model_type.split("-")
        return f"{name_split[0]}_{name_split[2]}"

    model_group = model_type.split("-")[0]

    dash_sep = model_type.find("/")
    if dash_sep:
        model_group = model_group[dash_sep + 1 :]

    return model_group


def encode(texts, tokenizer, max_length=512):
    input_ids = tokenizer(
        texts,
        return_attention_mask=False,
        return_token_type_ids=False,
        padding="max_length",
        truncation=True,
        max_length=max_length,
    )["input_ids"]

    return np.array(input_ids)


def enforce_max_sent_per_example(sentences, labels, max_sentences=1):
    assert len(sentences) == len(labels)

    chunks = (
        len(sentences) // max_sentences
        if len(sentences) % max_sentences == 0
        else len(sentences) // max_sentences + 1
    )
    return zip(np.array_split(sentences, chunks), np.array_split(labels, chunks))
