import gzip
import json
import logging
import os

import numpy as np
import tensorflow as tf
import transformers

from .utils import encode, enforce_max_sent_per_example, get_model_group

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data")

DATA_FILES = {
    "train": os.path.join(DATA_DIR, "tvtropes_books-train.json.gz"),
    "val": os.path.join(DATA_DIR, "tvtropes_books-val.json.gz"),
    "test": os.path.join(DATA_DIR, "tvtropes_books-test.json.gz"),
}

LABELS_COUNTS = {0: 442475, 1: 89972}


class TvTropesBookSingleDataset:
    def __init__(self, hparams):
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(
            hparams.model_type, use_fast=True
        )
        self.max_length = hparams.max_length

    def get_dataset(self, dataset_type):
        filepath = DATA_FILES[dataset_type]
        if not os.path.exists(filepath):
            raise FileNotFoundError(
                f"Dataset file not found: {filepath}\n"
                f"Download it from: https://spoiler-datasets.s3.eu-central-1.amazonaws.com/{os.path.basename(filepath)}"
            )
        X = list()
        y = list()
        with gzip.open(filepath) as file:
            for line in file:
                tropes_json = json.loads(line)
                for spoiler, sentence, _ in tropes_json["sentences"]:
                    label = 1.0 if spoiler == True else 0.0
                    X.append(sentence)
                    y.append(label)

        X = {"input_ids": encode(X, self.tokenizer, self.max_length)}
        y = np.array(y)
        dataset = tf.data.Dataset.from_tensor_slices((X, y))
        labels_count = {0: sum(y == 0), 1: sum(y == 1)}
        return dataset, labels_count


class TvTropesBookSscDataset:
    def __init__(self, hparams):
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(
            hparams.model_type, use_fast=True
        )
        self.max_length = hparams.max_length
        self.max_sentences = hparams.max_sentences
        self.model_group = get_model_group(hparams.model_type)
        self.sep_id = self.tokenizer.convert_tokens_to_ids(["[SEP]"])[0]

        if self.model_group not in ("bert_cased", "bert_uncased", "albert", "electra"):
            raise ValueError(
                "This model works only for BERT-like input models with SEP and CLS tokens"
            )

    def get_file_name(self, dataset_type):
        return f"{TvTropesBookSscDataset.__name__}-{self.model_group}-{self.max_length}-{self.max_sentences}-{dataset_type}.tf.gz"

    def process(self, line):
        tropes_json = json.loads(line.numpy())
        raw_sentences, raw_labels = list(), list()
        for label, sentence, _ in tropes_json["sentences"]:
            raw_labels.append(float(label))
            raw_sentences.append(sentence)

        sentences, labels = list(), list()
        for (sentences_loop, labels_loop) in enforce_max_sent_per_example(
            raw_sentences, labels=raw_labels, max_sentences=self.max_sentences,
        ):
            sentences.append("[SEP]".join(sentences_loop))
            labels.append(labels_loop)

        input_ids = encode(sentences, self.tokenizer, self.max_length,)

        if any([x[self.max_length - 1] != 0 for x in input_ids]):
            input_ids = np.array(input_ids)
            sentences_sums = np.sum(input_ids == self.sep_id, axis=1,)
            labels_sums = [len(x) for x in labels]
            for i in range(len(labels)):
                s = sentences_sums[i]
                l = labels_sums[i]
                if s != l:
                    logging.debug(f"[#{i}] Truncating. Original:\n {sentences[i]}")
                    labels[i] = labels[i][:s]
        indices = tf.where(input_ids == self.sep_id)
        updates = [item for sublist in labels for item in sublist]
        labels_scattered = tf.tensor_scatter_nd_update(
            tf.constant(-1.0, shape=tf.shape(input_ids)), indices, updates
        )

        return input_ids, labels_scattered

    def get_dataset(self, dataset_type):
        """Load from local .json.gz, tokenize on the fly, return tf.data.Dataset."""
        filepath = DATA_FILES[dataset_type]
        if not os.path.exists(filepath):
            raise FileNotFoundError(
                f"Dataset file not found: {filepath}\n"
                f"Download it from: https://spoiler-datasets.s3.eu-central-1.amazonaws.com/{os.path.basename(filepath)}"
            )

        dataset = (
            tf.data.TextLineDataset(filepath, compression_type="GZIP")
            .map(
                lambda x: tf.py_function(self.process, [x], [tf.int32, tf.float32]),
                num_parallel_calls=tf.data.experimental.AUTOTUNE,
            )
            .interleave(
                lambda x, y: tf.data.Dataset.from_tensor_slices((x, y)),
                cycle_length=1,
                num_parallel_calls=tf.data.experimental.AUTOTUNE,
            )
        )

        # Wrap input_ids in dict for model compatibility
        dataset = dataset.map(lambda x, y: ({"input_ids": x}, y))

        return dataset, LABELS_COUNTS
