import gzip
import json
import logging
import os

import numpy as np
import tensorflow as tf
import transformers

from ..feature_encoders import encode_as_distribution, encode_as_string
from .utils import encode, enforce_max_sent_per_example, get_model_group

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data")

DATA_FILES = {
    "train": os.path.join(DATA_DIR, "goodreads_balanced-train.json.gz"),
    "val": os.path.join(DATA_DIR, "goodreads_balanced-val.json.gz"),
    "test": os.path.join(DATA_DIR, "goodreads_balanced-test.json.gz"),
}

LABELS_COUNTS = {0: 2110317, 1: 455921}


class GoodreadsSingleDataset:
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
        X, y, genres_list = [], [], []
        with gzip.open(filepath, "rt", encoding="utf-8") as file:
            for line in file:
                review_json = json.loads(line)
                genres = review_json["genres"]
                encoded_genres = encode_as_distribution(genres)
                for label, sentence in review_json["review_sentences"]:
                    X.append(sentence)
                    y.append(float(label))
                    genres_list.append(encoded_genres)

        input_ids = encode(X, self.tokenizer, self.max_length)
        genres_arr = np.array(genres_list, dtype=np.float32)
        y = np.array(y)

        dataset = tf.data.Dataset.from_tensor_slices(
            ({"input_ids": input_ids, "genres": genres_arr}, y)
        )
        return dataset, LABELS_COUNTS


class GoodreadsSingleGenreAppendedDataset:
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
        X, y, genres_list = [], [], []
        with gzip.open(filepath, "rt", encoding="utf-8") as file:
            for line in file:
                review_json = json.loads(line)
                genres = review_json["genres"]
                distribution_encoded = encode_as_distribution(genres)
                string_encoded = encode_as_string(genres)
                for label, sentence in review_json["review_sentences"]:
                    X.append((sentence, string_encoded))
                    y.append(float(label))
                    genres_list.append(distribution_encoded)

        input_ids = encode(X, self.tokenizer, self.max_length)
        genres_arr = np.array(genres_list, dtype=np.float32)
        y = np.array(y)

        dataset = tf.data.Dataset.from_tensor_slices(
            ({"input_ids": input_ids, "genres": genres_arr}, y)
        )
        return dataset, LABELS_COUNTS


class GoodreadsSscDataset:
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

    def process_review(self, review_json):
        raw_sentences, raw_labels = [], []
        for label, sentence in review_json["review_sentences"]:
            raw_labels.append(float(label))
            raw_sentences.append(sentence)

        sentences, labels = [], []
        for (sentences_loop, labels_loop) in enforce_max_sent_per_example(
            raw_sentences, labels=raw_labels, max_sentences=self.max_sentences,
        ):
            sentences.append("[SEP]".join(sentences_loop))
            labels.append(labels_loop)

        input_ids = encode(sentences, self.tokenizer, self.max_length)

        if any([x[self.max_length - 1] != 0 for x in input_ids]):
            input_ids = np.array(input_ids)
            sentences_sums = np.sum(input_ids == self.sep_id, axis=1)
            labels_sums = [len(x) for x in labels]
            for i in range(len(labels)):
                s = sentences_sums[i]
                l = labels_sums[i]
                if s != l:
                    logging.debug(f"[#{i}] Truncating")
                    labels[i] = labels[i][:s]

        indices = tf.where(input_ids == self.sep_id)
        updates = [item for sublist in labels for item in sublist]
        labels_scattered = tf.tensor_scatter_nd_update(
            tf.constant(-1.0, shape=tf.shape(input_ids)), indices, updates
        )
        return input_ids, labels_scattered

    def get_dataset(self, dataset_type):
        filepath = DATA_FILES[dataset_type]
        if not os.path.exists(filepath):
            raise FileNotFoundError(
                f"Dataset file not found: {filepath}\n"
                f"Download it from: https://spoiler-datasets.s3.eu-central-1.amazonaws.com/{os.path.basename(filepath)}"
            )

        dataset = (
            tf.data.TextLineDataset(filepath, compression_type="GZIP")
            .map(
                lambda x: tf.py_function(
                    lambda line: self.process_review(json.loads(line.numpy())),
                    [x], [tf.int32, tf.float32]
                ),
                num_parallel_calls=tf.data.experimental.AUTOTUNE,
            )
            .interleave(
                lambda x, y: tf.data.Dataset.from_tensor_slices((x, y)),
                cycle_length=1,
                num_parallel_calls=tf.data.experimental.AUTOTUNE,
            )
        )
        dataset = dataset.map(lambda x, y: ({"input_ids": x}, y))
        return dataset, LABELS_COUNTS


class GoodreadsSscGenreAppendedDataset:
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

    def process_review(self, review_json):
        raw_sentences, raw_labels = [], []
        for label, sentence in review_json["review_sentences"]:
            raw_labels.append(float(label))
            raw_sentences.append(sentence)

        genres = review_json["genres"]
        genres_encoded = encode_as_string(genres)

        sentences, labels = [], []
        for (sentences_loop, labels_loop) in enforce_max_sent_per_example(
            raw_sentences, labels=raw_labels, max_sentences=self.max_sentences,
        ):
            sentences_sequence = f"[CLS]{'[SEP]'.join(sentences_loop)}[SEP]{genres_encoded}"
            sentences.append(sentences_sequence)
            labels.append(labels_loop)

        input_ids = self.tokenizer(
            sentences,
            return_attention_mask=False,
            return_token_type_ids=False,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            add_special_tokens=False,
        )["input_ids"]
        input_ids = np.array(input_ids)

        if any([x[self.max_length - 1] != 0 for x in input_ids]):
            sentences_sums = np.sum(input_ids == self.sep_id, axis=1)
            labels_sums = [len(x) for x in labels]
            for i in range(len(labels)):
                s = sentences_sums[i]
                l = labels_sums[i]
                if s != l:
                    logging.debug(f"[#{i}] Truncating")
                    labels[i] = labels[i][:s]

        indices = tf.where(input_ids == self.sep_id)
        updates = [item for sublist in labels for item in sublist]
        labels_scattered = tf.tensor_scatter_nd_update(
            tf.constant(-1.0, shape=tf.shape(input_ids)), indices, updates
        )
        return input_ids, labels_scattered

    def get_dataset(self, dataset_type):
        filepath = DATA_FILES[dataset_type]
        if not os.path.exists(filepath):
            raise FileNotFoundError(
                f"Dataset file not found: {filepath}\n"
                f"Download it from: https://spoiler-datasets.s3.eu-central-1.amazonaws.com/{os.path.basename(filepath)}"
            )

        dataset = (
            tf.data.TextLineDataset(filepath, compression_type="GZIP")
            .map(
                lambda x: tf.py_function(
                    lambda line: self.process_review(json.loads(line.numpy())),
                    [x], [tf.int32, tf.float32]
                ),
                num_parallel_calls=tf.data.experimental.AUTOTUNE,
            )
            .interleave(
                lambda x, y: tf.data.Dataset.from_tensor_slices((x, y)),
                cycle_length=1,
                num_parallel_calls=tf.data.experimental.AUTOTUNE,
            )
        )
        dataset = dataset.map(lambda x, y: ({"input_ids": x}, y))
        return dataset, LABELS_COUNTS
