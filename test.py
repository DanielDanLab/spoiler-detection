import os
# Transformers TensorFlow models in this stack require legacy tf-keras.
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import gzip
import hashlib
import json
import math
import warnings
from argparse import ArgumentParser

import numpy as np
import tensorflow as tf
try:
    import tensorflow_addons as tfa
except ImportError:
    tfa = None
import transformers
import wandb
from tqdm import tqdm
try:
    from wandb.keras import WandbCallback
except ImportError:
    from wandb.integration.keras import WandbCallback

from spoiler_detection import WeightedBinaryCrossEntropy, create_optimizer
from spoiler_detection.datasets import (
    GoodreadsSingleDataset,
    GoodreadsSingleGenreAppendedDataset,
    GoodreadsSscDataset,
    GoodreadsSscGenreAppendedDataset,
    TvTropesBookSingleDataset,
    TvTropesBookSscDataset,
    TvTropesMovieSingleDataset,
)
from spoiler_detection.models import PooledModel, SequenceModel, SscModel

MODELS = {
    "SequenceModel": SequenceModel,
    "PooledModel": PooledModel,
    "SscModel": SscModel,
}

DATASETS = {
    "GoodreadsSingleDataset": GoodreadsSingleDataset,
    "GoodreadsSingleGenreAppendedDataset": GoodreadsSingleGenreAppendedDataset,
    "GoodreadsSscDataset": GoodreadsSscDataset,
    "GoodreadsSscGenreAppendedDataset": GoodreadsSscGenreAppendedDataset,
    "TvTropesMovieSingleDataset": TvTropesMovieSingleDataset,
    "TvTropesBookSingleDataset": TvTropesBookSingleDataset,
    "TvTropesBookSscDataset": TvTropesBookSscDataset,
}


def main(args):
    tf.random.set_seed(args.seed)
    np.random.seed(args.seed)
    warnings.simplefilter("ignore")

    dataset = DATASETS[args.dataset_name](hparams=args)

    try:
        tpu = tf.distribute.cluster_resolver.TPUClusterResolver()
        print("Running on TPU")
    except ValueError:
        tpu = None
    strategy = tf.distribute.get_strategy()
    if tpu:
        tf.config.experimental_connect_to_cluster(tpu)
        tf.tpu.experimental.initialize_tpu_system(tpu)
        strategy = tf.distribute.experimental.TPUStrategy(tpu)

    test_dataset_raw, _ = dataset.get_dataset("test")

    test_dataset = test_dataset_raw.batch(args.batch_size).prefetch(
        tf.data.experimental.AUTOTUNE
    )

    with strategy.scope():
        model = MODELS[args.model_name](hparams=args, output_bias=0)

        optimizer = create_optimizer(args.learning_rate, 0, 0)
        loss = (None,)
        if args.loss == "bce":
            loss = tf.keras.losses.BinaryCrossentropy(name="loss")
        elif args.loss == "wbce":
            loss = WeightedBinaryCrossEntropy(pos_weight=1, name="loss")
        elif args.loss == "focal":
            if tfa is not None:
                loss = (
                    tfa.losses.SigmoidFocalCrossEntropy(
                        alpha=0.25,
                        gamma=2.0,
                        name="loss",
                        reduction=tf.keras.losses.Reduction.AUTO,
                    ),
                )
            else:
                loss = tf.keras.losses.BinaryFocalCrossentropy(
                    alpha=0.25,
                    gamma=2.0,
                    name="loss",
                )

        metrics = [
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.AUC(name="pr_auc", curve="PR"),
            tf.keras.metrics.BinaryAccuracy(name="acc"),
            tf.keras.metrics.TruePositives(name="tp"),
            tf.keras.metrics.FalsePositives(name="fp"),
            tf.keras.metrics.TrueNegatives(name="tn"),
            tf.keras.metrics.FalseNegatives(name="fn"),
        ]
        if tfa is not None:
            metrics.insert(3, tfa.metrics.F1Score(num_classes=1, name="f1", threshold=0.5))
        else:
            metrics.insert(3, tf.keras.metrics.F1Score(name="f1", threshold=0.5))

        model.compile(
            optimizer,
            loss=loss,
            metrics=metrics,
        )
    # Force model build by running a forward pass through __call__
    for sample_batch in test_dataset.take(1):
        model(sample_batch[0], training=False)
        break
    model.load_weights(args.checkpoint, by_name=True)
    test_history = model.evaluate(test_dataset)
    print(dict(zip(model.metrics_names, test_history)))


if __name__ == "__main__":
    parser = ArgumentParser(add_help=False)

    parser.add_argument("--checkpoint", type=str)
    parser.add_argument("--model_name", type=str, default="PooledModel")
    parser.add_argument(
        "--dataset_name", type=str, default="TvTropesMovieSingleDataset"
    )
    parser.add_argument("--seed", type=int, default=44)

    parser.add_argument("--model_type", default="bert-base-uncased", type=str)
    parser.add_argument("--learning_rate", default=2e-6, type=float)
    parser.add_argument("--dropout", default=0.1, type=float)
    parser.add_argument("--batch_size", default=32, type=int)
    parser.add_argument("--max_length", default=128, type=int)
    parser.add_argument("--max_sentences", default=5, type=int)
    parser.add_argument("--use_genres", type=int, choices={0, 1}, default=0)
    parser.add_argument(
        "--loss", type=str, choices={"bce", "wbce", "focal"}, default="wbce"
    )
    args = parser.parse_args()

    main(args)
