import os
# Transformers TensorFlow models in this stack require legacy tf-keras.
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import math
import platform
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


def str_to_bool(x):
    if isinstance(x, bool):
        return x
    return str(x).strip().lower() in {"1", "true", "yes", "y", "on"}


def configure_runtime(args):
    warnings.simplefilter("ignore")
    tf.random.set_seed(args.seed)
    np.random.seed(args.seed)

    if args.cpu_threads > 0:
        tf.config.threading.set_intra_op_parallelism_threads(args.cpu_threads)
        tf.config.threading.set_inter_op_parallelism_threads(max(1, args.cpu_threads // 2))

    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except Exception:
            pass

    if args.use_mixed_precision:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")

    if args.enable_xla:
        tf.config.optimizer.set_jit(True)

    print(f"TensorFlow: {tf.__version__}")
    print(f"Transformers: {transformers.__version__}")
    print(f"Platform: {platform.platform()}")
    print(f"Visible GPUs: {gpus}")
    print(f"Mixed precision: {tf.keras.mixed_precision.global_policy().name}")
    print(f"XLA enabled: {args.enable_xla}")


def get_callbacks(args):
    class LogLearningRate(tf.keras.callbacks.Callback):
        def on_train_batch_end(self, batch, logs=None):
            opt = self.model.optimizer
            try:
                lr = float(opt.learning_rate(opt.iterations).numpy())
            except Exception:
                try:
                    lr = float(tf.keras.backend.get_value(opt.learning_rate))
                except Exception:
                    return
            if wandb.run is not None:
                wandb.log({"lr": lr})

    callbacks = []
    if args.dry_run:
        return callbacks

    save_dir = "./checkpoint.weights.h5"
    if not args.offline:
        wandb.init(project="spoiler_detection-keras", tags=[], config=vars(args))
        callbacks.extend([
            WandbCallback(monitor="val_auc", save_model=False),
            LogLearningRate(),
        ])
        if args.upload_checkpoints and wandb.run is not None:
            save_dir = f"{wandb.run.dir}/checkpoint.weights.h5"

    callbacks.extend([
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=2,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            save_dir,
            monitor="val_loss",
            save_best_only=True,
            save_weights_only=True,
        ),
    ])
    return callbacks


def make_dataset(ds, batch_size, training, seed, prefetch_batches, cache_mode="none"):
    options = tf.data.Options()
    options.deterministic = not training
    options.autotune.enabled = True
    ds = ds.with_options(options)

    if cache_mode == "memory":
        ds = ds.cache()
    elif cache_mode and cache_mode not in {"none", ""}:
        ds = ds.cache(cache_mode)

    if training:
        ds = ds.shuffle(min(4096, max(1024, batch_size * 16)), seed=seed, reshuffle_each_iteration=True)

    ds = ds.batch(batch_size, drop_remainder=False)

    if prefetch_batches <= 0:
        ds = ds.prefetch(tf.data.AUTOTUNE)
    else:
        ds = ds.prefetch(prefetch_batches)

    return ds


def build_loss(args, labels_count):
    if args.loss == "bce":
        return tf.keras.losses.BinaryCrossentropy(name="loss")
    if args.loss == "wbce":
        pos_weight = labels_count[0] / labels_count[1]
        return WeightedBinaryCrossEntropy(
            pos_weight=pos_weight,
            reduction="sum_over_batch_size",
            name="loss",
        )
    if args.loss == "focal":
        if tfa is not None:
            return tfa.losses.SigmoidFocalCrossEntropy(
                alpha=0.25,
                gamma=2.0,
                name="loss",
                reduction="sum_over_batch_size",
            )
        return tf.keras.losses.BinaryFocalCrossentropy(
            alpha=0.25,
            gamma=2.0,
            name="loss",
        )
    raise ValueError(f"Unsupported loss: {args.loss}")


def build_metrics():
    metrics = [
        tf.keras.metrics.AUC(name="auc"),
        tf.keras.metrics.AUC(name="pr_auc", curve="PR"),
        tf.keras.metrics.BinaryAccuracy(name="acc"),
        tf.keras.metrics.TruePositives(name="tp"),
        tf.keras.metrics.FalsePositives(name="fp"),
        tf.keras.metrics.TrueNegatives(name="tn"),
        tf.keras.metrics.FalseNegatives(name="fn"),
    ]
    try:
        if tfa is not None:
            metrics.insert(3, tfa.metrics.F1Score(num_classes=1, name="f1", threshold=0.5))
        else:
            metrics.insert(3, tf.keras.metrics.F1Score(average="micro", threshold=0.5, name="f1"))
    except Exception:
        pass
    return metrics


def main(args):
    args.offline = str_to_bool(args.offline)
    args.upload_checkpoints = str_to_bool(args.upload_checkpoints)
    args.dry_run = str_to_bool(args.dry_run)
    args.use_mixed_precision = str_to_bool(args.use_mixed_precision)
    args.enable_xla = str_to_bool(args.enable_xla)

    configure_runtime(args)

    dataset = DATASETS[args.dataset_name](hparams=args)
    train_dataset_raw, labels_count = dataset.get_dataset("train")
    val_dataset_raw, _ = dataset.get_dataset("val")

    train_dataset = make_dataset(
        train_dataset_raw,
        batch_size=args.batch_size,
        training=True,
        seed=args.seed,
        prefetch_batches=args.prefetch_batches,
        cache_mode=args.train_cache,
    )
    val_dataset = make_dataset(
        val_dataset_raw,
        batch_size=args.eval_batch_size,
        training=False,
        seed=args.seed,
        prefetch_batches=max(1, min(args.prefetch_batches, 2)),
        cache_mode=args.val_cache,
    )

    num_examples = labels_count[0] + labels_count[1]
    num_train_steps = math.ceil(num_examples / args.batch_size) * args.epochs
    warmup_steps = int(0.1 * num_train_steps)

    model = MODELS[args.model_name](
        hparams=args,
        output_bias=np.log([labels_count[1] / labels_count[0]]),
    )

    optimizer = create_optimizer(args.learning_rate, num_train_steps, warmup_steps)
    loss = build_loss(args, labels_count)
    metrics = build_metrics()

    model.compile(
        optimizer=optimizer,
        loss=loss,
        metrics=metrics,
        run_eagerly=(args.model_name == "SscModel"),
        jit_compile=bool(args.enable_xla),
    )

    callbacks = get_callbacks(args)

    fit_kwargs = dict(
        x=train_dataset,
        validation_data=val_dataset,
        callbacks=callbacks,
        epochs=args.epochs,
    )
    if args.dry_run:
        fit_kwargs.update({"steps_per_epoch": 4, "validation_steps": 2, "epochs": 2})

    model.fit(**fit_kwargs)


if __name__ == "__main__":
    parser = ArgumentParser(add_help=False)

    parser.add_argument("--model_name", type=str, default="PooledModel")
    parser.add_argument("--dataset_name", type=str, default="TvTropesMovieSingleDataset")
    parser.add_argument("--offline", default=0)
    parser.add_argument("--upload_checkpoints", default=1)
    parser.add_argument("--dry_run", default=0)
    parser.add_argument("--seed", type=int, default=44)

    parser.add_argument("--model_type", default="bert-base-uncased", type=str)
    parser.add_argument("--learning_rate", default=2e-6, type=float)
    parser.add_argument("--dropout", default=0.1, type=float)
    parser.add_argument("--epochs", default=4, type=int)
    parser.add_argument("--batch_size", default=16, type=int)
    parser.add_argument("--eval_batch_size", default=32, type=int)
    parser.add_argument("--max_length", default=96, type=int)
    parser.add_argument("--max_sentences", default=5, type=int)
    parser.add_argument("--use_genres", type=int, choices={0, 1}, default=0)
    parser.add_argument("--loss", type=str, choices={"bce", "wbce", "focal"}, default="wbce")

    parser.add_argument("--prefetch_batches", type=int, default=1)
    parser.add_argument("--cpu_threads", type=int, default=8)
    parser.add_argument("--use_mixed_precision", default=0)
    parser.add_argument("--enable_xla", default=0)
    parser.add_argument("--train_cache", type=str, default="none")
    parser.add_argument("--val_cache", type=str, default="none")

    args = parser.parse_args()
    main(args)
