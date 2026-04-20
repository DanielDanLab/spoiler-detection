import tensorflow as tf
try:
    import tensorflow_addons as tfa
except ImportError:
    tfa = None  # tensorflow_addons deprecated; not needed for core functionality


class WeightedBinaryCrossEntropy(tf.keras.losses.Loss):
    def __init__(
        self,
        pos_weight=1.0,
        weight=1.0,
        from_logits=False,
        reduction="sum_over_batch_size",
        name="weighted_binary_crossentropy",
    ):
        super().__init__(reduction=reduction, name=name)
        self.pos_weight = tf.cast(pos_weight, tf.float32)
        self.weight = tf.cast(weight, tf.float32)
        self.from_logits = from_logits

    def call(self, y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)

        ce = tf.keras.backend.binary_crossentropy(
            y_true,
            y_pred,
            from_logits=self.from_logits,
        )
        return self.weight * (ce * (1.0 - y_true) + self.pos_weight * ce * y_true)

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "pos_weight": float(self.pos_weight.numpy()),
                "weight": float(self.weight.numpy()),
                "from_logits": self.from_logits,
            }
        )
        return config
