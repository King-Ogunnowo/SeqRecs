import mlflow
import tensorflow as tf

from trainer.model import build_model


def masked_sparse_categorical_crossentropy(pad_id: int):
    def loss_fn(y_true, y_pred):
        mask = tf.cast(tf.not_equal(y_true, pad_id), tf.float32)
        per_position_loss = tf.keras.losses.SparseCategoricalCrossentropy(
            from_logits=True, reduction="none"
        )(y_true, y_pred)
        return tf.reduce_sum(per_position_loss * mask) / (tf.reduce_sum(mask) + 1e-8)

    return loss_fn


class MlflowEpochLogger(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        for metric_name, value in (logs or {}).items():
            mlflow.log_metric(metric_name, value, step=epoch)


def train_model(
    vocab_size: int,
    sequence_length: int,
    embed_dim: int,
    num_heads: int,
    num_attention_blocks: int,
    dropout_rate: float,
    pad_id: int,
    train_input_sequences,
    train_target_sequences,
    val_input_sequences,
    val_target_sequences,
    learning_rate: float = 1e-3,
    batch_size: int = 32,
    epochs: int = 5,
    patience: int = 2,
):
    with mlflow.start_run() as run:
        mlflow.log_params(
            {
                "vocab_size": vocab_size,
                "sequence_length": sequence_length,
                "embed_dim": embed_dim,
                "num_heads": num_heads,
                "num_attention_blocks": num_attention_blocks,
                "dropout_rate": dropout_rate,
                "pad_id": pad_id,
                "learning_rate": learning_rate,
                "batch_size": batch_size,
                "epochs": epochs,
                "patience": patience,
            }
        )

        model = build_model(
            vocab_size=vocab_size,
            sequence_length=sequence_length,
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_attention_blocks=num_attention_blocks,
            dropout_rate=dropout_rate,
            pad_id=pad_id,
        )

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
            loss=masked_sparse_categorical_crossentropy(pad_id),
        )

        history = model.fit(
            x=train_input_sequences,
            y=train_target_sequences,
            validation_data=(val_input_sequences, val_target_sequences),
            batch_size=batch_size,
            epochs=epochs,
            callbacks=[
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss",
                    patience=patience,
                    restore_best_weights=True,
                ),
                MlflowEpochLogger(),
            ],
        )

        run_id = run.info.run_id

    return model, history, run_id
