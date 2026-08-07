import mlflow
import numpy as np
import pytest
import tensorflow as tf

from trainer.trainer import masked_sparse_categorical_crossentropy, train_model


def test_masked_loss_is_unaffected_by_predictions_at_padded_positions():
    loss_fn = masked_sparse_categorical_crossentropy(pad_id=0)

    # position 1's true label is pad_id (0), so it should be excluded from the
    # loss regardless of what the model predicted there
    y_true = tf.constant([[1, 0]])
    logits_a = tf.constant([[[5.0, 0.0, 0.0], [0.0, 5.0, 0.0]]])
    logits_b = tf.constant([[[5.0, 0.0, 0.0], [100.0, -100.0, -100.0]]])

    loss_a = loss_fn(y_true, logits_a).numpy()
    loss_b = loss_fn(y_true, logits_b).numpy()

    assert loss_a == pytest.approx(loss_b, abs=1e-4)


def test_masked_loss_is_near_zero_for_a_confident_correct_prediction():
    loss_fn = masked_sparse_categorical_crossentropy(pad_id=0)

    y_true = tf.constant([[1]])
    logits = tf.constant([[[-100.0, 100.0, -100.0]]])

    loss = loss_fn(y_true, logits).numpy()

    assert loss < 1e-3


def test_train_model_logs_params_metrics_and_returns_a_run_id(mlflow_tmp_tracking):
    vocab_size = 6
    sequence_length = 4
    rng = np.random.default_rng(0)
    train_input = rng.integers(1, vocab_size, size=(8, sequence_length))
    train_target = rng.integers(1, vocab_size, size=(8, sequence_length))
    val_input = rng.integers(1, vocab_size, size=(4, sequence_length))
    val_target = rng.integers(1, vocab_size, size=(4, sequence_length))

    model, history, run_id = train_model(
        vocab_size=vocab_size,
        sequence_length=sequence_length,
        embed_dim=4,
        num_heads=1,
        num_attention_blocks=1,
        dropout_rate=0.0,
        pad_id=0,
        train_input_sequences=train_input,
        train_target_sequences=train_target,
        val_input_sequences=val_input,
        val_target_sequences=val_target,
        batch_size=2,
        epochs=1,
    )

    assert isinstance(run_id, str) and len(run_id) > 0

    run_data = mlflow.get_run(run_id).data
    assert run_data.params["vocab_size"] == str(vocab_size)
    assert run_data.params["embed_dim"] == "4"
    assert run_data.params["num_attention_blocks"] == "1"
    assert "loss" in run_data.metrics
    assert "val_loss" in run_data.metrics
