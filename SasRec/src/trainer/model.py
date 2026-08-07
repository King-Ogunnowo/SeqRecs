import tensorflow as tf

class TiedOutputLayer(tf.keras.layers.Layer):
    def __init__(self, embedding_layer, **kwargs):
        super().__init__(**kwargs)
        self.embedding_layer = embedding_layer

    def call(self, inputs):
        embedding_matrix = self.embedding_layer.embeddings
        return tf.matmul(inputs, embedding_matrix, transpose_b=True)


class AttentionBlocks(tf.keras.layers.Layer):
    def __init__(self, num_heads, dropout_rate, embed_dim):
        super().__init__()
        self.num_heads = num_heads
        self.dropout_rate = dropout_rate
        self.attention_layer = tf.keras.layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim
        )
        self.dropout_layer = tf.keras.layers.Dropout(rate=dropout_rate)
        self.layer_norm = tf.keras.layers.LayerNormalization(epsilon=1e-6)

    def call(self, inputs, attention_mask=None):
        normed_inputs = self.layer_norm(inputs)
        attention_output = self.attention_layer(
            normed_inputs, normed_inputs,
            attention_mask=attention_mask,
            use_causal_mask=True,
        )
        attention_output = self.dropout_layer(attention_output)
        return inputs + attention_output


class FeedForwardBlock(tf.keras.layers.Layer):
    def __init__(self, embed_dim, ff_dim, dropout_rate):
        super().__init__()
        self.ffn = tf.keras.Sequential([
            tf.keras.layers.Dense(ff_dim, activation="relu"),
            tf.keras.layers.Dense(embed_dim),
        ])
        self.dropout_layer = tf.keras.layers.Dropout(rate=dropout_rate)
        self.layer_norm = tf.keras.layers.LayerNormalization(epsilon=1e-6)

    def call(self, inputs):
        normed_inputs = self.layer_norm(inputs)
        ffn_output = self.ffn(normed_inputs)
        ffn_output = self.dropout_layer(ffn_output)
        return inputs + ffn_output


def build_model(
    vocab_size: int,
    sequence_length: int,
    embed_dim: int,
    num_heads: int,
    num_attention_blocks: int,
    dropout_rate: float,
    pad_id,
):
    input_seq = tf.keras.Input(shape=(sequence_length,), name="input_sequence_layer")

    item_embedding_layer = tf.keras.layers.Embedding(input_dim=vocab_size, output_dim=embed_dim, name="item_embedding_layer")
    pos_embedding_layer = tf.keras.layers.Embedding(input_dim=sequence_length, output_dim=embed_dim, name="positional_embedding_layer")

    item_embeddings = item_embedding_layer(input_seq)
    positions = tf.keras.layers.Lambda(lambda x: tf.tile(tf.expand_dims(tf.range(sequence_length), axis=0), [tf.shape(x)[0], 1]))(input_seq)
    pos_embeddings = pos_embedding_layer(positions)

    embeddings = tf.keras.layers.Add()([item_embeddings, pos_embeddings])
    embeddings = tf.keras.layers.Dropout(rate=dropout_rate)(embeddings)

    padding_mask = tf.keras.layers.Lambda(lambda t: tf.cast(tf.not_equal(t, pad_id), tf.bool))(input_seq)
    attention_padding_mask = tf.keras.layers.Lambda(lambda m: m[:, tf.newaxis, :])(padding_mask)

    for n in range(num_attention_blocks):
        embeddings = AttentionBlocks(num_heads=num_heads, dropout_rate=dropout_rate, embed_dim=embed_dim)(embeddings, attention_mask=attention_padding_mask)
        embeddings = FeedForwardBlock(embed_dim=embed_dim, ff_dim=embed_dim * 4, dropout_rate=dropout_rate)(embeddings)

    x = tf.keras.layers.LayerNormalization(epsilon=1e-6)(embeddings)
    output_logits = TiedOutputLayer(item_embedding_layer)(x)

    return tf.keras.Model(inputs=input_seq, outputs=output_logits, name="SARS_Rec_Model")
