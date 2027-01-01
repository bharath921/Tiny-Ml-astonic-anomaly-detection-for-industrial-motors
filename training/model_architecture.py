"""Small fully connected autoencoders used for every sensor."""
import keras

CANDIDATES = ("proposed_relu", "proposed_tanh", "compact_tanh")


def build_autoencoder(input_size, encoder_layers, candidate):
    """Return an uncompiled autoencoder.

    proposed_*  uses every encoder layer and mirrors it, e.g. 64-32-16-8-16-32-64.
    compact_*   keeps only the bottleneck, e.g. 64-8-64.
    The output layer is linear because standardized inputs can be negative.
    """
    if candidate not in CANDIDATES:
        raise ValueError(f"Unknown candidate {candidate}")
    shape, activation = candidate.split("_")
    encoder = encoder_layers[-1:] if shape == "compact" else list(encoder_layers)
    hidden = encoder + encoder[-2::-1]
    layers = [keras.Input(shape=(input_size,), name="features")]
    for number, units in enumerate(hidden, start=1):
        layers.append(keras.layers.Dense(units, activation=activation, name=f"hidden_{number}"))
    layers.append(keras.layers.Dense(input_size, activation="linear", name="reconstruction"))
    return keras.Sequential(layers, name=candidate)
