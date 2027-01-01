"""Convert Keras models to TensorFlow Lite and run them."""
import numpy as np


def convert(model, representative=None):
    """Return .tflite bytes: float32, or full INT8 when representative inputs are given."""
    import tensorflow as tf
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    if representative is not None:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = lambda: ([x[None].astype(np.float32)] for x in representative)
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = converter.inference_output_type = tf.int8
    return converter.convert()


class TFLiteModel:
    """Runs one float32 or INT8 .tflite file, one input at a time."""

    def __init__(self, content):
        from ai_edge_litert.interpreter import Interpreter
        source = {"model_content": content} if isinstance(content, bytes) else {"model_path": str(content)}
        self.interpreter = Interpreter(num_threads=1, **source)
        self.interpreter.allocate_tensors()
        self.input = self.interpreter.get_input_details()[0]
        self.output = self.interpreter.get_output_details()[0]
        self.is_int8 = self.input["dtype"] == np.int8

    def outside_range(self, x):
        """Match the rounding used in run, before the input is clipped."""
        if not self.is_int8:
            return False
        scale, zero = self.input["quantization"]
        codes = np.round(np.asarray(x, np.float32) / scale) + zero
        return bool(np.any((codes < -128) | (codes > 127)))

    def run(self, x):
        """Return the reconstruction of one standardized input as float."""
        x = np.asarray(x, np.float32)
        if self.is_int8:
            scale, zero = self.input["quantization"]
            x = np.clip(np.round(x / scale) + zero, -128, 127).astype(np.int8)
        self.interpreter.set_tensor(self.input["index"], x[None])
        self.interpreter.invoke()
        y = self.interpreter.get_tensor(self.output["index"])[0]
        if self.is_int8:
            scale, zero = self.output["quantization"]
            y = (y.astype(np.float32) - zero) * scale
        return y
