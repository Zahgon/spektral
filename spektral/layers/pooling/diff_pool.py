import tensorflow as tf
from tensorflow.keras import activations
from tensorflow.keras import backend as K

from spektral.layers import ops
from spektral.layers.pooling.src import SRCPool


class DiffPool(SRCPool):

    def __init__(
        self,
        k,
        channels=None,
        return_selection=False,
        activation=None,
        kernel_initializer="glorot_uniform",
        kernel_regularizer=None,
        kernel_constraint=None,
        **kwargs,
    ):
        super().__init__(
            return_selection=return_selection,
            kernel_initializer=kernel_initializer,
            kernel_regularizer=kernel_regularizer,
            kernel_constraint=kernel_constraint,
            **kwargs,
        )
        self.k = k
        self.channels = channels
        self.activation = activations.get(activation)

    def build(self, input_shape):
        pass

    def call(self, inputs, mask=None):
        pass

    def select(self, x, a, i, fltr=None, mask=None):
        pass

    def reduce(self, x, s, fltr=None):
        pass

    def connect(self, a, s, **kwargs):
        pass

    def reduce_index(self, i, s, **kwargs):
        pass

    @staticmethod
    def link_prediction_loss(a, s):
        pass

    @staticmethod
    def entropy_loss(s):
        pass

    def get_config(self):
        config = {"k": self.k, "channels": self.channels}
        base_config = super().get_config()
        return {**base_config, **config}
