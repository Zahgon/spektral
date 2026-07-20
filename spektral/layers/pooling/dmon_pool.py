import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras import backend as K
from tensorflow.keras.layers import Dense

from spektral.layers import ops
from spektral.layers.pooling.src import SRCPool


class DMoNPool(SRCPool):

    def __init__(
        self,
        k,
        mlp_hidden=None,
        mlp_activation="relu",
        return_selection=False,
        collapse_regularization=0.1,
        kernel_initializer="glorot_uniform",
        bias_initializer="zeros",
        kernel_regularizer=None,
        bias_regularizer=None,
        kernel_constraint=None,
        bias_constraint=None,
        **kwargs,
    ):
        super().__init__(
            k=k,
            mlp_hidden=mlp_hidden,
            mlp_activation=mlp_activation,
            return_selection=return_selection,
            kernel_initializer=kernel_initializer,
            bias_initializer=bias_initializer,
            kernel_regularizer=kernel_regularizer,
            bias_regularizer=bias_regularizer,
            kernel_constraint=kernel_constraint,
            bias_constraint=bias_constraint,
            **kwargs,
        )

        self.k = k
        self.mlp_hidden = mlp_hidden if mlp_hidden is not None else []
        self.mlp_activation = mlp_activation
        self.collapse_regularization = collapse_regularization

    def build(self, input_shape):
        pass

    def call(self, inputs, mask=None):
        pass

    def select(self, x, a, i, mask=None):
        pass

    def reduce(self, x, s, **kwargs):
        pass

    def connect(self, a, s, **kwargs):
        pass

    def reduce_index(self, i, s, **kwargs):
        pass

    def modularity_loss(self, a, s, a_pool):
        pass

    def collapse_loss(self, a, s):
        pass

    def get_config(self):
        config = {
            "collapse_regularization": self.collapse_regularization,
            "k": self.k,
            "mlp_hidden": self.mlp_hidden,
            "mlp_activation": self.mlp_activation,
        }
        base_config = super().get_config()
        return {**base_config, **config}
