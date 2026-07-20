import tensorflow as tf
import tensorflow.keras.backend as K
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense

from spektral.layers import ops
from spektral.layers.pooling.src import SRCPool


class AsymCheegerCutPool(SRCPool):

    def __init__(
        self,
        k,
        mlp_hidden=None,
        mlp_activation="relu",
        totvar_coeff=1.0,
        balance_coeff=1.0,
        return_selection=False,
        use_bias=True,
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
            use_bias=use_bias,
            kernel_initializer=kernel_initializer,
            bias_initializer=bias_initializer,
            kernel_regularizer=kernel_regularizer,
            bias_regularizer=bias_regularizer,
            kernel_constraint=kernel_constraint,
            bias_constraint=bias_constraint,
            **kwargs,
        )

        self.k = k
        self.mlp_hidden = mlp_hidden if mlp_hidden else []
        self.mlp_activation = mlp_activation
        self.totvar_coeff = totvar_coeff
        self.balance_coeff = balance_coeff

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

    def totvar_loss(self, a, s):
        pass

    def balance_loss(self, s):
        pass

    def get_config(self):
        config = {
            "k": self.k,
            "mlp_hidden": self.mlp_hidden,
            "mlp_activation": self.mlp_activation,
            "totvar_coeff": self.totvar_coeff,
            "balance_coeff": self.balance_coeff,
        }
        base_config = super().get_config()
        return {**base_config, **config}
