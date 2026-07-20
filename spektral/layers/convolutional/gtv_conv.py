import tensorflow as tf
from tensorflow.keras import backend as K

from spektral.layers import ops
from spektral.layers.convolutional.conv import Conv


class GTVConv(Conv):

    def __init__(
        self,
        channels,
        delta_coeff=1.0,
        epsilon=0.001,
        activation=None,
        use_bias=True,
        kernel_initializer="glorot_uniform",
        bias_initializer="zeros",
        kernel_regularizer=None,
        bias_regularizer=None,
        activity_regularizer=None,
        kernel_constraint=None,
        bias_constraint=None,
        **kwargs,
    ):
        super().__init__(
            activation=activation,
            use_bias=use_bias,
            kernel_initializer=kernel_initializer,
            bias_initializer=bias_initializer,
            kernel_regularizer=kernel_regularizer,
            bias_regularizer=bias_regularizer,
            activity_regularizer=activity_regularizer,
            kernel_constraint=kernel_constraint,
            bias_constraint=bias_constraint,
            **kwargs,
        )

        self.channels = channels
        self.delta_coeff = delta_coeff
        self.epsilon = epsilon

    def build(self, input_shape):
        pass

    def call(self, inputs, mask=None):
        pass

    def _call_single(self, x, a):
        pass

    def _call_batch(self, x, a):
        pass

    @property
    def config(self):
        pass
