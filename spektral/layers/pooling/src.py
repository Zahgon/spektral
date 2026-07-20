import inspect

import tensorflow as tf
from tensorflow.keras import backend as K
from tensorflow.keras.layers import Layer

from spektral.utils.keras import (
    deserialize_kwarg,
    is_keras_kwarg,
    is_layer_kwarg,
    serialize_kwarg,
)


class SRCPool(Layer):

    def __init__(self, return_selection=False, **kwargs):
        super().__init__(**{k: v for k, v in kwargs.items() if is_keras_kwarg(k)})
        self.supports_masking = True
        self.return_selection = return_selection

        self.kwargs_keys = []
        for key in kwargs:
            if is_layer_kwarg(key):
                attr = kwargs[key]
                attr = deserialize_kwarg(key, attr)
                self.kwargs_keys.append(key)
                setattr(self, key, attr)

        self.sel_signature = inspect.signature(self.select).parameters
        self.red_signature = inspect.signature(self.reduce).parameters
        self.con_signature = inspect.signature(self.connect).parameters
        self.i_red_signature = inspect.signature(self.reduce_index).parameters

        self._n_nodes = None

    def build(self, input_shape):
        pass

    def call(self, inputs, **kwargs):
        pass

    def pool(self, x, a, i, **kwargs):
        pass

    def select(self, x, a, i, **kwargs):
        pass

    def reduce(self, x, s, **kwargs):
        pass

    def connect(self, a, s, **kwargs):
        pass

    def reduce_index(self, i, s, **kwargs):
        pass

    @staticmethod
    def _get_kwargs(x, a, i, signature, kwargs):
        pass

    def get_inputs(self, inputs):
        pass

    def get_outputs(self, x_pool, a_pool, i_pool, s):
        pass

    def get_config(self):
        config = {
            "return_selection": self.return_selection,
        }
        for key in self.kwargs_keys:
            config[key] = serialize_kwarg(key, getattr(self, key))
        base_config = super().get_config()
        return {**base_config, **config}

    def compute_mask(self, inputs, mask=None):
        pass

    @property
    def n_nodes(self):
        pass

    @n_nodes.setter
    def n_nodes(self, value):
        pass

    @n_nodes.deleter
    def n_nodes(self):
        pass


def sparse_connect(A, S, N):
    pass
