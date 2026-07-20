import tensorflow as tf
from scipy import sparse
from tensorflow.keras import backend as K

from spektral.layers import ops
from spektral.layers.pooling.src import SRCPool


class LaPool(SRCPool):

    def __init__(self, shortest_path_reg=True, return_selection=False, **kwargs):
        super().__init__(return_selection=return_selection, **kwargs)

        self.shortest_path_reg = shortest_path_reg

    def call(self, inputs, **kwargs):
        pass

    def select(self, x, a, i, leader_mask=None):
        pass

    def reduce(self, x, s, **kwargs):
        pass

    def connect(self, a, s, **kwargs):
        pass

    def reduce_index(self, i, s, leader_mask=None):
        pass

    def get_config(self):
        config = {"shortest_path_reg": self.shortest_path_reg}
        base_config = super().get_config()
        return {**base_config, **config}


def laplacian(a):
    pass


def reduce_sum(x, **kwargs):
    pass


def sparse_cosine_similarity(x, n_nodes, mask, i):
    pass
