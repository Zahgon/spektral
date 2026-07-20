import networkx as nx
import numpy as np
import tensorflow as tf
from scipy.sparse import csr_matrix

from spektral.layers import MessagePassing
from spektral.layers.convolutional.conv import Conv
from spektral.layers.ops import dot
from spektral.utils.sparse import sp_matrix_to_sp_tensor


class GNNExplainer:

    def __init__(
        self,
        model,
        n_hops=None,
        preprocess=None,
        graph_level=False,
        verbose=False,
        learning_rate=0.01,
        a_size_coef=0.0005,
        x_size_coef=0.1,
        a_entropy_coef=0.1,
        x_entropy_coef=0.1,
        laplacian_coef=0.0,
    ):
        self.model = model

        if n_hops is None:
            self.n_hops = 0
            for layer in model.layers:
                if isinstance(layer, (Conv, MessagePassing)):
                    self.n_hops += 1
            print(f"n_hops was automatically inferred to be {self.n_hops}")
        else:
            self.n_hops = n_hops

        self.preprocess = preprocess
        self.graph_level = graph_level
        self.verbose = verbose

        self.learning_rate = learning_rate
        self.a_size_coef = a_size_coef
        self.x_size_coef = x_size_coef
        self.a_entropy_coef = a_entropy_coef
        self.x_entropy_coef = x_entropy_coef
        self.laplacian_coef = laplacian_coef

    def explain_node(self, x, a, node_idx=None, epochs=100):
        pass

    @tf.function
    def _train_step(self, x, a_mask, x_mask, node_idx):
        pass

    def _explain_loss_fn(self, y_pred, a_mask, x_mask):
        pass

    def _explainer_cleaning(self, a_mask, x_mask, node_idx, a_thresh):
        pass

    def plot_subgraph(
        self, a_mask, x_mask, node_idx=None, a_thresh=0.1, return_features=False
    ):
        pass


def k_hop_sparse_subgraph(a, node_idx, k, transformer=None):
    pass


def binary_adj_converter(a_in):
    pass


def sp_tensor_to_sp_matrix(a):
    pass
