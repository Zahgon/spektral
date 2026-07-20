import tensorflow as tf
from tensorflow.python.ops import gen_sparse_ops

from . import ops


def add_self_loops(a, fill=1.0):
    pass


def add_self_loops_indices(indices, n_nodes=None):
    pass


def _square_size(dense_shape):
    pass


def _indices_to_inverse_map(indices, size):
    pass


def _boolean_mask_sparse(a, mask, axis, inverse_map, out_size):
    pass


def _boolean_mask_sparse_square(a, mask, inverse_map, out_size):
    pass


def boolean_mask_sparse(a, mask, axis=0):
    pass


def boolean_mask_sparse_square(a, mask):
    pass


def gather_sparse(a, indices, axis=0, mask=None):
    pass


def gather_sparse_square(a, indices, mask=None):
    pass
