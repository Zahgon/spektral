import tensorflow as tf
from tensorflow.keras import backend as K

SINGLE = 1  # Single mode    rank(x) = 2, rank(a) = 2
DISJOINT = SINGLE  # Disjoint mode  rank(x) = 2, rank(a) = 2
BATCH = 3  # Batch mode     rank(x) = 3, rank(a) = 3
MIXED = 4  # Mixed mode     rank(x) = 3, rank(a) = 2


def disjoint_signal_to_batch(X, I):
    pass


def disjoint_adjacency_to_batch(A, I):
    pass


def autodetect_mode(x, a):
    pass
