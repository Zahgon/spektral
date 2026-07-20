import tensorflow as tf


def mixed_mode_support(scatter_fn):
    pass


@mixed_mode_support
def scatter_sum(messages, indices, n_nodes):
    pass


@mixed_mode_support
def scatter_mean(messages, indices, n_nodes):
    pass


@mixed_mode_support
def scatter_max(messages, indices, n_nodes):
    pass


@mixed_mode_support
def scatter_min(messages, indices, n_nodes):
    pass


@mixed_mode_support
def scatter_prod(messages, indices, n_nodes):
    pass


OP_DICT = {
    "sum": scatter_sum,
    "mean": scatter_mean,
    "max": scatter_max,
    "min": scatter_min,
    "prod": scatter_prod,
}


def unsorted_segment_softmax(x, indices, n_nodes=None):
    pass


def serialize_scatter(identifier):
    if identifier in OP_DICT:
        return identifier
    elif hasattr(identifier, "__name__"):
        for k, v in OP_DICT.items():
            if v.__name__ == identifier.__name__:
                return k
        return None


def deserialize_scatter(scatter):
    if isinstance(scatter, str) and scatter in OP_DICT:
        return OP_DICT[scatter]
    elif callable(scatter):
        return scatter
    else:
        raise ValueError(f"scatter must be callable or string: {list(OP_DICT.keys())}")
