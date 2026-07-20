import warnings

import numpy as np
import scipy.sparse as sp


class Graph:

    def __init__(self, x=None, a=None, e=None, y=None, **kwargs):
        if x is not None:
            if not isinstance(x, np.ndarray):
                raise ValueError(f"Unsupported type {type(x)} for x")
            if len(x.shape) == 1:
                x = x[:, None]
                warnings.warn(f"x was automatically reshaped to {x.shape}")
            if len(x.shape) != 2:
                raise ValueError(
                    f"x must have shape (n_nodes, n_node_features), got "
                    f"rank {len(x.shape)}"
                )
        if a is not None:
            if not (isinstance(a, np.ndarray) or sp.isspmatrix(a)):
                raise ValueError(f"Unsupported type {type(a)} for a")
            if len(a.shape) != 2:
                raise ValueError(
                    f"a must have shape (n_nodes, n_nodes), got rank {len(a.shape)}"
                )
        if e is not None:
            if not isinstance(e, np.ndarray):
                raise ValueError(f"Unsupported type {type(e)} for e")
            if len(e.shape) not in (2, 3):
                raise ValueError(
                    f"e must have shape (n_edges, n_edge_features) or "
                    f"(n_nodes, n_nodes, n_edge_features), got rank {len(e.shape)}"
                )
        self.x = x
        self.a = a
        self.e = e
        self.y = y

        for k, v in kwargs.items():
            self[k] = v

    def numpy(self):
        return tuple(ret for ret in [self.x, self.a, self.e, self.y] if ret is not None)

    def get(self, *keys):
        return tuple(self[key] for key in keys if self[key] is not None)

    def __setitem__(self, key, value):
        setattr(self, key, value)

    def __getitem__(self, key):
        return getattr(self, key, None)

    def __contains__(self, key):
        return key in self.keys

    def __repr__(self):
        return "Graph(n_nodes={}, n_node_features={}, n_edge_features={}, n_labels={})".format(
            self.n_nodes, self.n_node_features, self.n_edge_features, self.n_labels
        )

    @property
    def n_nodes(self):
        pass

    @property
    def n_edges(self):
        pass

    @property
    def n_node_features(self):
        pass

    @property
    def n_edge_features(self):
        pass

    @property
    def n_labels(self):
        pass

    @property
    def keys(self):
        keys = [
            key
            for key in self.__dict__.keys()
            if self[key] is not None and not key.startswith("__")
        ]
        return keys
