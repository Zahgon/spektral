import os.path as osp

import numpy as np
import scipy.sparse as sp
from scipy.io import loadmat
from tensorflow.keras.utils import get_file

from spektral.data import Dataset, Graph
from spektral.utils import sparse


class QM7(Dataset):

    url = "http://deepchem.io.s3-website-us-west-1.amazonaws.com/datasets/qm7b.mat"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def download(self):
        pass

    def read(self):
        print("Loading QM7 dataset.")
        mat_file = osp.join(self.path, "qm7b.mat")
        data = loadmat(mat_file)

        coulomb_matrices = data["X"]
        labels = data["T"]

        output = []
        for i in range(len(coulomb_matrices)):
            row, col, data = sp.find(coulomb_matrices[i])
            edge_index = np.array([row, col]).T
            a, e = sparse.edge_index_to_matrix(edge_index, np.ones_like(data), data)
            e = data[:, None]
            y = labels[i]
            output.append(Graph(a=a, e=e, y=y))

        return output
