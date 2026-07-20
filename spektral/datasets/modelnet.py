import os
import os.path as osp
import shutil
from glob import glob

from joblib import Parallel, delayed
from tqdm import tqdm

from spektral.data import Dataset
from spektral.datasets.utils import download_file
from spektral.utils import load_off, one_hot


class ModelNet(Dataset):

    url = {
        "10": "http://vision.princeton.edu/projects/2014/3DShapeNets/ModelNet10.zip",
        "40": "http://modelnet.cs.princeton.edu/ModelNet40.zip",
    }

    def __init__(self, name, test=False, n_jobs=-1, **kwargs):
        if name not in self.available_datasets():
            raise ValueError(
                "Unknown dataset {}. See {}.available_datasets() for a complete list of"
                "available datasets.".format(name, self.__class__.__name__)
            )
        self.name = name
        self.test = test
        self.n_jobs = n_jobs
        super().__init__(**kwargs)

    @property
    def path(self):
        pass

    def read(self):
        folders = glob(osp.join(self.path, "*", ""))
        dataset = "test" if self.test else "train"
        classes = [f.split(os.path.sep)[-2] for f in folders]
        n_out = len(classes)

        print("Loading data")

        def load(fname, class_i):
            graph = load_off(fname)
            graph.y = one_hot(class_i, n_out)
            return graph

        output = []
        for i, c in enumerate(tqdm(classes)):
            fnames = osp.join(self.path, c, dataset, "{}_*.off".format(c))
            fnames = glob(fnames)
            output_partial = Parallel(n_jobs=self.n_jobs)(
                delayed(load)(fname, i) for fname in fnames
            )
            output.extend(output_partial)

        return output

    def download(self):
        pass

    @staticmethod
    def available_datasets():
        pass
