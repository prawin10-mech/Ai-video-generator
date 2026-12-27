"""Read a PyTorch checkpoint without PyTorch. Only plain arrays and containers are allowed."""
import collections
import pickle
import zipfile
import numpy as np

TYPES = dict(FloatStorage=np.float32, LongStorage=np.int64, IntStorage=np.int32, BoolStorage=np.bool_, HalfStorage=np.float16, DoubleStorage=np.float64, ByteStorage=np.uint8)


class Stub:
    def __init__(self, *a, **k): pass
    def __setstate__(self, x): pass
    def __setitem__(self, k, v): pass
    def append(self, x): pass
    def extend(self, x): pass


class Reader(pickle.Unpickler):
    def find_class(self, m, n):
        if m == "torch._utils" and n == "_rebuild_tensor_v2":
            return lambda st, off, size, stride, *a: ("T", st, off, size, stride)
        if m == "torch._utils" and n == "_rebuild_parameter":
            return lambda d, *a: d
        if m == "torch" and n in TYPES:
            return n
        if m == "collections" and n == "OrderedDict":
            return collections.OrderedDict
        return Stub                      # anything else becomes an empty box: no code is ever run

    def persistent_load(self, i):
        return i


def arrays(file, prefix=""):
    """All model weights whose name starts with prefix."""
    z = zipfile.ZipFile(file)
    root = [n for n in z.namelist() if n.endswith("data.pkl")][0][:-8]
    out = {}
    for k, v in Reader(z.open(root + "data.pkl")).load()["model"].items():
        if k.startswith(prefix) and isinstance(v, tuple) and v[0] == "T":
            _, st, off, size, stride = v
            b = np.frombuffer(z.read(root + "data/" + st[2]), TYPES[st[1]])
            out[k[len(prefix):]] = np.lib.stride_tricks.as_strided(b[off:], size, [s * b.itemsize for s in stride]).astype(np.float32) if size else np.float32(b[off])
    return out
