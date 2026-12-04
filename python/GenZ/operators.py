from ast import literal_eval
from .operator_base import Operator


# The operator code in each CSV record selects its implementation in Rust.
class FC(Operator):
    pass


class CONV1D(Operator):
    pass


class CONV2D(Operator):
    pass


class GEMM(Operator):
    pass


class Logit(Operator):
    pass


class Attend(Operator):
    pass


class DWCONV(Operator):
    pass


class Sync(Operator):
    pass


class Einsum(Operator):
    def __init__(self, dim, density=(1.0, 1.0, 1.0)):
        self.equation = dim[2]
        labels = literal_eval(dim[3]) if isinstance(dim[3], str) else dim[3]
        self.dimensions = {
            key: dim[1] if value == "b" else int(value) for key, value in labels.items()
        }
        self._einsum_seen = (self.equation, self.dimensions.copy())
        super().__init__(dim, density)

    def _check_geometry(self):
        if (self.equation, self.dimensions) != self._einsum_seen:
            self.dim[1:3] = [self.equation, repr(self.dimensions)]
            self._einsum_seen = self.equation, self.dimensions.copy()
        super()._check_geometry()


class Repeat(Operator):
    pass


class EndRepeat(Operator):
    pass


class Norm(Operator):
    pass


class Avg(Operator):
    pass


class Special_Func(Operator):
    pass
