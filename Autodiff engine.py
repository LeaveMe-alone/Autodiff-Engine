"""
Autodiff Engine

Features included:
- Tensor class with reverse-mode autodiff, operator overloading (+, -, *, /, @)
  and broadcasting-aware backward logic.
- Core elementwise ops: relu, sigmoid, tanh, exp, log, pow, neg.
- Shape ops: sum (axis, keepdims), mean, reshape, transpose.
- Utilities: detach(), numpy(), zero_grad(), _shape_broadcast_backward helper.
- Numerical gradient checker (finite differences) and unit tests.
- Simple Module system with Linear and MLP, Parameter convention.
- Optimizers: SGD step and Adam implemented.
- Example training demos and comprehensive unit tests.

Save to a file and run: python autodiff_engine_combined.py

"""

from __future__ import annotations

import math
from typing import Callable, Optional, Set, Tuple, List, Iterable
import numpy as np
import unittest


# --------------------------- Core Tensor class ---------------------------
class Tensor:
    """A compact tensor with reverse-mode automatic differentiation.

    Attributes
    ----------
    data : np.ndarray
        Numeric data stored as float64 numpy array.
    grad : Optional[np.ndarray]
        Gradient accumulated during backward() or None.
    requires_grad : bool
        Whether to track operations on this tensor.
    _prev : Set[Tensor]
        Parent tensors in the computation graph.
    _op : str
        Name of the operation that produced this tensor.
    _backward : Callable[[], None]
        Function that accumulates gradients into ._prev.
    """

    def __init__(self, data, requires_grad: bool = False, _children: Iterable['Tensor'] = (), _op: str = ""):
        if not isinstance(data, np.ndarray):
            data = np.array(data, dtype=float)
        else:
            data = data.astype(float)
        self.data: np.ndarray = data
        self.requires_grad: bool = requires_grad
        self.grad: Optional[np.ndarray] = np.zeros_like(self.data) if requires_grad else None
        self._prev: Set[Tensor] = set(_children)
        self._op: str = _op
        self._backward: Callable[[], None] = lambda: None

    def __repr__(self):
        return f"Tensor(data={self.data}, requires_grad={self.requires_grad}, op={self._op})"

    # -------------------- Helpers --------------------
    @staticmethod
    def _ensure_tensor(x) -> 'Tensor':
        return x if isinstance(x, Tensor) else Tensor(x, requires_grad=False)

    @staticmethod
    def _shape_broadcast_backward(grad: np.ndarray, target_shape: Tuple[int, ...]) -> np.ndarray:
        """Reduce `grad` to `target_shape` following numpy broadcasting rules.

        Sums over extra leading dimensions and axes where target has size 1.
        """
        if grad.shape == target_shape:
            return grad
        g = grad
        # sum over leading dims
        while len(g.shape) > len(target_shape):
            g = g.sum(axis=0)
        # sum over dims where target_shape is 1
        for axis, dim in enumerate(target_shape):
            if dim == 1:
                g = g.sum(axis=axis, keepdims=True)
        if g.shape != target_shape:
            g = g.reshape(target_shape)
        return g

    def numpy(self):
        return self.data

    def detach(self):
        return Tensor(self.data.copy(), requires_grad=False)

    def zero_grad(self):
        if self.grad is not None:
            self.grad.fill(0.0)

    # -------------------- Backprop core --------------------
    def backward(self, grad: Optional[np.ndarray] = None):
        """Run reverse-mode autodiff from this tensor.

        If grad is None and the tensor is scalar, initialize with 1.0.
        For non-scalar outputs, ``grad`` must be supplied with same shape.
        """
        if not self.requires_grad:
            raise RuntimeError("backward() called on tensor that does not require grad")

        if grad is None:
            if self.data.size != 1:
                raise RuntimeError("grad must be specified for non-scalar tensors")
            grad = np.ones_like(self.data)

        # build topological order
        topo: List[Tensor] = []
        visited: Set[Tensor] = set()

        def build_topo(v: Tensor):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)

        build_topo(self)

        # initialize output grad
        self.grad = grad

        # propagate
        for node in reversed(topo):
            node._backward()

    # -------------------- Operators --------------------
    def __add__(self, other):
        other = Tensor._ensure_tensor(other)
        out = Tensor(self.data + other.data, requires_grad=(self.requires_grad or other.requires_grad), _children=(self, other), _op="add")

        def _backward():
            if out.grad is None:
                return
            if self.requires_grad:
                g_self = Tensor._shape_broadcast_backward(out.grad, self.data.shape)
                self.grad = (self.grad + g_self) if self.grad is not None else g_self
            if other.requires_grad:
                g_other = Tensor._shape_broadcast_backward(out.grad, other.data.shape)
                other.grad = (other.grad + g_other) if other.grad is not None else g_other

        out._backward = _backward
        return out

    def __radd__(self, other):
        return self.__add__(other)

    def __neg__(self):
        out = Tensor(-self.data, requires_grad=self.requires_grad, _children=(self,), _op="neg")

        def _backward():
            if out.grad is None:
                return
            if self.requires_grad:
                self.grad = (self.grad - out.grad) if self.grad is not None else (-out.grad)

        out._backward = _backward
        return out

    def __sub__(self, other):
        other = Tensor._ensure_tensor(other)
        return self + (-other)

    def __rsub__(self, other):
        other = Tensor._ensure_tensor(other)
        return other + (-self)

    def __mul__(self, other):
        other = Tensor._ensure_tensor(other)
        out = Tensor(self.data * other.data, requires_grad=(self.requires_grad or other.requires_grad), _children=(self, other), _op="mul")

        def _backward():
            if out.grad is None:
                return
            if self.requires_grad:
                g_self = out.grad * other.data
                g_self = Tensor._shape_broadcast_backward(g_self, self.data.shape)
                self.grad = (self.grad + g_self) if self.grad is not None else g_self
            if other.requires_grad:
                g_other = out.grad * self.data
                g_other = Tensor._shape_broadcast_backward(g_other, other.data.shape)
                other.grad = (other.grad + g_other) if other.grad is not None else g_other

        out._backward = _backward
        return out

    def __rmul__(self, other):
        return self.__mul__(other)

    def __truediv__(self, other):
        other = Tensor._ensure_tensor(other)
        # x / y = x * y^{-1}
        inv = Tensor(other.data ** -1.0, requires_grad=other.requires_grad, _children=(other,), _op="inv")

        def _back_inv():
            if inv.grad is None:
                return
            if other.requires_grad:
                grad_other = (-1.0) * (other.data ** -2.0) * inv.grad
                grad_other = Tensor._shape_broadcast_backward(grad_other, other.data.shape)
                other.grad = (other.grad + grad_other) if other.grad is not None else grad_other

        inv._backward = _back_inv
        return self * inv

    def pow(self, exponent: float):
        out = Tensor(self.data ** exponent, requires_grad=self.requires_grad, _children=(self,), _op=f"pow({exponent})")

        def _backward():
            if out.grad is None:
                return
            if self.requires_grad:
                g_self = out.grad * exponent * (self.data ** (exponent - 1.0))
                g_self = Tensor._shape_broadcast_backward(g_self, self.data.shape)
                self.grad = (self.grad + g_self) if self.grad is not None else g_self

        out._backward = _backward
        return out

    def __matmul__(self, other):
        other = Tensor._ensure_tensor(other)
        out = Tensor(self.data @ other.data, requires_grad=(self.requires_grad or other.requires_grad), _children=(self, other), _op="matmul")

        def _backward():
            if out.grad is None:
                return
            if self.requires_grad:
                g_self = out.grad @ other.data.T
                self.grad = (self.grad + g_self) if self.grad is not None else g_self
            if other.requires_grad:
                g_other = self.data.T @ out.grad
                other.grad = (other.grad + g_other) if other.grad is not None else g_other

        out._backward = _backward
        return out

    # -------------------- Shape ops & activations --------------------
    def sum(self, axis=None, keepdims=False):
        out_data = self.data.sum(axis=axis, keepdims=keepdims)
        out = Tensor(out_data, requires_grad=self.requires_grad, _children=(self,), _op="sum")

        def _backward():
            if out.grad is None or not self.requires_grad:
                return
            g = out.grad
            if axis is None:
                g_b = np.broadcast_to(g, self.data.shape)
            else:
                if isinstance(axis, int):
                    axes = (axis,)
                else:
                    axes = tuple(axis)
                if not keepdims:
                    # insert dimensions
                    shape_with_ones = list(self.data.shape)
                    for ax in sorted(axes):
                        shape_with_ones[ax] = 1
                    g = g.reshape(tuple(shape_with_ones))
                g_b = np.broadcast_to(g, self.data.shape)
            g_b = Tensor._shape_broadcast_backward(g_b, self.data.shape)
            self.grad = (self.grad + g_b) if self.grad is not None else g_b

        out._backward = _backward
        return out

    def mean(self, axis=None, keepdims=False):
        div = 1.0 / np.prod(self.data.shape if axis is None else np.array(self.data.shape)[axis])
        return self.sum(axis=axis, keepdims=keepdims) * div

    def reshape(self, *shape):
        out = Tensor(self.data.reshape(*shape), requires_grad=self.requires_grad, _children=(self,), _op="reshape")

        def _backward():
            if out.grad is None or not self.requires_grad:
                return
            g_self = out.grad.reshape(self.data.shape)
            self.grad = (self.grad + g_self) if self.grad is not None else g_self

        out._backward = _backward
        return out

    def transpose(self, axes=None):
        axes = axes if axes is not None else tuple(reversed(range(self.data.ndim)))
        out = Tensor(self.data.transpose(axes), requires_grad=self.requires_grad, _children=(self,), _op="transpose")

        def _backward():
            if out.grad is None or not self.requires_grad:
                return
            inv_axes = np.argsort(axes)
            g_self = out.grad.transpose(inv_axes)
            self.grad = (self.grad + g_self) if self.grad is not None else g_self

        out._backward = _backward
        return out

    def relu(self):
        out = Tensor(np.maximum(0, self.data), requires_grad=self.requires_grad, _children=(self,), _op="relu")

        def _backward():
            if out.grad is None or not self.requires_grad:
                return
            g_self = (out.data > 0).astype(float) * out.grad
            g_self = Tensor._shape_broadcast_backward(g_self, self.data.shape)
            self.grad = (self.grad + g_self) if self.grad is not None else g_self

        out._backward = _backward
        return out

    def sigmoid(self):
        s = 1.0 / (1.0 + np.exp(-self.data))
        out = Tensor(s, requires_grad=self.requires_grad, _children=(self,), _op="sigmoid")

        def _backward():
            if out.grad is None or not self.requires_grad:
                return
            g_self = out.grad * out.data * (1.0 - out.data)
            g_self = Tensor._shape_broadcast_backward(g_self, self.data.shape)
            self.grad = (self.grad + g_self) if self.grad is not None else g_self

        out._backward = _backward
        return out

    def tanh(self):
        t = np.tanh(self.data)
        out = Tensor(t, requires_grad=self.requires_grad, _children=(self,), _op="tanh")

        def _backward():
            if out.grad is None or not self.requires_grad:
                return
            g_self = out.grad * (1.0 - out.data ** 2)
            g_self = Tensor._shape_broadcast_backward(g_self, self.data.shape)
            self.grad = (self.grad + g_self) if self.grad is not None else g_self

        out._backward = _backward
        return out

    def exp(self):
        out = Tensor(np.exp(self.data), requires_grad=self.requires_grad, _children=(self,), _op="exp")

        def _backward():
            if out.grad is None or not self.requires_grad:
                return
            g_self = out.grad * out.data
            g_self = Tensor._shape_broadcast_backward(g_self, self.data.shape)
            self.grad = (self.grad + g_self) if self.grad is not None else g_self

        out._backward = _backward
        return out

    def log(self):
        out = Tensor(np.log(self.data), requires_grad=self.requires_grad, _children=(self,), _op="log")

        def _backward():
            if out.grad is None or not self.requires_grad:
                return
            g_self = out.grad / self.data
            g_self = Tensor._shape_broadcast_backward(g_self, self.data.shape)
            self.grad = (self.grad + g_self) if self.grad is not None else g_self

        out._backward = _backward
        return out

# --------------------------- Numeric gradient check ---------------------------

def numerical_grad_check(fn: Callable[[List[Tensor]], Tensor],
                         inputs: List[Tensor],
                         eps: float = 1e-6,
                         rtol: float = 1e-4,
                         atol: float = 1e-6) -> bool:
    """Finite-difference gradient check for a function returning a scalar Tensor.

    `fn` should accept the list `inputs` and return a scalar Tensor.
    """
    # reset grads
    for t in inputs:
        if t.requires_grad:
            t.grad = np.zeros_like(t.data)
    out = fn(inputs)
    if out.data.size != 1:
        raise ValueError("numerical_grad_check only supports scalar outputs")
    out.backward()

    for t in inputs:
        assert t.requires_grad
        numeric_grad = np.zeros_like(t.data)
        it = np.nditer(t.data, flags=['multi_index'], op_flags=['readwrite'])
        while not it.finished:
            idx = it.multi_index
            orig = t.data[idx]
            t.data[idx] = orig + eps
            plus = fn(inputs).data.copy()
            t.data[idx] = orig - eps
            minus = fn(inputs).data.copy()
            t.data[idx] = orig
            numeric_grad[idx] = (plus - minus) / (2 * eps)
            it.iternext()
        analytic = t.grad
        if not np.allclose(numeric_grad, analytic, rtol=rtol, atol=atol):
            print("Numeric grad mismatch for tensor:\nanalytic=\n{}\nnumeric=\n{}".format(analytic, numeric_grad))
            return False
    return True

# --------------------------- Modules & optimizers ---------------------------
class Module:
    def parameters(self) -> List[Tensor]:
        return []

    def zero_grad(self):
        for p in self.parameters():
            p.zero_grad()


class Linear(Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        self.weight = Tensor(np.random.randn(in_features, out_features) * np.sqrt(2.0 / max(1, in_features)), requires_grad=True)
        self.bias = Tensor(np.zeros((out_features,)), requires_grad=True) if bias else None

    def __call__(self, x: Tensor) -> Tensor:
        out = x @ self.weight
        if self.bias is not None:
            out = out + self.bias
        return out

    def parameters(self) -> List[Tensor]:
        return [self.weight] + ([self.bias] if self.bias is not None else [])


class MLP(Module):
    def __init__(self, in_features: int, hidden_features: int, out_features: int):
        self.fc1 = Linear(in_features, hidden_features)
        self.fc2 = Linear(hidden_features, out_features)

    def __call__(self, x: Tensor) -> Tensor:
        x = self.fc1(x).relu()
        x = self.fc2(x)
        return x

    def parameters(self) -> List[Tensor]:
        return self.fc1.parameters() + self.fc2.parameters()


# Optimizers
def sgd_step(params: List[Tensor], lr: float = 1e-2):
    for p in params:
        if p.grad is None:
            continue
        p.data = p.data - lr * p.grad
        p.zero_grad()


def adam_step(params: List[Tensor], state: dict, lr: float = 1e-3, betas=(0.9, 0.999), eps=1e-8):
    """Simple Adam optimizer step. ``state`` is a dict that stores 'm' and 'v' per id(p).
    Example: state = {}
    """
    b1, b2 = betas
    for p in params:
        if p.grad is None:
            continue
        pid = id(p)
        if pid not in state:
            state[pid] = { 'm': np.zeros_like(p.data), 'v': np.zeros_like(p.data), 't': 0 }
        s = state[pid]
        s['t'] += 1
        g = p.grad
        s['m'] = b1 * s['m'] + (1.0 - b1) * g
        s['v'] = b2 * s['v'] + (1.0 - b2) * (g * g)
        m_hat = s['m'] / (1.0 - b1 ** s['t'])
        v_hat = s['v'] / (1.0 - b2 ** s['t'])
        p.data = p.data - lr * m_hat / (np.sqrt(v_hat) + eps)
        p.zero_grad()

# --------------------------- Loss and tests ---------------------------

def mse_loss(pred: Tensor, target: Tensor) -> Tensor:
    diff = pred - target
    return (diff * diff).sum() * (1.0 / np.prod(diff.data.shape))


class TestAutoDiff(unittest.TestCase):
    def test_add_mul_grad(self):
        a = Tensor([1.0, 2.0, 3.0], requires_grad=True)
        b = Tensor([4.0, 5.0, 6.0], requires_grad=True)
        c = (a * b + a).sum()
        c.backward()
        np.testing.assert_allclose(a.grad, b.data + 1)
        np.testing.assert_allclose(b.grad, a.data)

    def test_matmul_grad(self):
        A = Tensor(np.random.randn(2, 3), requires_grad=True)
        B = Tensor(np.random.randn(3, 4), requires_grad=True)
        C = (A @ B).sum()
        C.backward()
        ones = np.ones((2, 4))
        np.testing.assert_allclose(A.grad, ones @ B.data.T)
        np.testing.assert_allclose(B.grad, A.data.T @ ones)

    def test_sigmoid_grad_numeric(self):
        x = Tensor(np.array([0.3, -1.2]), requires_grad=True)
        def f(inputs):
            return inputs[0].sigmoid().sum()
        ok = numerical_grad_check(f, [x], eps=1e-5)
        self.assertTrue(ok)

    def test_broadcasting_sum(self):
        x = Tensor(np.array([[2.0], [3.0]]), requires_grad=True)
        y = Tensor(np.array([1.0, 2.0]), requires_grad=True)
        z = (x + y).sum()
        z.backward()
        # each element in x appears twice in the sum, likewise for y
        np.testing.assert_allclose(x.grad, np.ones_like(x.data) * 2.0)
        np.testing.assert_allclose(y.grad, np.ones_like(y.data) * 2.0)

# --------------------------- Demo / usage ---------------------------

def train_linear_demo():
    np.random.seed(42)
    x = np.random.randn(100, 1)
    y = 2.0 * x + 1.0 + 0.1 * np.random.randn(100, 1)

    W = Tensor(np.random.randn(1, 1), requires_grad=True)
    b = Tensor(np.zeros((1,)), requires_grad=True)

    for epoch in range(120):
        X = Tensor(x, requires_grad=False)
        Y = Tensor(y, requires_grad=False)
        pred = (X @ W) + b
        loss = mse_loss(pred, Y)
        loss.backward()
        if epoch % 20 == 0:
            print(f"epoch {epoch}, loss={loss.data}")
        sgd_step([W, b], lr=0.1)
    print("Trained W, b:", W.data, b.data)


def train_mlp_demo():
    np.random.seed(0)
    X = Tensor(np.random.randn(200, 2))
    true_w = np.array([3.0, 5.0])
    y = Tensor(X.data @ true_w + 1.0 + 0.1 * np.random.randn(200))

    model = MLP(2, 8, 1)
    state = {}
    for epoch in range(300):
        model.zero_grad()
        pred = model(X)                # (200,1)
        y_target = Tensor(y.data.reshape((-1,1)), requires_grad=False)
        loss = mse_loss(pred, y_target)
        loss.backward()
        adam_step(model.parameters(), state, lr=1e-2)
        if epoch % 100 == 0:
            print(f"MLP epoch {epoch}, loss={loss.data}")
    print("Done training MLP")

# --------------------------- Entrypoint ---------------------------
if __name__ == "__main__":
    print("Running unit tests and demos for Autodiff Engine (combined)...")
    unittest.main(argv=["first-arg-is-ignored"], exit=False)

    print("Running linear regression demo...")
    train_linear_demo()

    print("Running MLP demo (Adam)...")
    train_mlp_demo()
