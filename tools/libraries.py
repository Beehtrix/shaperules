"""The array libraries NumPy is compared with: one adapter per library.

An adapter says what a NumPy call means in another library. `calls(name)`
gives the library calls that stand for the NumPy function `name`, each a
function that takes NumPy's arguments (arrays of the library) and makes the
library's call: `concatenate(arrays, axis=1)` becomes `torch.cat(arrays,
dim=1)`. Usually there is one. torch's `max` is two, `torch.max` and
`torch.amax`, which take different arguments, and each is measured. An
empty list means the library has no counterpart. An argument with no
counterpart, such as `axis=None` for `torch.cat`, raises `NoCounterpart`.

Each factory imports its library inside, so that importing this file needs
NumPy only: `tests/oracle.py` imports it in the default suite, where torch
and JAX are not installed. `tools/` is not a package; the file is loaded by
path, like the table generator.

The factories are `numpy()`, `torch()`, `jax(x64)`, `array_api_strict()`
and `mlx()`, and `load(name)` takes the names of `NAMES`. JAX's 64-bit mode
is global to a process, so `jax(x64)` sets it, and the comparison runs each
library in a process of its own.
"""
from __future__ import annotations

import os
import re
import warnings
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

NAMES = ("numpy", "torch", "jax32", "jax64", "array-api-strict", "mlx")
"""The libraries `load` knows: JAX once per mode."""

TITLES = {
    "numpy": "NumPy",
    "torch": "torch",
    "jax32": "JAX, 32-bit",
    "jax64": "JAX, 64-bit",
    "array-api-strict": "array-api-strict",
    "mlx": "MLX",
}

# NumPy's fourteen element types, then the ones NumPy does not have, in the
# order the comparison lists them. A library's own list is the names here
# that it can create, see `Library.types`.
NUMPY_TYPES = (
    "bool", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64",
    "float16", "float32", "float64", "complex64", "complex128",
)
MORE_TYPES = (
    "bfloat16", "complex32", "bcomplex32",
    "float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz", "float8_e4m3b11fnuz",
    "float8_e3m4", "float8_e4m3", "float8_e5m3fnu", "float8_e8m0fnu",
)

# A refusal whose message is about the element type, not the shape. The
# tests keep their own element types (`int8`, `float64`), and a library may
# refuse one where NumPy does not: that is recorded apart.
_ELEMENT_TYPE = re.compile(
    r"not implemented for '|expected scalar type|Expected .*dtype|must have the same dtype|"
    r"can't be cast to the desired output type|[Uu]nsupported dtype|does not support .*dtype|"
    r"only supports floating-point dtypes|only supports floating point|floating point or complex",
)


class NoCounterpart(Exception):
    """The library has no counterpart for this call, or for one of its arguments."""


@dataclass(frozen=True)
class Call:
    """One library call that stands for a NumPy call.

    `label` is the library's function as the page prints it, `note` how
    NumPy's arguments are translated, if they are, and `function` takes
    NumPy's arguments and makes the call.
    """

    label: str
    function: Callable[..., Any]
    note: str = ""


def same(namespace: Any, prefix: str, name: str) -> list[Call]:
    """The function of NumPy's name in a namespace, if there is one."""
    function = getattr(namespace, name, None)
    if function is None or not callable(function) or isinstance(function, type):
        return []
    return [Call(f"{prefix}.{name}", function)]


def is_element_type_refusal(error: BaseException) -> bool:
    """Whether a refusal's message is about the element type."""
    return bool(_ELEMENT_TYPE.search(str(error)))


class Library:
    """What a library is to the comparison and to the oracle.

    A subclass fills in `_calls`, the arrays and the names of results.
    """

    name: str = ""
    version: str = ""
    # The element types the library can create, from NUMPY_TYPES then MORE_TYPES.
    types: tuple[str, ...] = ()
    # The type a library makes when asked for one, where it is another (JAX's 32-bit mode).
    narrowed: dict[str, str]

    def __init__(self) -> None:
        self._cache: dict[str, list[Call]] = {}
        self.narrowed = {}

    @property
    def title(self) -> str:
        return TITLES[self.name]

    def calls(self, name: str) -> list[Call]:
        """The library calls that stand for NumPy's `name`; empty where there is none."""
        if name not in self._cache:
            self._cache[name] = self._calls(name)
        return self._cache[name]

    def _calls(self, name: str) -> list[Call]:
        raise NotImplementedError

    def call(self, name: str) -> Callable[..., Any]:
        """The first call for NumPy's `name`, the one the oracle makes."""
        found = self.calls(name)
        if not found:
            def none(*args: object, **keywords: object) -> object:
                raise NoCounterpart(f"{self.name} has no counterpart of numpy.{name}")

            return none
        return found[0].function

    def dtype(self, name: str) -> Any:
        """The library's element type of a NumPy name."""
        raise NotImplementedError

    def ones(self, shape: tuple[int, ...], dtype: str) -> Any:
        """An array of ones: the operand of the element-type tables."""
        raise NotImplementedError

    def zeros(self, shape: tuple[int, ...], dtype: str = "float32") -> Any:
        """An array of zeros: the operand of the shape grid and of the oracle."""
        raise NotImplementedError

    def native(self, value: Any) -> Any:
        """A NumPy array or scalar in a key or an argument, as the library's own."""
        return value

    def is_array(self, value: Any) -> bool:
        raise NotImplementedError

    def type_name(self, dtype: Any) -> str:
        """The name of an element type object of the library."""
        raise NotImplementedError

    def dtype_name(self, result: Any) -> str | None:
        """The element type of a result, or None for what is not an array."""
        return self.type_name(result.dtype) if self.is_array(result) else None

    # The questions of the element-type tables, `tools/generate_tables.py`.

    def kind(self, name: str) -> tuple[str, int]:
        """A type's kind (`b`, `i`, `u`, `f`, `c`) and size in bytes."""
        raise NotImplementedError

    def promote(self, a: str, b: str) -> str:
        """The type the library promotes two arrays of these types to."""
        return self.result_type(a, b)

    def result_type(self, *operands: Any) -> str:
        """The library's own promotion of several operands: a type's name stands for an array of it.

        Raises `NoCounterpart` where the library has no call that promotes these together.
        """
        raise NotImplementedError

    castings: tuple[str, ...] = ("safe",)
    """The casting rules of NumPy's the library's `can_cast` takes, from the strictest.

    A library whose `can_cast` takes none answers its own rule for the default, `"safe"`.
    """

    def can_cast(self, a: str, b: str, casting: str = "safe") -> bool:
        """Whether the library says it casts the first type to the second under one of `castings`."""
        raise NotImplementedError

    def scalar_type(self, value: Any) -> str:
        """The type of the array the library makes of a Python number alone."""
        raise NotImplementedError

    def _operand(self, operand: Any) -> Any:
        """What stands for an operand of `result_type`: an array of one element of a type, or of none of `0d:<type>`."""
        if not isinstance(operand, str):
            return operand
        if operand.startswith("0d:"):
            return self.ones((), operand[3:])
        return self.ones((1,), operand)

    def result(self, function: Callable[..., Any], args: tuple[Any, ...]) -> Any:
        """What `function(*args)` returns, for a cell of the element-type tables; it raises what the call raises."""
        return function(*args)

    def operand(self, shape: tuple[int, ...], dtype: str = "float32") -> Any:
        """An operand of the oracle's calls, for `made`: an array of zeros."""
        return self.zeros(shape, dtype)

    def made(self, name: str, args: tuple[Any, ...], keywords: dict[str, Any]) -> Any:
        """What the call for NumPy's `name` returns, for the oracle of the tests; it raises what the call raises."""
        return self.call(name)(*args, **keywords)

    def shape_of(self, result: Any) -> tuple[int, ...]:
        """The shape of a result: an array's, or a tuple of sizes."""
        if hasattr(result, "shape"):
            return tuple(int(size) for size in result.shape)
        if isinstance(result, (tuple, list)) and all(isinstance(size, (int, np.integer)) for size in result):
            return tuple(int(size) for size in result)
        if isinstance(result, (tuple, list)) and result and hasattr(result[0], "shape"):
            return self.shape_of(result[0])
        return tuple(np.shape(result))

    def classify(self, error: BaseException) -> str:
        """The name the comparison keeps for an exception: its class."""
        return type(error).__name__

    def answer(self, function: Callable[..., Any], operands: Any) -> tuple[int, ...] | BaseException:
        """The shape of `function(*arrays)`, or the exception it raises.

        `operands` is a list whose items are `(shape, dtype)` pairs or lists
        of them; each pair becomes an array of zeros.
        """
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return self.shape_of(function(*self._arrays(operands)))
        except Exception as error:  # noqa: BLE001 - the exception is the answer
            return error

    def _arrays(self, operands: Any) -> list[Any]:
        return [
            [self.zeros(*one) for one in operand] if isinstance(operand, list) else self.zeros(*operand)
            for operand in operands
        ]


def _numpy_style_dtype(dtype: Any) -> str:
    return np.dtype(dtype).name


# NumPy.


class _NumPy(Library):
    name = "numpy"

    def __init__(self) -> None:
        super().__init__()
        self.version = np.__version__
        self.types = NUMPY_TYPES

    def _calls(self, name: str) -> list[Call]:
        if name == "index":
            return [Call("a[key]", lambda a, key: a[key])]
        if "." in name:
            ufunc, method = name.split(".")
            return same(getattr(np, ufunc, None), f"np.{ufunc}", method)
        return same(np, "np", name)

    def dtype(self, name: str) -> Any:
        return np.dtype(name)

    def ones(self, shape: tuple[int, ...], dtype: str) -> Any:
        return np.ones(shape, dtype=dtype)

    def zeros(self, shape: tuple[int, ...], dtype: str = "float32") -> Any:
        return np.zeros(shape, dtype=dtype)

    def is_array(self, value: Any) -> bool:
        return isinstance(value, (np.ndarray, np.generic))

    def type_name(self, dtype: Any) -> str:
        return np.dtype(dtype).name

    def kind(self, name: str) -> tuple[str, int]:
        return np.dtype(name).kind, np.dtype(name).itemsize

    def result_type(self, *operands: Any) -> str:
        return np.result_type(*(self._operand(operand) for operand in operands)).name

    castings = ("no", "equiv", "safe", "same_kind", "unsafe")

    def can_cast(self, a: str, b: str, casting: str = "safe") -> bool:
        return bool(np.can_cast(np.dtype(a), np.dtype(b), casting))  # type: ignore[arg-type]

    def scalar_type(self, value: Any) -> str:
        return np.asarray(value).dtype.name


def numpy() -> Library:
    """NumPy itself, asked the way the other libraries are."""
    return _NumPy()


# torch.


def _torch_reduce(function: Any, *, values: bool = False, scale: float | None = None, keepdim: bool = True) -> Any:
    """A torch reduction taking NumPy's `axis=` and `keepdims=`.

    `axis=None` leaves `dim` out, and with `keepdims=True` passes
    `dim=None`. `values` takes `.values` of what returns values and indices,
    `scale` divides a quantile's `q`, and `keepdim=False` marks a function
    without that argument.
    """
    import torch

    def reduce(a: Any, *q: Any, axis: Any = None, keepdims: bool = False) -> Any:
        keywords: dict[str, Any] = {}
        if axis is not None:
            keywords["dim"] = tuple(axis) if isinstance(axis, list) else axis
        elif keepdims:
            keywords["dim"] = None
        if keepdims:
            if not keepdim:
                raise NoCounterpart("no keepdim")
            keywords["keepdim"] = True
        args = (q[0] / scale,) if scale is not None and q else q
        result = function(a, *args, **keywords)
        return result.values if values and not isinstance(result, torch.Tensor) else result

    return reduce


class _Torch(Library):
    name = "torch"

    def __init__(self) -> None:
        super().__init__()
        import torch

        self._torch = torch
        self.version = torch.__version__.split("+")[0]
        types = []
        for name in NUMPY_TYPES + MORE_TYPES:
            dtype = getattr(torch, name, None)
            if not isinstance(dtype, torch.dtype):
                continue
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    torch.ones(2, dtype=dtype)
                    torch.zeros(2, dtype=dtype)
            except Exception:  # noqa: BLE001 - a type that cannot be created is not in the list
                continue
            types.append(name)
        self.types = tuple(types)
        self._table = self._build()

    def _build(self) -> dict[str, list[Call]]:
        torch = self._torch
        import torch.nn.functional as functional

        def reduce(name: str, label: str | None = None, note: str = "", **options: Any) -> Call:
            function = getattr(torch, label or name)
            return Call(f"torch.{label or name}", _torch_reduce(function, **options), note)

        dims = "dim=axis, keepdim=keepdims"
        quantile = "dim=axis, keepdim=keepdims"

        def cumulative(function: Any) -> Any:
            def run(a: Any, axis: Any = None) -> Any:
                return function(a.flatten(), dim=0) if axis is None else function(a, dim=axis)

            return run

        def transpose(a: Any, axes: Any = None) -> Any:
            return torch.permute(a, tuple(reversed(range(a.ndim))) if axes is None else tuple(axes))

        def squeeze(a: Any, axis: Any = None) -> Any:
            return torch.squeeze(a) if axis is None else torch.squeeze(a, axis)

        def concatenate(arrays: Any, axis: Any = 0) -> Any:
            if axis is None:
                raise NoCounterpart("torch.cat has no dim=None")
            return torch.cat(list(arrays), dim=axis)

        def tile(a: Any, reps: Any) -> Any:
            return torch.tile(a, reps if isinstance(reps, int) else tuple(reps))

        def reshape(a: Any, shape: Any) -> Any:
            return torch.reshape(a, shape if isinstance(shape, int) else tuple(shape))

        def repeat(a: Any, repeats: Any, axis: Any = None) -> Any:
            counts = torch.tensor(repeats, dtype=torch.int64) if isinstance(repeats, list) else repeats
            return torch.repeat_interleave(a, counts, dim=axis)

        modes = {"constant": "constant", "edge": "replicate", "reflect": "reflect", "wrap": "circular"}

        def pad(a: Any, pad_width: Any, mode: str = "constant") -> Any:
            if mode not in modes:
                raise NoCounterpart(f"F.pad has no mode {mode!r}")
            try:
                pairs = np.broadcast_to(np.asarray(pad_width, dtype=np.intp), (a.ndim, 2)).tolist()
            except ValueError as error:
                raise NoCounterpart("a pad width with no form as F.pad's list") from error
            return functional.pad(a, [width for pair in reversed(pairs) for width in pair], mode=modes[mode])

        def zeros_like(a: Any, shape: Any = None) -> Any:
            return torch.zeros_like(a) if shape is None else a.new_zeros(shape)

        def result_type(*operands: Any) -> Any:
            if len(operands) != 2:
                raise NoCounterpart("torch.result_type takes two operands")
            return torch.result_type(*operands)

        def index(a: Any, key: Any) -> Any:
            return a[self.native(key)]

        table: dict[str, list[Call]] = {
            "all": [reduce("all", note=dims)],
            "any": [reduce("any", note=dims)],
            "amax": [reduce("amax", note=dims)],
            "amin": [reduce("amin", note=dims)],
            "argmax": [reduce("argmax", note=dims)],
            "argmin": [reduce("argmin", note=dims)],
            "average": [],
            "count_nonzero": [reduce("count_nonzero", note="dim=axis; no keepdim", keepdim=False)],
            "max": [reduce("max", note=dims + "; .values", values=True), reduce("max", "amax", note=dims)],
            "min": [reduce("min", note=dims + "; .values", values=True), reduce("min", "amin", note=dims)],
            "mean": [reduce("mean", note=dims)],
            "median": [reduce("median", note=dims + "; .values", values=True)],
            "nanargmax": [],
            "nanargmin": [],
            "nanmax": [],
            "nanmean": [reduce("nanmean", note=dims)],
            "nanmedian": [reduce("nanmedian", note=dims + "; .values", values=True)],
            "nanmin": [],
            "nanpercentile": [reduce("nanpercentile", "nanquantile", note="q/100, " + quantile, scale=100.0)],
            "nanprod": [],
            "nanquantile": [reduce("nanquantile", note=quantile)],
            "nanstd": [],
            "nansum": [reduce("nansum", note=dims)],
            "nanvar": [],
            "percentile": [reduce("percentile", "quantile", note="q/100, " + quantile, scale=100.0)],
            "prod": [reduce("prod", note=dims)],
            "ptp": [],
            "quantile": [reduce("quantile", note=quantile)],
            "std": [Call("torch.std", lambda a, axis=None, keepdims=False: _std(torch.std, a, axis, keepdims),
                         dims + ", correction=0")],
            "var": [Call("torch.var", lambda a, axis=None, keepdims=False: _std(torch.var, a, axis, keepdims),
                         dims + ", correction=0")],
            "sum": [reduce("sum", note=dims)],
            "cumsum": [Call("torch.cumsum", cumulative(torch.cumsum), "dim=axis; axis=None: of a.flatten(), dim=0")],
            "cumprod": [Call("torch.cumprod", cumulative(torch.cumprod), "dim=axis; axis=None: of a.flatten(), dim=0")],
            "transpose": [Call("torch.permute", transpose, "axes=None: the axes reversed")],
            "swapaxes": [Call("torch.swapaxes", torch.swapaxes)],
            "moveaxis": [Call("torch.moveaxis", torch.moveaxis)],
            "squeeze": [Call("torch.squeeze", squeeze, "dim=axis")],
            "expand_dims": [Call("torch.unsqueeze", lambda a, axis: torch.unsqueeze(a, axis), "dim=axis")],
            "reshape": [Call("torch.reshape", reshape, "a shape as a tuple; one int as it is")],
            "concatenate": [Call("torch.cat", concatenate, "dim=axis; no dim=None")],
            "stack": [Call("torch.stack", lambda arrays, axis=0: torch.stack(list(arrays), dim=axis), "dim=axis")],
            "hstack": [Call("torch.hstack", lambda arrays: torch.hstack(list(arrays)))],
            "vstack": [Call("torch.vstack", lambda arrays: torch.vstack(list(arrays)))],
            "dstack": [Call("torch.dstack", lambda arrays: torch.dstack(list(arrays)))],
            "column_stack": [Call("torch.column_stack", lambda arrays: torch.column_stack(list(arrays)))],
            "tensordot": [Call("torch.tensordot", lambda a, b, axes=2: torch.tensordot(a, b, dims=axes), "dims=axes")],
            "vecdot": [Call("torch.linalg.vecdot", lambda a, b, axis=-1: torch.linalg.vecdot(a, b, dim=axis),
                            "dim=axis")],
            "broadcast_arrays": [Call("torch.broadcast_tensors", torch.broadcast_tensors)],
            "clip": [Call("torch.clamp", torch.clamp)],
            "zeros_like": [Call("torch.zeros_like", zeros_like, "shape=: a.new_zeros(shape)")],
            "pad": [Call("torch.nn.functional.pad", pad,
                         "pad_width as a flat list, last axis first; edge: replicate, wrap: circular")],
            "diff": [Call("torch.diff", lambda a, n=1, axis=-1, prepend=None, append=None:
                          torch.diff(a, n=n, dim=axis, prepend=prepend, append=append), "dim=axis")],
            "tile": [Call("torch.tile", tile, "reps a sequence as a tuple")],
            "repeat": [Call("torch.repeat_interleave", repeat, "dim=axis; a list of counts as a tensor")],
            "result_type": [Call("torch.result_type", result_type, "two operands only")],
            # `torch.equal` is NumPy's `array_equal`: one answer for the two tensors.
            "equal": [Call("torch.eq", torch.eq)],
            "index": [Call("a[key]", index, "index arrays as tensors")],
        }
        return table

    def _calls(self, name: str) -> list[Call]:
        if name in self._table:
            return self._table[name]
        if "." in name:
            return []  # ufunc methods: torch has none
        torch = self._torch
        for candidate in (name, *_ALIASES.get(name, ())):
            spaces = (("torch", torch), ("torch.special", torch.special), ("torch.linalg", torch.linalg))
            for prefix, namespace in spaces:
                found = same(namespace, prefix, candidate)
                if found:
                    return found
        return []

    def dtype(self, name: str) -> Any:
        return getattr(self._torch, name)

    def ones(self, shape: tuple[int, ...], dtype: str) -> Any:
        return self._torch.ones(shape, dtype=self.dtype(dtype))

    def zeros(self, shape: tuple[int, ...], dtype: str = "float32") -> Any:
        return self._torch.zeros(shape, dtype=self.dtype(_numpy_style_dtype(dtype) if dtype != "bool" else "bool"))

    def native(self, value: Any) -> Any:
        if isinstance(value, tuple):
            return tuple(self.native(item) for item in value)
        if isinstance(value, (np.ndarray, np.generic)):
            return self._torch.from_numpy(np.array(value))
        return value

    def is_array(self, value: Any) -> bool:
        return isinstance(value, self._torch.Tensor)

    def type_name(self, dtype: Any) -> str:
        return str(dtype).removeprefix("torch.")

    def kind(self, name: str) -> tuple[str, int]:
        dtype = self.dtype(name)
        if dtype == self._torch.bool:
            kind = "b"
        elif dtype.is_complex:
            kind = "c"
        elif dtype.is_floating_point or name.startswith("float8"):
            kind = "f"
        else:
            kind = "i" if dtype.is_signed else "u"
        return kind, dtype.itemsize

    def result_type(self, *operands: Any) -> str:
        """`torch.result_type` of two operands; of more, `torch.cat` of arrays, its only promotion of several."""
        torch = self._torch
        if len(operands) == 2:
            return self.type_name(torch.result_type(*(self._operand(operand) for operand in operands)))
        if not all(isinstance(operand, str) for operand in operands):
            raise NoCounterpart("torch promotes Python numbers with one other operand only")
        return self.type_name(torch.cat([self._operand(operand) for operand in operands]).dtype)

    def can_cast(self, a: str, b: str, casting: str = "safe") -> bool:
        # torch's `can_cast` takes no casting rule: its own is the one there is.
        assert casting == "safe", casting
        return bool(self._torch.can_cast(self.dtype(a), self.dtype(b)))

    def scalar_type(self, value: Any) -> str:
        return self.type_name(self._torch.tensor(value).dtype)

    def shape_of(self, result: Any) -> tuple[int, ...]:
        if isinstance(result, self._torch.Size):
            return tuple(int(size) for size in result)
        return super().shape_of(result)


def _std(function: Any, a: Any, axis: Any, keepdims: bool) -> Any:
    keywords: dict[str, Any] = {"correction": 0}
    if axis is not None:
        keywords["dim"] = tuple(axis) if isinstance(axis, list) else axis
    elif keepdims:
        keywords["dim"] = None
    if keepdims:
        keywords["keepdim"] = True
    return function(a, **keywords)


# Names NumPy has that another library spells differently, tried in order
# after NumPy's own name.
_ALIASES = {
    "power": ("pow",), "left_shift": ("bitwise_left_shift",), "right_shift": ("bitwise_right_shift",),
    "invert": ("bitwise_not", "bitwise_invert"), "bitwise_not": ("bitwise_invert",),
    "bitwise_invert": ("bitwise_not",), "mod": ("remainder",), "true_divide": ("divide",),
    "absolute": ("abs",), "conjugate": ("conj",), "rint": ("round",),
    "arccos": ("acos",), "arccosh": ("acosh",), "arcsin": ("asin",), "arcsinh": ("asinh",),
    "arctan": ("atan",), "arctanh": ("atanh",), "arctan2": ("atan2",),
    "cumsum": ("cumulative_sum",), "cumprod": ("cumulative_prod",),
}


def torch() -> Library:
    """torch, on the CPU."""
    return _Torch()


# JAX.


class _Eagerly(Exception):
    """Raised while tracing by a JAX call whose answer only an eager call gives."""


class _Jax(Library):
    def __init__(self, x64: bool, eager: bool = False) -> None:
        super().__init__()
        os.environ.setdefault("JAX_PLATFORMS", "cpu")
        import jax

        jax.config.update("jax_enable_x64", x64)
        if "JAX_TRACEBACK_FILTERING" not in os.environ:
            # JAX trims its own frames from the traceback of every exception:
            # 2 to 3 ms a refusal, against 0.1 ms untrimmed. Only the class
            # and the message are read here.
            jax.config.update("jax_traceback_filtering", "off")
        import jax.numpy as jnp

        self._jax, self._jnp = jax, jnp
        self.name = "jax64" if x64 else "jax32"
        self.version = jax.__version__
        self.eager = eager
        self.asked: Counter[str] = Counter()
        self._ones: dict[tuple[tuple[int, ...], str], Any] = {}
        types = []
        for name in NUMPY_TYPES + MORE_TYPES:
            dtype = getattr(jnp, name, None)
            if dtype is None:
                continue
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    made = jnp.ones(2, dtype=dtype)
            except Exception:  # noqa: BLE001 - a type that cannot be created is not in the list
                continue
            types.append(name)
            if made.dtype.name != name:
                self.narrowed[name] = made.dtype.name
        self.types = tuple(types)
        errors = jax.errors
        self._tracing = tuple(
            getattr(errors, name)
            for name in (
                "ConcretizationTypeError", "NonConcreteBooleanIndexError", "TracerArrayConversionError",
                "TracerIntegerConversionError", "TracerBoolConversionError",
            )
            if hasattr(errors, name)
        ) + (_Eagerly,)

    def _calls(self, name: str) -> list[Call]:
        jnp = self._jnp
        if name == "index":
            return [Call("a[key]", lambda a, key: a[self.native(key)], "index arrays as JAX arrays")]
        if name == "tile":
            def tile(a: Any, reps: Any) -> Any:
                # Tracing multiplies a negative count into a shape, which
                # compiling then refuses, even where the size is 0.
                if isinstance(a, self._jax.core.Tracer) and any(r < 0 for r in np.atleast_1d(reps)):
                    raise _Eagerly
                return jnp.tile(a, reps)

            return [Call("jnp.tile", tile, "made eagerly when a count is negative")]
        if name == "repeat":
            return [Call("jnp.repeat", lambda a, repeats, axis=None: jnp.repeat(
                a, jnp.asarray(repeats, dtype=int) if isinstance(repeats, list) else repeats, axis=axis),
                "a list of counts as an array")]
        if "." in name:
            ufunc, method = name.split(".")
            return same(getattr(jnp, ufunc, None), f"jnp.{ufunc}", method)
        for candidate in (name, *_ALIASES.get(name, ())):
            found = same(jnp, "jnp", candidate)
            if found:
                return found
        return []

    def dtype(self, name: str) -> Any:
        return np.dtype(getattr(self._jnp, name))

    def ones(self, shape: tuple[int, ...], dtype: str) -> Any:
        # Made once per shape and type: the tables and the proofs ask for the
        # same few arrays about a million times, and JAX's arrays do not change.
        made = self._ones.get((shape, dtype))
        if made is None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                made = self._ones[shape, dtype] = self._jnp.asarray(np.ones(shape, dtype=self.dtype(dtype)))
        return made

    def zeros(self, shape: tuple[int, ...], dtype: str = "float32") -> Any:
        # From host memory: no compiled computation per shape.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return self._jnp.asarray(np.zeros(shape, dtype=np.dtype(dtype)))

    def native(self, value: Any) -> Any:
        if isinstance(value, tuple):
            return tuple(self.native(item) for item in value)
        if isinstance(value, (np.ndarray, np.generic)):
            return self._jnp.asarray(value)
        return value

    def is_array(self, value: Any) -> bool:
        return isinstance(value, self._jax.Array)

    def type_name(self, dtype: Any) -> str:
        return np.dtype(dtype).name

    def kind(self, name: str) -> tuple[str, int]:
        jnp = self._jnp
        dtype = jnp.dtype(getattr(jnp, name))
        for kind, category in (
            ("b", jnp.bool_), ("c", jnp.complexfloating), ("f", jnp.floating),
            ("i", jnp.signedinteger), ("u", jnp.unsignedinteger),
        ):
            if jnp.issubdtype(dtype, category):
                return kind, dtype.itemsize
        raise ValueError(f"no kind for {name}")

    def result_type(self, *operands: Any) -> str:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return self.type_name(self._jnp.result_type(*(self._operand(operand) for operand in operands)))

    castings = ("no", "equiv", "safe", "same_kind", "unsafe")

    def can_cast(self, a: str, b: str, casting: str = "safe") -> bool:
        return bool(self._jnp.can_cast(self.dtype(a), self.dtype(b), casting))

    def scalar_type(self, value: Any) -> str:
        return self.type_name(self._jnp.asarray(value).dtype)

    def answer(self, function: Callable[..., Any], operands: Any) -> tuple[int, ...] | BaseException:
        """As `Library.answer`, traced with `jax.eval_shape` unless `eager`.

        JAX compiles each operation for each new shape, and tracing alone
        gives the same shape or raises the same exception: every check on
        a shape is made while tracing. A call that needs a concrete array
        while tracing (a boolean mask built from an operand) is made eagerly,
        and so is one whose traced shape has a negative size, which tracing
        lets through and compiling refuses (`tile(a, -1)`).
        """
        if self.eager or not operands:
            return super().answer(function, operands)
        jax = self._jax

        def struct(shape: tuple[int, ...], dtype: str) -> Any:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return jax.ShapeDtypeStruct(shape, self._jnp.dtype(dtype))

        structs = [
            [struct(*one) for one in operand] if isinstance(operand, list) else struct(*operand)
            for operand in operands
        ]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                shape = self.shape_of(jax.eval_shape(function, *structs))
        except self._tracing:
            return super().answer(function, operands)
        except Exception as error:  # noqa: BLE001 - the exception is the answer
            return error
        if any(size < 0 for size in shape):
            return super().answer(function, operands)
        return shape

    def operand(self, shape: tuple[int, ...], dtype: str = "float32") -> Any:
        """As `Library.operand`, but a shape and an element type with no array behind them, unless `eager`.

        `made` traces the call with it, and makes the array of zeros only
        for a call it must make eagerly. JAX compiles a program for each
        new shape even to make an array from NumPy's (`jnp.asarray`, 3 ms).
        """
        if self.eager:
            return self.zeros(shape, dtype)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return self._jax.ShapeDtypeStruct(tuple(shape), self._jax.dtypes.canonicalize_dtype(np.dtype(dtype)))

    def _filled(self, value: Any, fill: Callable[[Any], Any]) -> Any:
        """`value` with each operand in it, also in a list, a tuple or a dict, replaced by `fill` of it."""
        if isinstance(value, self._jax.ShapeDtypeStruct):
            return fill(value)
        if type(value) in (list, tuple):
            return type(value)(self._filled(item, fill) for item in value)
        if type(value) is dict:
            return {key: self._filled(item, fill) for key, item in value.items()}
        return value

    def made(self, name: str, args: tuple[Any, ...], keywords: dict[str, Any]) -> Any:
        """As `Library.made`, traced instead of run, unless `eager`.

        Called eagerly, JAX compiles each operation for each new shape, and
        that is most of what the property tests spend. Here the call is
        traced, each operand of `operand` by its shape and element type, and
        every other argument as it is: an axis stays the number it is, and
        the arrays of an index key, made before tracing, keep their values,
        which a mask is read by. Every check on a shape is made while
        tracing. What is returned is what the call returned while traced,
        whose arrays are tracers: they have a shape and no value. What the
        call raises while traced is raised.

        A call that needs an operand's values while tracing is made eagerly,
        on arrays of zeros (`repeat` by a list of counts), and so is one
        whose traced shape has a negative size, which tracing lets through
        and compiling refuses (`tile(a, -1)`). `asked` counts the calls, and
        of them the ones made eagerly.
        """
        function = self.call(name)
        if self.eager:
            return function(*args, **keywords)
        if name == "index":
            args = (args[0], self.native(args[1]), *args[2:])
        operands: list[Any] = []
        self._filled((args, keywords), operands.append)
        if not operands:
            return function(*args, **keywords)
        self.asked["made"] += 1
        returned: list[Any] = []

        def traced(*arrays: Any) -> tuple[()]:
            given = iter(arrays)
            filled_args, filled_keywords = self._filled((args, keywords), lambda operand: next(given))
            returned.append(function(*filled_args, **filled_keywords))
            return ()

        try:
            self._jax.jit(traced).trace(*operands)
            eagerly = any(size < 0 for size in self.shape_of(returned[0]))
        except self._tracing:
            eagerly = True
        if eagerly:
            self.asked["made eagerly"] += 1
            filled_args, filled_keywords = self._filled(
                (args, keywords), lambda operand: self.zeros(operand.shape, operand.dtype.name)
            )
            return function(*filled_args, **filled_keywords)
        return returned[0]

    def result(self, function: Callable[..., Any], args: tuple[Any, ...]) -> Any:
        """As `Library.result`, traced and lowered instead of run, unless `eager`.

        Called eagerly, each of JAX's functions is compiled for its element
        types and shape, and the compiling is most of the time a cell takes.
        Here the call is traced and lowered to the program that would be
        compiled, and no further. Each array among `args` is traced by its
        shape and element type; a Python number stays the number it is, weak
        and with its value. What is returned is what the function returned
        while traced, whose arrays are tracers: they have an element type
        and no value. What the function raises while traced is raised, and
        so is what lowering raises: JAX makes some of its checks there, and
        tracing alone answers a type for `argmax` and `argmin` of a complex
        array, which lowering refuses as the eager call does.

        A call with no array is traced too, and that takes it off a path
        that depends on what ran before: eagerly, `isfinite` of a Python int
        past int64 raises `OverflowError` in a new process, and answers
        `bool` where `isfinite` was first called with an int that fits and
        the compiled program of that call is still among the 8192 that JAX
        keeps. Traced, it raises.

        A call that needs a value while tracing is made eagerly; no cell of
        the tables does on 0.12.1. `asked` counts the cells, and of them the
        ones made eagerly.
        """
        self.asked["cells"] += 1
        if self.eager:
            return function(*args)
        jax = self._jax
        places = [i for i, arg in enumerate(args) if isinstance(arg, jax.Array)]
        structs = [
            jax.ShapeDtypeStruct(args[i].shape, args[i].dtype, weak_type=args[i].weak_type) for i in places
        ]
        returned = []

        def traced(*arrays: Any) -> tuple[Any, ...]:
            filled = list(args)
            for place, array in zip(places, arrays, strict=True):
                filled[place] = array
            result = function(*filled)
            returned.append(result)
            # The arrays returned are the program's outputs: lowering leaves out what no output needs.
            return tuple(out for out in (result if isinstance(result, tuple) else (result,)) if self.is_array(out))

        try:
            jax.jit(traced).trace(*structs).lower()
        except self._tracing:
            self.asked["eagerly"] += 1
            return function(*args)
        return returned[0]


def jax(x64: bool = False, eager: bool = False) -> Library:
    """JAX on the CPU, in 32-bit mode or 64-bit mode. Call it once per process."""
    return _Jax(x64, eager)


# array-api-strict.


class _Strict(Library):
    name = "array-api-strict"

    def __init__(self) -> None:
        super().__init__()
        import array_api_strict as xp

        self._xp = xp
        self.version = f"{xp.__version__} (standard {xp.__array_api_version__})"
        self.types = tuple(name for name in NUMPY_TYPES + MORE_TYPES if hasattr(xp, name))

    def _calls(self, name: str) -> list[Call]:
        xp = self._xp

        def transpose(a: Any, axes: Any = None) -> Any:
            return xp.permute_dims(a, tuple(reversed(range(a.ndim))) if axes is None else tuple(axes))

        def squeeze(a: Any, axis: Any = None) -> Any:
            # `axis=None` is asked as it is: the standard's squeeze needs its axes named, and refuses it.
            return xp.squeeze(a, axis=axis)

        def cumulative(a: Any, axis: Any = None) -> Any:
            return xp.cumulative_sum(xp.reshape(a, (-1,)) if axis is None else a, axis=0 if axis is None else axis)

        def zeros_like(a: Any, shape: Any = None) -> Any:
            if shape is not None:
                raise NoCounterpart("zeros_like has no shape")
            return xp.zeros_like(a)

        def reduction(function: Any) -> Any:
            def reduce(a: Any, axis: Any = None, keepdims: bool = False) -> Any:
                return function(a, axis=tuple(axis) if isinstance(axis, list) else axis, keepdims=keepdims)

            return reduce

        table: dict[str, list[Call]] = {
            "index": [Call("a[key]", lambda a, key: a[self.native(key)], "index arrays as arrays")],
            "transpose": [Call("xp.permute_dims", transpose, "axes=None: the axes reversed")],
            "concatenate": [Call("xp.concat", lambda arrays, axis=0: xp.concat(list(arrays), axis=axis))],
            "stack": [Call("xp.stack", lambda arrays, axis=0: xp.stack(list(arrays), axis=axis))],
            "squeeze": [Call("xp.squeeze", squeeze, "axis by keyword")],
            "cumsum": [Call("xp.cumulative_sum", cumulative, "axis=None: of the array reshaped to (-1,), axis=0")],
            "zeros_like": [Call("xp.zeros_like", zeros_like, "no shape=")],
            "repeat": [Call("xp.repeat", lambda a, repeats, axis=None: xp.repeat(
                a, xp.asarray(repeats, dtype=xp.int64) if isinstance(repeats, list) else repeats, axis=axis),
                "a list of counts as an int64 array")],
            "tensordot": [Call("xp.tensordot", lambda a, b, axes=2: xp.tensordot(a, b, axes=axes), "axes by keyword")],
            "tile": [Call("xp.tile", lambda a, reps: xp.tile(a, (reps,) if isinstance(reps, int) else tuple(reps)),
                          "reps as a tuple")],
        }
        if name in table:
            return table[name]
        if name in ("sum", "prod", "mean", "std", "var", "max", "min", "any", "all", "argmax", "argmin",
                    "count_nonzero"):
            function = getattr(xp, name, None)
            return [Call(f"xp.{name}", reduction(function))] if function is not None else []
        if "." in name:
            return []
        for candidate in (name, *_ALIASES.get(name, ())):
            for prefix, namespace in (("xp", xp), ("xp.linalg", xp.linalg)):
                found = same(namespace, prefix, candidate)
                if found:
                    return found
        return []

    def dtype(self, name: str) -> Any:
        return getattr(self._xp, name)

    def ones(self, shape: tuple[int, ...], dtype: str) -> Any:
        return self._xp.ones(shape, dtype=self.dtype(dtype))

    def zeros(self, shape: tuple[int, ...], dtype: str = "float32") -> Any:
        return self._xp.zeros(shape, dtype=self.dtype(_numpy_style_dtype(dtype)))

    def native(self, value: Any) -> Any:
        if isinstance(value, tuple):
            return tuple(self.native(item) for item in value)
        if isinstance(value, (np.ndarray, np.bool_)):
            # A NumPy bool is a mask with no axes, as NumPy reads it: a bool array with no axes, not a Python bool.
            return self._xp.asarray(value)
        if isinstance(value, np.generic):
            return value.item()
        return value

    def is_array(self, value: Any) -> bool:
        return isinstance(value, self._xp._array_object.Array)

    def type_name(self, dtype: Any) -> str:
        return str(dtype).removeprefix("array_api_strict.")

    def kind(self, name: str) -> tuple[str, int]:
        xp = self._xp
        dtype = self.dtype(name)
        if dtype == xp.bool:
            return "b", 1
        for kind, category in (("c", "complex floating"), ("f", "real floating"), ("u", "unsigned integer"),
                               ("i", "signed integer")):
            if xp.isdtype(dtype, category):
                info = xp.iinfo(dtype) if kind in "ui" else xp.finfo(dtype)
                return kind, info.bits // 8 * (2 if kind == "c" else 1)
        raise ValueError(name)

    def result_type(self, *operands: Any) -> str:
        return self.type_name(self._xp.result_type(*(self._operand(operand) for operand in operands)))

    def can_cast(self, a: str, b: str, casting: str = "safe") -> bool:
        # The standard's `can_cast` takes no casting rule: its one rule is read as NumPy's "safe".
        assert casting == "safe", casting
        return bool(self._xp.can_cast(self.dtype(a), self.dtype(b)))

    def scalar_type(self, value: Any) -> str:
        return self.type_name(self._xp.asarray(value).dtype)


def array_api_strict() -> Library:
    """array-api-strict: the Array API standard with nothing else, over NumPy."""
    return _Strict()


# MLX.


class _Mlx(Library):
    name = "mlx"

    def __init__(self) -> None:
        super().__init__()
        import mlx.core as mx

        # The CPU, the one device CI can hold and the one with float64.
        mx.set_default_device(mx.cpu)
        self._mx = mx
        self.version = mx.__version__
        self.types = tuple(name for name in NUMPY_TYPES + MORE_TYPES
                           if hasattr(mx, "bool_" if name == "bool" else name))

    def _calls(self, name: str) -> list[Call]:
        mx = self._mx

        def joined(function: Any) -> Any:
            return lambda arrays, axis=0: function(list(arrays), axis=axis)

        def pad(a: Any, pad_width: Any, mode: str = "constant") -> Any:
            if mode not in ("constant", "edge"):
                raise NoCounterpart(f"mx.pad has no mode {mode!r}")
            return mx.pad(a, pad_width, mode=mode)

        def zeros_like(a: Any, shape: Any = None) -> Any:
            return mx.zeros_like(a) if shape is None else mx.zeros(shape, dtype=a.dtype)

        def diff(a: Any, n: int = 1, axis: int = -1, prepend: Any = None, append: Any = None) -> Any:
            if prepend is not None or append is not None:
                raise NoCounterpart("mx.diff has no prepend or append")
            return mx.diff(a, n=n, axis=axis)

        def index(a: Any, key: Any) -> Any:
            # MLX's slice divides by the step as an integer (`normalize_slice`): a step of 0 ends the process
            # with SIGFPE on x86-64 Linux, where CI runs, and selects nothing on Apple silicon. Never asked.
            items = key if isinstance(key, tuple) else (key,)
            if any(isinstance(item, slice) and item.step == 0 for item in items):
                raise NoCounterpart("a slice of step 0 ends MLX's process on x86-64 (SIGFPE)")
            return a[self.native(key)]

        table: dict[str, list[Call]] = {
            "index": [Call("a[key]", index, "index arrays as arrays")],
            "concatenate": [Call("mx.concatenate", joined(mx.concatenate))],
            "stack": [Call("mx.stack", joined(mx.stack))],
            "tile": [Call("mx.tile", lambda a, reps: mx.tile(a, reps if isinstance(reps, int) else list(reps)),
                          "reps a sequence as a list")],
            "pad": [Call("mx.pad", pad, "constant and edge only")],
            "diff": [Call("mx.diff", diff, "no prepend or append")],
            "zeros_like": [Call("mx.zeros_like", zeros_like, "shape=: mx.zeros(shape, dtype=a.dtype)")],
            "divmod": [Call("mx.divmod", lambda a, b: tuple(mx.divmod(a, b)), "the list it returns as a tuple")],
            # NumPy's names that MLX spells otherwise, and only MLX: an alias in `_ALIASES` would find
            # array-api-strict's `max` for `amax` too.
            "amax": [Call("mx.max", mx.max)],
            "amin": [Call("mx.min", mx.min)],
            "deg2rad": [Call("mx.radians", mx.radians)],
            "rad2deg": [Call("mx.degrees", mx.degrees)],
        }
        if name in table:
            return table[name]
        if "." in name:
            return []
        for candidate in (name, *_ALIASES.get(name, ())):
            for prefix, namespace in (("mx", mx), ("mx.linalg", mx.linalg)):
                found = same(namespace, prefix, candidate)
                if found:
                    return found
        return []

    def dtype(self, name: str) -> Any:
        return getattr(self._mx, "bool_" if name == "bool" else name)

    def ones(self, shape: tuple[int, ...], dtype: str) -> Any:
        return self._mx.ones(shape, dtype=self.dtype(dtype))

    def zeros(self, shape: tuple[int, ...], dtype: str = "float32") -> Any:
        return self._mx.zeros(shape, dtype=self.dtype(_numpy_style_dtype(dtype)))

    def native(self, value: Any) -> Any:
        if isinstance(value, tuple):
            return tuple(self.native(item) for item in value)
        if isinstance(value, np.ndarray):
            return self._mx.array(value)
        if isinstance(value, np.generic):
            return value.item()
        return value

    def is_array(self, value: Any) -> bool:
        return isinstance(value, self._mx.array)

    def type_name(self, dtype: Any) -> str:
        name = str(dtype).removeprefix("mlx.core.")
        return "bool" if name == "bool_" else name

    def kind(self, name: str) -> tuple[str, int]:
        mx = self._mx
        dtype = self.dtype(name)
        for kind, category in (("b", mx.bool_), ("c", mx.complexfloating), ("f", mx.floating),
                               ("u", mx.unsignedinteger), ("i", mx.signedinteger)):
            if mx.issubdtype(dtype, category):
                return kind, dtype.size
        raise ValueError(name)

    def result_type(self, *operands: Any) -> str:
        return self.type_name(self._mx.result_type(*(self._operand(operand) for operand in operands)))

    def can_cast(self, a: str, b: str, casting: str = "safe") -> bool:
        assert casting == "safe", casting
        return bool(self._mx.can_cast(self.dtype(a), self.dtype(b)))

    def scalar_type(self, value: Any) -> str:
        return self.type_name(self._mx.array(value).dtype)


def mlx() -> Library:
    """MLX, on the CPU."""
    return _Mlx()


def load(name: str, eager: bool = False) -> Library:
    """The library of one of `NAMES`."""
    if name == "numpy":
        return numpy()
    if name == "torch":
        return torch()
    if name in ("jax32", "jax64"):
        return jax(x64=name == "jax64", eager=eager)
    if name == "array-api-strict":
        return array_api_strict()
    if name == "mlx":
        return mlx()
    raise ValueError(f"no library {name!r}; the libraries are {', '.join(NAMES)}")

