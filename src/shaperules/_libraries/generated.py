"""Each library's `ElementTypes`, built from the module `tools/generate_tables.py` wrote for it.

`numpy_types` holds NumPy's, and reads its ufunc tables from `_tables`.
The other libraries' modules are imported only when their types are
asked for, so that importing the package does not read them.
"""
from __future__ import annotations

import importlib
from functools import cache
from types import ModuleType

from .elements import PYTHON_TYPES
from .records import ComplexValues, ElementTypes, FloatValues, IntValues

MODULES = ("numpy", "torch", "jax32", "jax64", "mlx", "array-api-strict")
"""The libraries whose types are generated: JAX once per mode. A module's name has `_` for the name's `-`."""


def element_types(module: ModuleType) -> ElementTypes:
    """The `ElementTypes` of a generated module."""
    # A module written before a table was added has none of it: the generator must still import the package.
    int_values = float_values = complex_values = None
    if hasattr(module, "INT_PRODUCTS"):
        int_values = IntValues(
            probes=module.INT_PROBES,
            profiles=module.INT_PROFILES,
            profile_chars=module.PROFILE_CHARS,
            cells=module.INT_CELLS,
            result_type=module.INT_RESULT_TYPE,
            products=module.INT_PRODUCTS,
            operators=getattr(module, "INT_OPERATORS", {}),
        )
    if hasattr(module, "FLOAT_CELLS"):
        float_values = FloatValues(
            module.FLOAT_PROBES, module.FLOAT_PROFILES, module.PROFILE_CHARS, module.FLOAT_CELLS,
            getattr(module, "FLOAT_OPERATORS", {}),
        )
    if hasattr(module, "COMPLEX_CELLS"):
        complex_values = ComplexValues(
            module.COMPLEX_PROBES, module.COMPLEX_PROFILES, module.PROFILE_CHARS, module.COMPLEX_CELLS,
            getattr(module, "COMPLEX_OPERATORS", {}),
        )
    by_name = {scalar.__name__: scalar for scalar in PYTHON_TYPES}
    return ElementTypes(
        version=module.VERSION,
        names=module.NAMES,
        kinds=module.KINDS,
        aliases=module.ALIASES,
        weak_default={by_name[name]: dtype for name, dtype in module.WEAK_DEFAULT.items()},
        inputs=module.INPUTS,
        promotion=module.PROMOTION,
        can_cast=module.CAN_CAST,
        castings=module.CASTINGS,
        weak={by_name[name]: cells for name, cells in module.WEAK.items()},
        unary=module.UNARY,
        binary=module.BINARY,
        reductions=module.REDUCTIONS,
        methods=module.UFUNC_METHODS,
        products=module.PRODUCTS,
        int_values=int_values,
        float_values=float_values,
        complex_values=complex_values,
        operators=getattr(module, "OPERATORS", {}),
        operators_reflect=getattr(module, "OPERATORS_REFLECT", False),
        operators_apart=getattr(module, "OPERATORS_APART", {}),
        result_type_pairs=getattr(module, "RESULT_TYPE_PAIRS", ""),
    )


@cache
def load(library: str) -> ElementTypes:
    """The element types of one of `MODULES`, read once."""
    if library not in MODULES:
        raise ValueError(f"no generated element types for {library!r}; there are {', '.join(MODULES)}")
    return element_types(importlib.import_module(f"{__package__}.{library.replace('-', '_')}_types"))
