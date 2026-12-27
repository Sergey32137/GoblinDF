"""Dynamic-precision and GEMMul8 DF-RKS lanes for GPU4PySCF 1.9.4."""
import importlib

__all__ = ['dynamic_kernel', 'get_precision', 'install']


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
    module = importlib.import_module('.dynamic', __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value
