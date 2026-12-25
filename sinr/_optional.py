"""Optional dependencies, imported on first use with an explicit message when they are missing."""
import importlib


def require(module, extra):
    """Import `module`, or raise an ImportError telling which extra of sinr provides it.

    :param module: Name of the module to import (e.g. "pandas", "matplotlib.pyplot").
    :type module: str
    :param extra: Extra of sinr that installs it (e.g. "eval").
    :type extra: str
    :returns: The imported module.
    """
    try:
        return importlib.import_module(module)
    except ImportError as error:
        raise ImportError(f"'{module}' is required for this feature: install it with "
                          f"pip install 'sinr[{extra}]'") from error


class LazyModule:
    """Module proxy that imports `module` on first attribute access (see `require`)."""

    def __init__(self, module, extra):
        self._module_name = module
        self._extra = extra

    def __getattr__(self, name):
        return getattr(require(self._module_name, self._extra), name)

    def __repr__(self):
        return f"<lazy module {self._module_name!r} (sinr[{self._extra}])>"
