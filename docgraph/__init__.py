# PYTHONDONTWRITEBYTECODE is set machine-wide here. Without .pyc files every
# start compiles this package and its dependencies from source (4-5x slower
# imports). Cache them once per changed file; the global setting stays.
import sys as _sys
_sys.dont_write_bytecode = False
__version__ = "2.0.0"
