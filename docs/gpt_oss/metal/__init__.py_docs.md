# Documentation: __init__.py

## File Metadata
- **Path**: `gpt_oss/metal/__init__.py`
- **Size**: 228 bytes
- **Extension**: .py
- **Type**: Source Code

## Original Source

```python
from importlib import import_module as _im

# Load the compiled extension (gpt_oss.metal._metal)
_ext = _im(f"{__name__}._metal")
globals().update({k: v for k, v in _ext.__dict__.items() if not k.startswith("_")})
del _im, _ext

```

## High-Level Overview

This Python file contains 0 class(es) and 0 function(s).

## Detailed Walkthrough

### Python Components



## Usage Examples

No explicit usage examples found in the file. Refer to tests or related documentation.

## Related Files

- `importlib` (imported)

## Testing

No explicit testing information found.

