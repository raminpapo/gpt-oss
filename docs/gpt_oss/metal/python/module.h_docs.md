# Documentation: module.h

## File Metadata
- **Path**: `gpt_oss/metal/python/module.h`
- **Size**: 421 bytes
- **Extension**: .h
- **Type**: Other

## Original Source

```c
#include <Python.h>

#include <gpt-oss.h>

typedef struct {
    PyObject_HEAD
    gptoss_model_t handle;
} PyGPTOSSModel;

typedef struct {
    PyObject_HEAD
    gptoss_tokenizer_t handle;
} PyGPTOSSTokenizer;

typedef struct {
    PyObject_HEAD
    gptoss_context_t handle;
} PyGPTOSSContext;

extern PyTypeObject PyGPTOSSModel_Type;
extern PyTypeObject PyGPTOSSTokenizer_Type;
extern PyTypeObject PyGPTOSSContext_Type;

```

## High-Level Overview

This file contains 23 lines of code.

## Detailed Walkthrough

See source code above for detailed implementation.

## Usage Examples

No explicit usage examples found in the file. Refer to tests or related documentation.

## Related Files

No related files detected through imports.

## Testing

No explicit testing information found.

