# Documentation: rng.h

## File Metadata
- **Path**: `gpt_oss/metal/source/include/internal/rng.h`
- **Size**: 466 bytes
- **Extension**: .h
- **Type**: Other

## Original Source

```c
#pragma once

#include <stdint.h>

inline static uint32_t rng_squares32(uint64_t offset, uint64_t seed) {
    const uint64_t y = offset * seed;
    const uint64_t z = y + seed;

    /* Round 1 */
    uint64_t x = y * y + y;
    x = (x >> 32) | (x << 32);

    /* Round 2 */
    x = x * x + z;
    x = (x >> 32) | (x << 32);

    /* Round 3 */
    x = x * x + y;
    x = (x >> 32) | (x << 32);

    /* Round 4 */
    x = x * x + z;
    return (uint32_t) (x >> 32);
}

```

## High-Level Overview

This file contains 25 lines of code.

## Detailed Walkthrough

See source code above for detailed implementation.

## Usage Examples

No explicit usage examples found in the file. Refer to tests or related documentation.

## Related Files

No related files detected through imports.

## Testing

No explicit testing information found.

