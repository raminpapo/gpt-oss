# Documentation: rng.hpp

## File Metadata
- **Path**: `gpt_oss/metal/source/include/internal/rng.hpp`
- **Size**: 583 bytes
- **Extension**: .hpp
- **Type**: Other

## Original Source

```
#pragma once

#include <cstdint>

namespace gptoss {

namespace rng {

inline static std::uint32_t squares32(std::uint64_t offset, std::uint64_t seed) {
    const std::uint64_t y = offset * seed;
    const std::uint64_t z = y + seed;

    /* Round 1 */
    std::uint64_t x = y * y + y;
    x = (x >> 32) | (x << 32);

    /* Round 2 */
    x = x * x + z;
    x = (x >> 32) | (x << 32);

    /* Round 3 */
    x = x * x + y;
    x = (x >> 32) | (x << 32);

    /* Round 4 */
    x = x * x + z;
    return static_cast<uint32_t>(x >> 32);
}

}  // namespace rng

}  // namespace gptoss

```

## High-Level Overview

This file contains 33 lines of code.

## Detailed Walkthrough

See source code above for detailed implementation.

## Usage Examples

No explicit usage examples found in the file. Refer to tests or related documentation.

## Related Files

No related files detected through imports.

## Testing

No explicit testing information found.

