# Documentation: providers.ts

## File Metadata
- **Path**: `compatibility-test/providers.ts`
- **Size**: 480 bytes
- **Extension**: .ts
- **Type**: Source Code

## Original Source

```typescript
export const PROVIDERS = {
  vllm: {
    apiBaseUrl: "http://localhost:8000/v1",
    apiKey: "vllm",
    apiType: ["responses", "chat"], // choose from responses, chat, or both
    modelName: "openai/gpt-oss-120b",
    providerDetails: {
      // add any provider-specific details here. These will be passed as part of every request
      // for example to fix the provider for openrouter, you can do:
      // provider: {
      //   only: ["example"],
      // },
    },
  },
};

```

## High-Level Overview

This TypeScript/JavaScript file contains 1 export(s) and 0 interface(s).

## Detailed Walkthrough

### TypeScript/JavaScript Components



## Usage Examples

No explicit usage examples found in the file. Refer to tests or related documentation.

## Related Files

No related files detected through imports.

## Testing

No explicit testing information found.

