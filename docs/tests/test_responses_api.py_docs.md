# Documentation: test_responses_api.py

## File Metadata
- **Path**: `tests/test_responses_api.py`
- **Size**: 1133 bytes
- **Extension**: .py
- **Type**: Source Code

## Original Source

```python
import time

import pytest
from fastapi.testclient import TestClient
from openai_harmony import (
    HarmonyEncodingName,
    load_harmony_encoding,
)

from gpt_oss.responses_api.api_server import create_api_server

encoding = load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS)

fake_tokens = encoding.encode(
    "<|channel|>final<|message|>Hey there<|return|>", allowed_special="all"
)

token_queue = fake_tokens.copy()


def stub_infer_next_token(
    tokens: list[int], temperature: float = 0.0, new_request: bool = False
) -> int:
    global token_queue
    next_tok = token_queue.pop(0)
    if len(token_queue) == 0:
        token_queue = fake_tokens.copy()
    time.sleep(0.1)
    return next_tok


@pytest.fixture
def test_client():
    return TestClient(
        create_api_server(infer_next_token=stub_infer_next_token, encoding=encoding)
    )


def test_health_check(test_client):
    response = test_client.post(
        "/v1/responses",
        json={
            "model": "gpt-oss-120b",
            "input": "Hello, world!",
        },
    )
    print(response.json())
    assert response.status_code == 200

```

## High-Level Overview

This Python file contains 0 class(es) and 3 function(s).

## Detailed Walkthrough

### Python Components

**Functions:**
- `stub_infer_next_token()`: Function definition
- `test_client()`: Function definition
- `test_health_check()`: Function definition



## Usage Examples

No explicit usage examples found in the file. Refer to tests or related documentation.

## Related Files

- `time` (imported)
- `pytest` (imported)
- `fastapi.testclient` (imported)
- `openai_harmony` (imported)
- `gpt_oss.responses_api.api_server` (imported)

## Testing

This is a test file. Run tests using the project's test runner.

