# Documentation: test_backend.py

## File Metadata
- **Path**: `tests/gpt_oss/tools/simple_browser/test_backend.py`
- **Size**: 2792 bytes
- **Extension**: .py
- **Type**: Source Code

## Original Source

```python
import pytest
from typing import Generator, Any
from unittest import mock
from aiohttp import ClientSession

from gpt_oss.tools.simple_browser.backend import YouComBackend

class MockAiohttpResponse:
    """Mocks responses for get/post requests from async libraries."""

    def __init__(self, json: dict, status: int):
        self._json = json
        self.status = status

    async def json(self):
        return self._json

    async def __aexit__(self, exc_type, exc, tb):
        pass

    async def __aenter__(self):
        return self

def mock_os_environ_get(name: str, default: Any = "test_api_key"):
    assert name in ["YDC_API_KEY"]
    return default

def test_youcom_backend():
    backend = YouComBackend(source="web")
    assert backend.source == "web"

@pytest.mark.asyncio
@mock.patch("aiohttp.ClientSession.get")
async def test_youcom_backend_search(mock_session_get):
    backend = YouComBackend(source="web")
    api_response = {
        "results": {
            "web": [
                {"title": "Web Result 1", "url": "https://www.example.com/web1", "snippets": "Web Result 1 snippets"},
                {"title": "Web Result 2", "url": "https://www.example.com/web2", "snippets": "Web Result 2 snippets"},
            ],
            "news": [
                {"title": "News Result 1", "url": "https://www.example.com/news1", "description": "News Result 1 description"},
                {"title": "News Result 2", "url": "https://www.example.com/news2", "description": "News Result 2 description"},
            ],
        }
    }
    with mock.patch("os.environ.get", wraps=mock_os_environ_get):
        mock_session_get.return_value = MockAiohttpResponse(api_response, 200)
        async with ClientSession() as session:
            result = await backend.search(query="test", topn=10, session=session)
        assert result.title == "test"
        assert result.urls == {"0": "https://www.example.com/web1", "1": "https://www.example.com/web2", "2": "https://www.example.com/news1", "3": "https://www.example.com/news2"}

@pytest.mark.asyncio
@mock.patch("aiohttp.ClientSession.post")
async def test_youcom_backend_fetch(mock_session_get):
    backend = YouComBackend(source="web")
    api_response = [
        {"title": "Fetch Result 1", "url": "https://www.example.com/fetch1", "html": "<div>Fetch Result 1 text</div>"},
    ]
    with mock.patch("os.environ.get", wraps=mock_os_environ_get):
        mock_session_get.return_value = MockAiohttpResponse(api_response, 200)
        async with ClientSession() as session:
            result = await backend.fetch(url="https://www.example.com/fetch1", session=session)
        assert result.title == "Fetch Result 1"
        assert result.text == "\nURL: https://www.example.com/fetch1\nFetch Result 1 text"


    
```

## High-Level Overview

This Python file contains 1 class(es) and 2 function(s).

## Detailed Walkthrough

### Python Components

**Classes:**
- `MockAiohttpResponse`: Class definition

**Functions:**
- `__init__()`: Function definition
- `json()`: Function definition
- `__aexit__()`: Function definition
- `__aenter__()`: Function definition
- `mock_os_environ_get()`: Function definition
- `test_youcom_backend()`: Function definition
- `test_youcom_backend_search()`: Function definition
- `test_youcom_backend_fetch()`: Function definition



## Usage Examples

No explicit usage examples found in the file. Refer to tests or related documentation.

## Related Files

- `pytest` (imported)
- `typing` (imported)
- `unittest` (imported)
- `aiohttp` (imported)
- `gpt_oss.tools.simple_browser.backend` (imported)

## Testing

This is a test file. Run tests using the project's test runner.

