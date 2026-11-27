"""A direct HTTP client used as a non-LLM workflow node."""

import asyncio
import json
import logging
from typing import Any
from urllib.request import urlopen


REST_URL = 'https://jsonplaceholder.typicode.com/todos/1'
logger = logging.getLogger(__name__)


# Blocking HTTP helper: fetches and validates the sample todo for the node.
def _read_sample_todo() -> dict[str, Any]:
    with urlopen(REST_URL, timeout=20) as response:
        body = response.read(65537)
    if len(body) > 65536:
        raise ValueError('JSONPlaceholder response exceeds 65536 bytes')
    data = json.loads(body)
    if (
        not isinstance(data, dict)
        or type(data.get('userId')) is not int
        or type(data.get('id')) is not int
        or data['id'] != 1
        or not isinstance(data.get('title'), str)
        or not data['title'].strip()
        or type(data.get('completed')) is not bool
    ):
        raise ValueError('JSONPlaceholder returned an invalid todo')
    return {
        'userId': data['userId'],
        'id': data['id'],
        'title': data['title'],
        'completed': data['completed'],
    }


# Non-LLM workflow node: runs the blocking REST lookup in a worker thread.
async def rest_client() -> dict[str, Any]:
    """Fetch the fixed sample todo from JSONPlaceholder via HTTP GET."""
    logger.info('Fetching JSONPlaceholder sample todo')
    result = await asyncio.to_thread(_read_sample_todo)
    logger.info('JSONPlaceholder sample todo fetched')
    return result
