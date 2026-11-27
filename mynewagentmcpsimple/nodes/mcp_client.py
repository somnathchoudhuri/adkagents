"""A direct Python MCP client used as a non-LLM workflow node."""

import logging

from mcp import ClientSession, types
from mcp.client.streamable_http import streamable_http_client


DEEPWIKI_URL = 'https://mcp.deepwiki.com/mcp'
REPOSITORY = 'python/cpython'
QUESTION = 'What is the Python with-as command?'
TOOL_NAME = 'ask_wiki_question'
REQUEST_TIMEOUT = 180.0
logger = logging.getLogger(__name__)


# Async helper function: retrieves every page of the MCP server's tool list.
async def _list_tools(session: ClientSession) -> list[str]:
    names: list[str] = []
    seen_cursors: set[str] = set()
    params: types.PaginatedRequestParams | None = None
    while True:
        page = await session.list_tools(params=params)
        names.extend(tool.name for tool in page.tools)
        cursor = page.next_cursor
        if not cursor:
            return names
        if cursor in seen_cursors:
            raise RuntimeError('DeepWiki MCP tool listing repeated a cursor')
        seen_cursors.add(cursor)
        params = types.PaginatedRequestParams(cursor=cursor)


# Async Python function: directly calls DeepWiki without an LLM agent.
async def mcp_client() -> str:
    """Discover and call the fixed DeepWiki tool, returning its text answer."""
    async with streamable_http_client(DEEPWIKI_URL) as (read_stream, write_stream):
        async with ClientSession(
            read_stream, write_stream, read_timeout_seconds=REQUEST_TIMEOUT
        ) as session:
            await session.initialize()
            names = await _list_tools(session)
            logger.info('DeepWiki MCP tools available: %s', ', '.join(names))
            if TOOL_NAME in names:
                logger.info('Calling DeepWiki MCP tool %s for %s', TOOL_NAME, REPOSITORY)
                result = await session.call_tool(
                    TOOL_NAME,
                    arguments={'repoName': REPOSITORY, 'question': QUESTION},
                )
            else:
                result = None

    if result is None:
        raise RuntimeError(f'DeepWiki MCP tool {TOOL_NAME!r} is unavailable')

    texts = [
        part.text
        for part in result.content
        if isinstance(part, types.TextContent) and part.text.strip()
    ]
    if result.is_error:
        details = '; '.join(texts) or 'No error details were returned'
        raise RuntimeError(f'DeepWiki MCP tool failed: {details}')
    if not texts:
        raise RuntimeError('DeepWiki MCP tool returned no text answer')

    logger.info('DeepWiki MCP tool %s completed', TOOL_NAME)
    return '\n\n'.join(texts)
