"""Check the local MCP protocol without modifying the project."""
import asyncio
from pathlib import Path
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main():
    server = Path(__file__).with_name("project_mcp.py")
    params = StdioServerParameters(command=sys.executable, args=[str(server)])
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            print("Tools:", ", ".join(t.name for t in tools.tools))
            result = await session.call_tool("read_text", {"path": "tools/extract.py", "max_lines": 3})
            print("Read:", "ERROR" if result.isError else "OK")
            if result.isError:
                raise RuntimeError(str(result.content))


if __name__ == "__main__":
    asyncio.run(main())
