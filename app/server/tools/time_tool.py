import datetime
from typing import Any
from llama_index.core.tools import BaseTool, ToolMetadata

class TimeTool(BaseTool):
    """Tool to get the current date and time."""
    
    _metadata: ToolMetadata
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._metadata = ToolMetadata(
            name="time_tool",
            description="Returns the current date and time. Use this when the user asks for the current date or time."
        )

    @property
    def metadata(self) -> ToolMetadata:
        return self._metadata

    def call(self, *args, **kwargs):
        now = datetime.datetime.now()
        return f"The current date and time is: {now.strftime('%Y-%m-%d %H:%M:%S')}"
        
    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.call(*args, **kwargs)

    async def acall(self, *args, **kwargs):
        return self.call(*args, **kwargs)
