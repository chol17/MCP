"""
MCP客户端 - 直接调用服务器方法
"""
from typing import Dict, Any, List
from server.core import MCPServer

class MCPClient:
    """MCP客户端 - 直接调用服务器工具"""
    
    def __init__(self, server: MCPServer):
        self.server = server
    
    def call_tool(self, tool_name: str, **kwargs) -> Any:
        """直接调用工具"""
        return self.server.execute_tool(tool_name, **kwargs)
    
    def list_tools(self) -> List[Dict]:
        """列出可用工具"""
        return self.server.list_tools()
    
    def get_tool_info(self, tool_name: str) -> Dict:
        """获取工具信息"""
        if tool_name not in self.server.tools:
            raise ValueError(f"工具不存在: {tool_name}")
        
        tool_def = self.server.tools[tool_name]
        return {
            'name': tool_def.name,
            'description': tool_def.description,
            'parameters': tool_def.parameters
        }