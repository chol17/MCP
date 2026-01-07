"""
MCP核心协议 - 直接方法调用，无需HTTP
适配 LangChain 1.2.1
"""
from typing import Dict, List, Any, Callable, Optional, Union
from dataclasses import dataclass, field
from langchain.tools import BaseTool
from langchain.agents import Tool
from langchain.pydantic_v1 import BaseModel, Field
import inspect
import json

# 为每个工具定义参数模型
class CalculateInput(BaseModel):
    """计算工具的输入参数"""
    expression: str = Field(description="数学表达式，例如：2+3*4")

class GetTimeInput(BaseModel):
    """获取时间工具的输入参数"""
    format_str: Optional[str] = Field(default="%Y-%m-%d %H:%M:%S", description="时间格式字符串")

class SearchWebInput(BaseModel):
    """搜索网页工具的输入参数"""
    query: str = Field(description="搜索关键词")

class ReadFileInput(BaseModel):
    """读取文件工具的输入参数"""
    filepath: str = Field(description="文件路径")

class WriteFileInput(BaseModel):
    """写入文件工具的输入参数"""
    filepath: str = Field(description="文件路径")
    content: str = Field(description="要写入的内容")

@dataclass
class ToolDefinition:
    """工具定义"""
    name: str
    func: Callable
    description: str
    args_schema: Optional[BaseModel] = None
    
    def to_langchain_tool(self) -> BaseTool:
        """转换为LangChain工具"""
        # 创建自定义工具类
        class CustomTool(BaseTool):
            name: str = self.name
            description: str = self.description
            args_schema: Optional[BaseModel] = self.args_schema
            
            def _run(self, *args, **kwargs) -> str:
                """执行工具"""
                return str(self.func(*args, **kwargs))
            
            async def _arun(self, *args, **kwargs) -> str:
                """异步执行工具"""
                return str(self.func(*args, **kwargs))
        
        return CustomTool()

class MCPServer:
    """MCP服务器 - 管理工具集"""
    
    def __init__(self, name: str = "default"):
        self.name = name
        self.tools: Dict[str, ToolDefinition] = {}
        self._initialize_builtin_tools()
    
    def _initialize_builtin_tools(self):
        """初始化内置工具"""
        
        def calculate(expression: str) -> str:
            """计算数学表达式。输入应该是一个数学表达式字符串。"""
            try:
                # 安全地计算表达式
                import math
                safe_dict = {
                    'abs': abs, 'round': round, 'min': min, 'max': max,
                    'sum': sum, 'pow': pow, 'sqrt': math.sqrt,
                    'sin': math.sin, 'cos': math.cos, 'tan': math.tan,
                    'pi': math.pi, 'e': math.e
                }
                # 移除所有不安全的内容
                result = eval(expression, {"__builtins__": {}}, safe_dict)
                return f"计算结果: {result}"
            except Exception as e:
                return f"计算错误: {str(e)}"
        
        def get_time(format_str: str = "%Y-%m-%d %H:%M:%S") -> str:
            """获取当前时间。可以指定时间格式。"""
            from datetime import datetime
            now = datetime.now()
            return f"当前时间: {now.strftime(format_str)}"
        
        def search_web(query: str) -> str:
            """搜索网页。输入搜索关键词。"""
            # 模拟搜索
            return f"搜索结果（模拟）: 关于'{query}'的信息..."
        
        def read_file(filepath: str) -> str:
            """读取文件内容。输入文件路径。"""
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    content = f.read()
                return f"文件内容（前500字符）:\n{content[:500]}..."
            except Exception as e:
                return f"读取文件错误: {str(e)}"
        
        def write_file(filepath: str, content: str) -> str:
            """写入文件。输入文件路径和内容。"""
            try:
                with open(filepath, 'w', encoding='utf-8') as f:
                    f.write(content)
                return f"文件已写入: {filepath}"
            except Exception as e:
                return f"写入文件错误: {str(e)}"
        
        # 注册内置工具
        self.register_tool(
            calculate,
            name="calculate",
            description="计算数学表达式。输入应该是一个数学表达式字符串。",
            args_schema=CalculateInput
        )
        
        self.register_tool(
            get_time,
            name="get_time",
            description="获取当前时间。可以指定时间格式。",
            args_schema=GetTimeInput
        )
        
        self.register_tool(
            search_web,
            name="search_web",
            description="搜索网页。输入搜索关键词。",
            args_schema=SearchWebInput
        )
        
        self.register_tool(
            read_file,
            name="read_file",
            description="读取文件内容。输入文件路径。",
            args_schema=ReadFileInput
        )
        
        self.register_tool(
            write_file,
            name="write_file",
            description="写入文件。输入文件路径和内容。",
            args_schema=WriteFileInput
        )
    
    def register_tool(self, tool_func: Callable, name: str = None, 
                     description: str = None, args_schema: BaseModel = None):
        """注册工具"""
        tool_name = name or tool_func.__name__
        tool_desc = description or tool_func.__doc__ or ""
        
        self.tools[tool_name] = ToolDefinition(
            name=tool_name,
            func=tool_func,
            description=tool_desc,
            args_schema=args_schema
        )
        print(f"✅ 注册工具: {tool_name}")
    
    def get_tool(self, name: str) -> Optional[Callable]:
        """获取工具函数"""
        if name in self.tools:
            return self.tools[name].func
        return None
    
    def list_tools(self) -> List[Dict]:
        """列出所有可用工具"""
        tools_list = []
        for name, tool_def in self.tools.items():
            tools_list.append({
                'name': name,
                'description': tool_def.description,
                'args_schema': tool_def.args_schema.__name__ if tool_def.args_schema else None
            })
        return tools_list
    
    def execute_tool(self, name: str, **kwargs) -> Any:
        """执行工具"""
        if name not in self.tools:
            raise ValueError(f"工具不存在: {name}")
        
        tool_func = self.tools[name].func
        try:
            return tool_func(**kwargs)
        except Exception as e:
            return f"执行工具时出错: {str(e)}"
    
    def get_langchain_tools(self) -> List[BaseTool]:
        """获取LangChain工具列表"""
        return [tool_def.to_langchain_tool() for tool_def in self.tools.values()]