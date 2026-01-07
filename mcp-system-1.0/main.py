#!/usr/bin/env python3
"""
MCP系统主程序 - 集成了服务器、客户端和智能体
可以通过命令行直接调用工具，也可以通过自然语言交互
"""
import argparse
import sys
import json
from typing import Optional

from server.core import MCPServer
from client.mcp_client import MCPClient
from agent.llm_agent import LangChainAgent

class MCPSystem:
    """完整的MCP系统"""
    
    def __init__(self, openai_api_key: Optional[str] = None):
        # 初始化MCP Server
        self.server = MCPServer("main-server")
        
        # 初始化MCP Client
        self.client = MCPClient(self.server)
        
        # 初始化Agent
        self.agent = LangChainAgent(
            server=self.server,
            openai_api_key=openai_api_key
        )
        
        print("=" * 50)
        print("🎯 MCP 系统已启动")
        print(f"📋 可用工具: {len(self.server.tools)} 个")
        print("=" * 50)
    
    def direct_call(self, tool_name: str, **kwargs):
        """直接调用工具"""
        try:
            result = self.client.call_tool(tool_name, **kwargs)
            print(f"✅ 调用 {tool_name} 成功:")
            print(result)
        except Exception as e:
            print(f"❌ 调用失败: {str(e)}")
    
    def natural_language_query(self, query: str):
        """自然语言查询"""
        print(f"💬 您: {query}")
        print("\n🤖 智能体:")
        response = self.agent.process_query(query)
        print(f"\n{response}")
    
    def list_tools(self):
        """列出所有工具"""
        tools = self.client.list_tools()
        print("🛠️  可用工具:")
        for i, tool in enumerate(tools, 1):
            print(f"{i}. {tool['name']}: {tool['description']}")
            if tool['parameters']:
                print(f"   参数: {json.dumps(tool['parameters'], ensure_ascii=False)}")
            print()
    
    def interactive_mode(self):
        """交互式模式"""
        print("\n💬 进入交互模式 (输入 'help' 查看命令, 'quit' 退出)")
        
        while True:
            try:
                user_input = input("\nmcp> ").strip()
                
                if not user_input:
                    continue
                
                # 处理命令
                if user_input.lower() in ['quit', 'exit', 'q']:
                    print("👋 再见！")
                    break
                
                elif user_input.lower() == 'help':
                    print("可用命令:")
                    print("  list                 - 列出所有工具")
                    print("  call <工具名> <参数> - 直接调用工具")
                    print("  <自然语言查询>       - 使用自然语言调用工具")
                    print("  quit/exit           - 退出")
                
                elif user_input.lower() == 'list':
                    self.list_tools()
                
                elif user_input.lower().startswith('call '):
                    # 解析调用命令
                    parts = user_input[5:].split(' ', 1)
                    if len(parts) < 1:
                        print("❌ 用法: call <工具名> [JSON参数]")
                        continue
                    
                    tool_name = parts[0]
                    if len(parts) > 1:
                        try:
                            kwargs = json.loads(parts[1])
                            self.direct_call(tool_name, **kwargs)
                        except json.JSONDecodeError:
                            print("❌ 参数必须是有效的JSON格式")
                    else:
                        self.direct_call(tool_name)
                
                else:
                    # 自然语言查询
                    self.natural_language_query(user_input)
            
            except KeyboardInterrupt:
                print("\n👋 再见！")
                break
            except Exception as e:
                print(f"❌ 错误: {str(e)}")

def main():
    parser = argparse.ArgumentParser(
        description='MCP系统 - 通过自然语言或直接调用工具',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument('--api-key', help='OpenAI API密钥（用于智能体）')
    parser.add_argument('--list', action='store_true', help='列出所有工具')
    parser.add_argument('--call', help='直接调用工具，格式: 工具名[:JSON参数]')
    parser.add_argument('--query', help='自然语言查询')
    
    args = parser.parse_args()
    
    # 创建MCP系统
    system = MCPSystem(openai_api_key=args.api_key)
    
    # 根据参数执行
    if args.list:
        system.list_tools()
    
    elif args.call:
        # 解析调用参数
        if ':' in args.call:
            tool_name, param_str = args.call.split(':', 1)
            try:
                kwargs = json.loads(param_str)
                system.direct_call(tool_name, **kwargs)
            except json.JSONDecodeError:
                print(f"❌ 无效的JSON参数: {param_str}")
        else:
            system.direct_call(args.call)
    
    elif args.query:
        system.natural_language_query(args.query)
    
    else:
        # 进入交互模式
        system.interactive_mode()

if __name__ == "__main__":
    main()