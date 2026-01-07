"""
基于LangChain的智能体
适配 LangChain 1.2.1
"""
from typing import List, Optional, Any
from langchain.agents import AgentExecutor, create_react_agent
from langchain.agents.agent import AgentOutputParser
from langchain.prompts import PromptTemplate
from langchain.schema import AgentAction, AgentFinish
from langchain_openai import ChatOpenAI
from langchain.llms import OpenAI
from langchain.memory import ConversationBufferMemory
from langchain.callbacks.streaming_stdout import StreamingStdOutCallbackHandler
import re
import json

from mcp_core import MCPServer

class MCPAgentOutputParser(AgentOutputParser):
    """自定义代理输出解析器"""
    
    def parse(self, text: str) -> Union[AgentAction, AgentFinish]:
        """解析代理输出"""
        # 简化解析逻辑
        if "最终答案" in text or "Final Answer" in text or "回答" in text:
            # 提取最终答案
            if "Final Answer:" in text:
                answer = text.split("Final Answer:")[-1].strip()
            elif "最终答案：" in text:
                answer = text.split("最终答案：")[-1].strip()
            elif "回答：" in text:
                answer = text.split("回答：")[-1].strip()
            else:
                answer = text.strip()
            
            return AgentFinish(
                return_values={"output": answer},
                log=text
            )
        
        # 尝试解析工具调用
        action_pattern = r"动作[:：]\s*([^\n]+)"
        action_input_pattern = r"动作输入[:：]\s*([^\n]+)"
        
        action_match = re.search(action_pattern, text, re.IGNORECASE)
        action_input_match = re.search(action_input_pattern, text, re.IGNORECASE)
        
        if action_match and action_input_match:
            action = action_match.group(1).strip()
            action_input = action_input_match.group(1).strip()
            
            # 尝试解析JSON输入
            try:
                action_input_dict = json.loads(action_input)
            except:
                action_input_dict = {"input": action_input}
            
            return AgentAction(
                tool=action,
                tool_input=action_input_dict,
                log=text
            )
        
        # 默认返回最终答案
        return AgentFinish(
            return_values={"output": text},
            log=text
        )

class LangChainAgent:
    """LangChain智能体，理解自然语言并调用工具"""
    
    def __init__(self, server: MCPServer, 
                 openai_api_key: Optional[str] = None,
                 model_name: str = "gpt-3.5-turbo",
                 temperature: float = 0):
        
        self.server = server
        
        # 初始化LLM
        if openai_api_key:
            try:
                self.llm = ChatOpenAI(
                    model=model_name,
                    temperature=temperature,
                    api_key=openai_api_key,
                    streaming=True,
                    callbacks=[StreamingStdOutCallbackHandler()]
                )
                self.use_llm = True
            except ImportError:
                print("⚠️  langchain_openai未安装，使用OpenAI")
                self.llm = OpenAI(
                    model_name=model_name,
                    temperature=temperature,
                    openai_api_key=openai_api_key,
                    streaming=True,
                    callbacks=[StreamingStdOutCallbackHandler()]
                )
                self.use_llm = True
        else:
            # 如果没有API key，使用本地模型或模拟
            print("⚠️  未提供OpenAI API key，使用模拟模式")
            self.llm = None
            self.use_llm = False
        
        # 初始化记忆
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True
        )
        
        # 获取LangChain工具
        self.tools = server.get_langchain_tools()
        
        # 初始化智能体
        if self.use_llm:
            self._initialize_agent()
    
    def _initialize_agent(self):
        """初始化智能体"""
        # ReAct代理的提示模板
        template = """你是一个有帮助的助手，可以访问以下工具：

{tools}

请使用以下格式：

问题：用户的问题
思考：我需要考虑用户的问题，决定使用哪个工具
动作：要使用的工具名称
动作输入：工具的输入
观察：工具返回的结果
...（这个思考/动作/观察/思考循环可以重复N次）
思考：我现在知道最终答案
最终答案：对原始问题的最终答案

开始！

之前的对话：
{chat_history}

问题：{input}
{agent_scratchpad}"""

        prompt = PromptTemplate(
            template=template,
            input_variables=["input", "chat_history", "agent_scratchpad"],
            partial_variables={"tools": self._format_tools()}
        )
        
        # 创建代理执行器
        self.agent_executor = AgentExecutor.from_agent_and_tools(
            agent=create_react_agent(llm=self.llm, tools=self.tools, prompt=prompt),
            tools=self.tools,
            memory=self.memory,
            verbose=True,
            handle_parsing_errors=True,
            max_iterations=5
        )
    
    def _format_tools(self) -> str:
        """格式化工具描述"""
        tools_desc = []
        for tool in self.tools:
            tools_desc.append(f"{tool.name}: {tool.description}")
        return "\n".join(tools_desc)
    
    def process_query(self, query: str) -> str:
        """处理用户查询"""
        if not self.use_llm:
            # 如果没有LLM，使用简单规则
            return self._process_with_rules(query)
        
        try:
            # 使用LangChain智能体
            result = self.agent_executor.invoke({"input": query})
            return result.get("output", "未获得有效响应")
        except Exception as e:
            print(f"智能体处理出错: {str(e)}")
            return self._process_with_rules(query)
    
    def _process_with_rules(self, query: str) -> str:
        """基于规则的简单处理"""
        import re
        
        # 检测计算需求
        calc_match = re.search(r'计算|算一下|等于多少|[\d\+\-\*/\(\)]+', query)
        if calc_match:
            # 提取数学表达式
            expr_match = re.search(r'([\d\.\+\-\*/\(\)]+)', query)
            if expr_match:
                expression = expr_match.group(1)
                try:
                    result = self.server.execute_tool('calculate', expression=expression)
                    return f"计算 {expression} 的结果是: {result}"
                except Exception as e:
                    return f"计算失败: {str(e)}"
        
        # 检测时间需求
        if '时间' in query or '几点' in query or '现在几点' in query:
            try:
                result = self.server.execute_tool('get_time')
                return result
            except Exception as e:
                return f"获取时间失败: {str(e)}"
        
        # 检测文件操作
        if '读取文件' in query or '打开文件' in query or '查看文件' in query:
            # 简单提取文件名
            file_match = re.search(r'文件[：:]\s*(\S+)', query) or re.search(r'读取\s*(\S+\.\w+)', query)
            if file_match:
                filename = file_match.group(1)
                try:
                    result = self.server.execute_tool('read_file', filepath=filename)
                    return result
                except Exception as e:
                    return f"读取文件失败: {str(e)}"
        
        # 检测搜索需求
        if '搜索' in query or '查找' in query or '查询' in query:
            search_match = re.search(r'搜索\s*(.+)|查找\s*(.+)|查询\s*(.+)', query)
            if search_match:
                search_term = search_match.group(1) or search_match.group(2) or search_match.group(3)
                try:
                    result = self.server.execute_tool('search_web', query=search_term)
                    return result
                except Exception as e:
                    return f"搜索失败: {str(e)}"
        
        # 默认响应
        tools_list = self.server.list_tools()
        tools_desc = "\n".join([f"- {t['name']}: {t['description']}" for t in tools_list])
        
        return f"""我不确定您的具体需求，但我可以帮您：
{tools_desc}

请告诉我您想要做什么？例如：
- "计算 2+3*4"
- "现在几点了"
- "搜索人工智能最新进展"
- "读取文件 data.txt"
"""