"""
大模型服务模块 - 封装各种LLM API调用
支持: OpenAI API, Ollama本地模型, 智谱GLM, 通义千问
"""
import os
import json
import logging
import requests
from typing import List, Dict, Optional, Any
from abc import ABC, abstractmethod

# 从 config 引入所有配置
from config import (
    OPENAI_API_KEY, OPENAI_BASE_URL, OPENAI_MODEL,
    ANTHROPIC_API_KEY, ANTHROPIC_MODEL,
    DEEPSEEK_API_KEY, DEEPSEEK_MODEL,
    SILICONFLOW_API_KEY, SILICONFLOW_MODEL,
    ZHIPU_API_KEY, ZHIPU_MODEL,
    OLLAMA_BASE_URL, OLLAMA_MODEL,
    LLM_PROVIDER
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
LLM_HTTP_TIMEOUT = int(os.getenv("LLM_HTTP_TIMEOUT", "15"))


class LLMProvider(ABC):
    """LLM提供者抽象基类"""
    
    @abstractmethod
    def chat(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """发送聊天请求"""
        pass
    
    @abstractmethod
    def is_available(self) -> bool:
        """检查服务是否可用"""
        pass


class OpenAIProvider(LLMProvider):
    """OpenAI API提供者"""
    
    def __init__(self, api_key: str = None, base_url: str = None, model: str = "gpt-3.5-turbo"):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.base_url = base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        self.model = model
    
    def chat(self, messages: List[Dict[str, str]], **kwargs) -> str:
        if not self.api_key:
            raise ValueError("OpenAI API key not configured")
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        data = {
            "model": kwargs.get("model", self.model),
            "messages": messages,
            "temperature": kwargs.get("temperature", 0.7),
            "max_tokens": kwargs.get("max_tokens", 2000)
        }
        
        response = requests.post(
            f"{self.base_url}/chat/completions",
            headers=headers,
            json=data,
            timeout=LLM_HTTP_TIMEOUT
        )
        response.raise_for_status()
        
        return response.json()["choices"][0]["message"]["content"]
    
    def is_available(self) -> bool:
        return bool(self.api_key)


class OllamaProvider(LLMProvider):
    """Ollama本地模型提供者"""
    
    def __init__(self, base_url: str = None, model: str = "qwen2:7b"):
        self.base_url = base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.model = model
    
    def chat(self, messages: List[Dict[str, str]], **kwargs) -> str:
        data = {
            "model": kwargs.get("model", self.model),
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": kwargs.get("temperature", 0.7)
            }
        }
        
        response = requests.post(
            f"{self.base_url}/api/chat",
            json=data,
            timeout=120
        )
        response.raise_for_status()
        
        return response.json()["message"]["content"]
    
    def is_available(self) -> bool:
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return response.status_code == 200
        except:
            return False


class ZhipuProvider(LLMProvider):
    """智谱GLM API提供者"""
    
    def __init__(self, api_key: str = None, model: str = "glm-4"):
        self.api_key = api_key or os.getenv("ZHIPU_API_KEY")
        self.model = model
        self.base_url = "https://open.bigmodel.cn/api/paas/v4"
    
    def chat(self, messages: List[Dict[str, str]], **kwargs) -> str:
        if not self.api_key:
            raise ValueError("智谱API key not configured")
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        data = {
            "model": kwargs.get("model", self.model),
            "messages": messages,
            "temperature": kwargs.get("temperature", 0.7),
            "max_tokens": kwargs.get("max_tokens", 2000)
        }
        
        response = requests.post(
            f"{self.base_url}/chat/completions",
            headers=headers,
            json=data,
            timeout=LLM_HTTP_TIMEOUT
        )
        response.raise_for_status()
        
        return response.json()["choices"][0]["message"]["content"]
    
    def is_available(self) -> bool:
        return bool(self.api_key)


class AnthropicProvider(LLMProvider):
    """Anthropic Claude API提供者"""
    
    def __init__(self, api_key: str = None, model: str = "claude-3-sonnet-20240229"):
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        self.model = model
        self.base_url = "https://api.anthropic.com/v1"
    
    def chat(self, messages: List[Dict[str, str]], **kwargs) -> str:
        if not self.api_key:
            raise ValueError("Anthropic API key not configured")
        
        headers = {
            "x-api-key": self.api_key,
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01"
        }
        
        # 转换消息格式（Anthropic格式略有不同）
        system_msg = ""
        anthropic_messages = []
        for msg in messages:
            if msg["role"] == "system":
                system_msg = msg["content"]
            else:
                if entities:
                    return f"我暂时没有拿到和 {'、'.join(entities[:3])} 直接相关的图谱记录，可以换个问法继续追问。"
                return "我暂时没有拿到足够的信息，可以换个问法继续追问。"
                anthropic_messages.append({
                    "role": msg["role"],
                    "content": msg["content"]
                })
        
        data = {
            "model": kwargs.get("model", self.model),
            "messages": anthropic_messages,
            "max_tokens": kwargs.get("max_tokens", 2000),
            "temperature": kwargs.get("temperature", 0.7)
        }
        
        if system_msg:
            data["system"] = system_msg
        
        response = requests.post(
            f"{self.base_url}/messages",
            headers=headers,
            json=data,
            timeout=LLM_HTTP_TIMEOUT
        )
        response.raise_for_status()
        
        return response.json()["content"][0]["text"]
    
    def is_available(self) -> bool:
        return bool(self.api_key)


class SiliconFlowProvider(LLMProvider):
    """硅基流动 SiliconFlow API提供者"""
    
    def __init__(self, api_key: str = None, model: str = None):
        self.api_key = api_key or SILICONFLOW_API_KEY or os.getenv("SILICONFLOW_API_KEY")
        self.model = model or SILICONFLOW_MODEL or "Qwen/Qwen2.5-7B-Instruct"
        self.base_url = "https://api.siliconflow.cn/v1"
    
    def chat(self, messages: List[Dict[str, str]], **kwargs) -> str:
        if not self.api_key:
            raise ValueError("SiliconFlow API key not configured")
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        data = {
            "model": kwargs.get("model", self.model),
            "messages": messages,
            "temperature": kwargs.get("temperature", 0.7),
            "max_tokens": kwargs.get("max_tokens", 2000)
        }
        
        response = requests.post(
            f"{self.base_url}/chat/completions",
            headers=headers,
            json=data,
            timeout=LLM_HTTP_TIMEOUT
        )
        response.raise_for_status()
        
        return response.json()["choices"][0]["message"]["content"]
    
    def is_available(self) -> bool:
        return bool(self.api_key)


class DeepSeekProvider(LLMProvider):
    """DeepSeek API提供者"""
    
    def __init__(self, api_key: str = None, model: str = "deepseek-chat"):
        self.api_key = api_key or os.getenv("DEEPSEEK_API_KEY")
        self.model = model
        self.base_url = "https://api.deepseek.com/v1"
    
    def chat(self, messages: List[Dict[str, str]], **kwargs) -> str:
        if not self.api_key:
            raise ValueError("DeepSeek API key not configured")
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        data = {
            "model": kwargs.get("model", self.model),
            "messages": messages,
            "temperature": kwargs.get("temperature", 0.7),
            "max_tokens": kwargs.get("max_tokens", 2000)
        }
        
        response = requests.post(
            f"{self.base_url}/chat/completions",
            headers=headers,
            json=data,
            timeout=LLM_HTTP_TIMEOUT
        )
        response.raise_for_status()
        
        return response.json()["choices"][0]["message"]["content"]
    
    def is_available(self) -> bool:
        return bool(self.api_key)


class LLMService:
    """统一的LLM服务类"""
    
    def __init__(self, provider: str = None):
        """
        初始化LLM服务

        
        Args:
            provider: 提供者名称，可选:
                - "openai": OpenAI API
                - "anthropic": Anthropic Claude API
                - "zhipu": 智谱GLM API
                - "siliconflow": 硅基流动 API
                - "deepseek": DeepSeek API
                - "ollama": 本地Ollama
                - "auto": 自动选择可用的提供者
        """
        self.providers = {
            "openai": OpenAIProvider(),
            "anthropic": AnthropicProvider(),
            "zhipu": ZhipuProvider(),
            "siliconflow": SiliconFlowProvider(),
            "deepseek": DeepSeekProvider(),
            "ollama": OllamaProvider()
        }
        
        if provider is None:
            provider = LLM_PROVIDER
            
        if provider == "auto":
            self.provider = self._auto_select_provider()
        else:
            self.provider = self.providers.get(provider)
        
        if self.provider:
            logger.info(f"LLM Service initialized with provider: {type(self.provider).__name__}")
        else:
            logger.warning("No LLM provider available. Some features will be limited.")
    
    def _auto_select_provider(self) -> Optional[LLMProvider]:
        """自动选择可用的提供者"""
        # 优先顺序：OpenAI > Anthropic > DeepSeek > 智谱 > 硅基流动 > Ollama
        for name in ["openai", "anthropic", "deepseek", "zhipu", "siliconflow", "ollama"]:
            provider = self.providers[name]
            if provider.is_available():
                logger.info(f"Auto-selected provider: {name}")
                return provider
        return None
    
    def is_available(self) -> bool:
        """检查LLM服务是否可用"""
        return self.provider is not None and self.provider.is_available()
    
    def chat(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """发送聊天请求"""
        if not self.provider:
            raise RuntimeError("No LLM provider available")
        return self.provider.chat(messages, **kwargs)
    
    def extract_entities_and_relations(self, text: str) -> Dict[str, Any]:
        """
        从文本中提取实体和关系
        
        Args:
            text: 待处理的文本
            
        Returns:
            包含entities和relations的字典
        """
        system_prompt = """你是一个NLP领域的知识图谱构建专家。你的任务是从文本中提取实体和关系。特别注意：文本中包含的大量专业定义、数学公式、核心特点等详细信息，应该作为实体的属性结构化提取出来！

请提取以下类型的实体:
- Concept: 核心概念 (如: 注意力机制, 词向量, 迁移学习)
- Model: 模型/算法 (如: BERT, GPT, Transformer)
- Task: 下游任务 (如: 命名实体识别, 机器翻译)
- Dataset: 数据集 (如: SQuAD, GLUE)
- Organization: 机构 (如: Google, OpenAI)
- Researcher: 研究者 (如: Geoffrey Hinton)
- Framework: 框架 (如: PyTorch, TensorFlow)
- Publication: 论文 (如: Attention Is All You Need)

实体属性应该尽可能完整提取，包含:
- name: 实体名称
- type: 实体类型
- description: 详细描述
- formula: 相关的数学公式或算法式化描述(如果有，如 Attention(Q,K,V)=..., 否则留空)
- aliases: 别名、缩写或其它名称(如果有，比如RNN, LSTM, 否则留空)
- characteristics: 核心特点或优缺点(如果有，否则留空)

请提取以下类型的关系:
- EVOLVED_FROM: A演进自/基于B
- DEVELOPED_BY: A由B开发
- APPLIED_TO: A应用于B
- CONTAINS: A包含B
- USES: A使用B
- TRAINED_ON: A在B上训练
- PUBLISHED_BY: A由B发布
- IS_PART_OF: A是B的一部分
- PREREQUISITE_OF: A是B的前置知识

请以JSON格式返回结果，格式如下:
{
  "entities": [
    {"name": "实体名", "type": "实体类型", "description": "简短描述", "formula": "...", "aliases": "...", "characteristics": "..."}
  ],
  "relations": [
    {"source": "源实体", "relation": "关系类型", "target": "目标实体"}
  ]
}

只返回JSON，不要有其他内容。"""

        system_prompt = f"""你是一个 NLP 知识图谱问答系统的意图理解模块。请分析用户问题，输出最合理的意图和实体。

意图类型:
- definition: 询问概念、模型、术语本身是什么
- application: 询问应用、用途、适用任务
- evolution: 询问来源、演进、基于什么发展而来
- inventor: 询问提出者、作者、机构、团队
- contains: 询问组成、结构、机制、模块
- comparison: 比较两个或多个对象
- related: 询问两个对象之间的关系
- general: 其他开放式问题

特别规则:
1. 不要因为句子里出现某个实体，就直接判成 definition。
2. 只有明确在问“什么是/介绍/解释/定义”或基本就是实体名本身时，才优先判定为 definition。
3. 如果问题强调“区别/比较/关系/用途/应用/组成/谁提出”，这些意图优先级高于 definition。
4. 如果给出了对话历史，要结合上下文理解“它/这个/前者/后者”等追问。

请返回 JSON:
{{
  "intent": "意图类型",
  "entities": ["实体1", "实体2"],
  "cypher_hint": "建议的查询方向",
  "reformulated_question": "更标准的问法"
}}
{entity_hint}

只返回 JSON，不要输出额外说明。"""

        system_prompt = """你是一个 NLP 领域的知识图谱问答助手。

回答要求:
1. 优先使用图谱查询结果中的事实，但不要生硬复述字段。
2. 回答要自然、像人在解释，不要套模板，不要动不动列“1. 2. 3.”，除非用户在比较多个对象。
3. 如果用户是在追问，要自然承接上下文，直接说“它”“这个模型”对应的对象，不要重新摆出机械定义。
4. 对命中图谱的实体，尽量把图谱事实组织成顺畅说明。
5. 对未命中图谱的实体，可以用你的通识知识补全，但不要显式说“图谱里没有收录”。
6. 如果同时有多个实体，按实体分别说明差异或联系，结构清楚但语言自然。
7. 控制篇幅，优先给出用户真正想知道的核心信息。
8. 如果答案里自然提到图谱中的其他实体或模型，可以顺带点到这些关联对象。
"""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"请从以下文本中提取实体和关系:\n\n{text}"}
        ]
        
        try:
            # 提高 max_tokens 防止被截断
            response = self.chat(messages, temperature=0.3, max_tokens=4000)
            # 清理响应，提取JSON部分
            response = response.strip()
            if "```json" in response:
                response = response.split("```json")[-1].split("```")[0].strip()
            elif "```" in response:
                response = response.split("```")[-1].split("```")[0].strip()
            
            try:
                result = json.loads(response)
                return result
            except json.JSONDecodeError as decode_error:
                logger.warning(f"JSON Decode Error (Tokens truncated?), trying regex fallback: {decode_error}")
                # 使用正则降级回退提取（即使被截断，也能提取出已完整生成的部分数据）
                import re
                entities = []
                relations = []
                
                # 提取实体
                ent_pattern = r'\{\s*"name"\s*:\s*"([^"]+)"\s*,\s*"type"\s*:\s*"([^"]+)"\s*,\s*"description"\s*:\s*"([^"]*)"\s*\}'
                for match in re.finditer(ent_pattern, response):
                    entities.append({
                        "name": match.group(1),
                        "type": match.group(2),
                        "description": match.group(3)
                    })
                
                # 提取关系
                rel_pattern = r'\{\s*"source"\s*:\s*"([^"]+)"\s*,\s*"relation"\s*:\s*"([^"]+)"\s*,\s*"target"\s*:\s*"([^"]+)"\s*\}'
                for match in re.finditer(rel_pattern, response):
                    relations.append({
                        "source": match.group(1),
                        "relation": match.group(2),
                        "target": match.group(3)
                    })
                
                if entities or relations:
                    logger.info(f"Regex fallback successfully recovered {len(entities)} entities, {len(relations)} relations.")
                    return {"entities": entities, "relations": relations}
                else:
                    return {"entities": [], "relations": []}
                    
        except Exception as e:
            logger.error(f"Error extracting entities: {e}")
            return {"entities": [], "relations": []}
    
    def understand_question(self, question: str, available_entities: List[str] = None) -> Dict[str, Any]:
        """
        理解用户问题，提取意图和实体
        
        Args:
            question: 用户问题
            available_entities: 知识图谱中可用的实体列表
            
        Returns:
            包含intent, entities, cypher_hint的字典
        """
        entity_hint = ""
        if available_entities:
            entity_hint = f"\n\n知识图谱中包含的部分实体: {', '.join(available_entities[:50])}"
        
        system_prompt = f"""你是一个NLP知识图谱问答系统的意图理解模块。你需要分析用户的问题，提取：
1. 用户意图 (intent): 
   - definition: 询问某个概念/模型的定义或介绍
   - application: 询问某个技术应用于什么任务
   - evolution: 询问某个技术基于/演进自什么
   - inventor: 询问谁开发/发明了某个技术
   - contains: 询问某个技术包含什么组件
   - comparison: 比较多个技术
   - related: 询问相关技术
   - general: 一般性问题

2. 涉及的实体 (entities): 从问题中识别出的NLP相关实体名称

3. Cypher查询提示 (cypher_hint): 建议的Neo4j Cypher查询模式
{entity_hint}

请以JSON格式返回:
{{
  "intent": "意图类型",
  "entities": ["实体1", "实体2"],
  "cypher_hint": "建议的Cypher查询模式",
  "reformulated_question": "用更标准的方式重新表述问题"
}}

只返回JSON，不要有其他内容。"""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question}
        ]
        
        try:
            response = self.chat(messages, temperature=0.3)
            # 清理响应
            response = response.strip()
            if response.startswith("```json"):
                response = response[7:]
            if response.startswith("```"):
                response = response[3:]
            if response.endswith("```"):
                response = response[:-3]
            
            result = json.loads(response.strip())
            return result
        except Exception as e:
            logger.error(f"Error understanding question: {e}")
            return {
                "intent": "general",
                "entities": [],
                "cypher_hint": None,
                "reformulated_question": question
            }
    
    def generate_cypher(self, question: str, intent: str, entities: List[str], schema_info: str = "") -> str:
        """
        根据问题和意图生成Cypher查询
        
        Args:
            question: 用户问题
            intent: 识别的意图
            entities: 识别的实体
            schema_info: 图谱模式信息
            
        Returns:
            Cypher查询语句
        """
        system_prompt = f"""你是一个Neo4j Cypher查询专家。根据用户问题生成正确的Cypher查询。

图谱中的节点标签: Concept, Model, Task, Dataset, Organization, Researcher, Framework, Publication, Event, Milestone

节点可用的属性有: name (名称), description (描述), formula (数学公式), aliases (别名/缩写), characteristics (特点)

图谱中的关系类型: EVOLVED_FROM, DEVELOPED_BY, APPLIED_TO, CONTAINS, USES, TRAINED_ON, PUBLISHED_BY, IS_PART_OF, PREREQUISITE_OF, RELATED_TO

{schema_info}

如果用户问到公式、核心特点等，请确保查询返回对应节点的公式(formula)、特征(characteristics)和描述(description)属性。
请生成一个Cypher查询来回答问题。只返回Cypher查询，不要有其他内容。
使用参数化查询时用 $entity 作为参数名。
确保查询能够返回有用的信息。"""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"问题: {question}\n意图: {intent}\n实体: {entities}\n\n请生成Cypher查询:"}
        ]
        
        try:
            response = self.chat(messages, temperature=0.2)
            # 清理响应
            response = response.strip()
            if response.startswith("```cypher"):
                response = response[9:]
            if response.startswith("```"):
                response = response[3:]
            if response.endswith("```"):
                response = response[:-3]
            
            return response.strip()
        except Exception as e:
            logger.error(f"Error generating Cypher: {e}")
            return None
    
    def generate_answer(
        self,
        question: str,
        query_results: List[Dict],
        entities: List[str],
        hit_entities: Optional[List[str]] = None,
        missing_entities: Optional[List[str]] = None,
        entity_status: Optional[List[Dict]] = None,
        allow_fallback: bool = True,
    ) -> str:
        """
        根据查询结果生成自然语言回答
        
        Args:
            question: 用户问题
            query_results: Neo4j查询结果
            entities: 涉及的实体
            
        Returns:
            自然语言回答
        """
        if not query_results:
            results_text = "没有找到相关信息"
        else:
            results_text = json.dumps(query_results, ensure_ascii=False, indent=2)

        hit_entities = hit_entities or []
        missing_entities = missing_entities or []
        entity_status = entity_status or []

        context_text = json.dumps(
            {
                "entities": entities,
                "hit_entities": hit_entities,
                "missing_entities": missing_entities,
                "entity_status": entity_status,
            },
            ensure_ascii=False,
            indent=2,
        )
        
        system_prompt = """你是一个NLP领域的知识图谱问答助手。

回答要求:
1. 优先基于提供的【知识图谱查询结果】来回答用户问题。
2. 如果是多实体问题（如“X和Y分别...”），必须逐个实体给出答案，不能只回答其中一部分。
3. 对于【hit_entities】中的实体：优先使用图谱事实作答。
4. 对于【missing_entities】中的实体：必须使用你的通用知识补全答案，不能只说“没找到”。
5. 不要输出“知识图谱未收录/根据通用知识补充”等提示语，直接自然回答。
6. 答案尽量简洁明了，结构清晰（可用“X：...；Y：...”）。
7. 禁止使用“没有找到/未收录/暂无信息”等回避措辞；对 missing_entities 直接给出通用知识答案。"""

        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": (
                    f"用户问题: {question}\n\n"
                    f"实体命中上下文:\n{context_text}\n\n"
                    f"知识图谱查询结果:\n{results_text}\n\n"
                    "请生成回答:"
                ),
            },
        ]
        
        try:
            return self.chat(messages, temperature=0.7)
        except Exception as e:
            logger.error(f"Error generating answer: {e}")
            if not allow_fallback:
                raise
            # 降级为简单回答
            if query_results:
                names = []
                for item in query_results:
                    name = item.get("name") or item.get("related_name")
                    if name and name not in names:
                        names.append(name)

                if names and entities:
                    if len(entities) == 1:
                        return f"{entities[0]} 相关的重点信息包括 {', '.join(names[:6])}。"
                    return f"{'、'.join(entities[:3])} 相关的重点信息包括 {', '.join(names[:6])}。"

                if names:
                    return f"相关的重点信息包括 {', '.join(names[:6])}。"

                return "我已经查到一些相关记录，但当前无法完成更自然的整合表述。"
                return f"关于您的问题，我找到了以下信息：{results_text}"
            else:
                return "抱歉，我在知识图谱中没有找到相关信息。请尝试换一种方式提问。"


# 全局LLM服务实例
_llm_service = None

def get_llm_service() -> LLMService:
    """获取全局LLM服务实例"""
    global _llm_service
    if _llm_service is None:
        _llm_service = LLMService(provider="auto")
    return _llm_service


def main():
    """测试LLM服务"""
    service = get_llm_service()
    
    if not service.is_available():
        print("⚠️ 没有可用的LLM服务。请配置以下环境变量之一:")
        print("  - OPENAI_API_KEY: OpenAI API密钥")
        print("  - ANTHROPIC_API_KEY: Anthropic Claude API密钥")
        print("  - DEEPSEEK_API_KEY: DeepSeek API密钥")
        print("  - SILICONFLOW_API_KEY: 硅基流动 API密钥")
        print("  - ZHIPU_API_KEY: 智谱GLM API密钥")
        print("  - 或启动本地Ollama服务")
        return
    
    print("✓ LLM服务可用")
    print(f"  使用: {type(service.provider).__name__}")
    
    # 测试实体关系提取
    test_text = """
    BERT是由Google在2018年提出的预训练语言模型，它基于Transformer架构。
    BERT在多个NLP任务上取得了突破性成果，包括问答系统和命名实体识别。
    它在SQuAD和GLUE数据集上都达到了当时的最佳效果。
    """
    
    print("\n--- 测试实体关系提取 ---")
    result = service.extract_entities_and_relations(test_text)
    print(f"提取的实体: {len(result.get('entities', []))}")
    for e in result.get('entities', []):
        print(f"  - {e['name']} ({e['type']})")
    print(f"提取的关系: {len(result.get('relations', []))}")
    for r in result.get('relations', []):
        print(f"  - {r['source']} --[{r['relation']}]--> {r['target']}")
    
    # 测试问题理解
    print("\n--- 测试问题理解 ---")
    question = "BERT是谁开发的？它能用来做什么？"
    understanding = service.understand_question(question)
    print(f"问题: {question}")
    print(f"意图: {understanding.get('intent')}")
    print(f"实体: {understanding.get('entities')}")
    print(f"重述: {understanding.get('reformulated_question')}")


if __name__ == "__main__":
    main()
