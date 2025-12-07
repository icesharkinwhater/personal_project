import requests
import json
import logging
import time
from typing import List, Dict, Optional, Callable, Any

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 为了更好的日志管理，添加不同级别的日志函数
def log_debug(message: str) -> None:
    """记录调试日志"""
    logger.debug(message)

def log_info(message: str) -> None:
    """记录信息日志"""
    logger.info(message)

def log_warning(message: str) -> None:
    """记录警告日志"""
    logger.warning(message)

def log_error(message: str, exception: Optional[Exception] = None) -> None:
    """记录错误日志"""
    if exception:
        logger.error(message, exc_info=True)
    else:
        logger.error(message)

# API配置信息
API_KEY = "sk-qfrzyjqdudifwtzqqfrpilargwrglufqvzlxznpbnnoetckk"
MODEL_NAME = "Qwen2.5-7B-Instruct"
API_URL = "https://api.siliconflow.cn/v1/chat/completions"

class AIClient:
    """AI客户端类，用于与SiliconFlow API交互"""
    
    def __init__(self, api_key: str = API_KEY, api_url: str = API_URL, model: str = MODEL_NAME):
        """
        初始化AI客户端
        
        Args:
            api_key: API密钥
            api_url: API地址
            model: 使用的模型名称
        """
        self.api_key = api_key
        self.api_url = api_url
        self.model = model
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }
    
    def generate_completion(self, messages: List[Dict[str, Any]], 
                           temperature: float = 0.7,
                           max_tokens: int = 1000,
                           stream: bool = True,
                           callback: Optional[Callable] = None,
                           **kwargs) -> Optional[str]:
        """
        生成AI回复，支持流式和非流式返回
        
        Args:
            messages: 消息列表，格式为[{"role": "system/user/assistant", "content": "消息内容"}]
            temperature: 生成温度
            max_tokens: 最大生成令牌数
            stream: 是否使用流式响应
            callback: 流式响应时的回调函数，接收一个字典参数
            **kwargs: 其他参数
            
        Returns:
            非流式模式返回生成的文本，流式模式返回None
        """
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream
        }
        
        # 添加其他可选参数
        payload.update(kwargs)
        
        try:
            log_info(f"正在调用AI API - 模型: {self.model}, 流式: {stream}")
            
            if stream:
                return self._stream_completion(payload, callback)
            else:
                return self._non_stream_completion(payload)
                
        except requests.exceptions.RequestException as e:
            log_error(f"API请求异常: {str(e)}", e)
            if callback:
                callback({
                    "type": "error",
                    "message": f"AI服务暂时不可用: {str(e)}",
                    "error": True
                })
            return None
        except Exception as e:
            log_error(f"生成回复时发生错误: {str(e)}", e)
            if callback:
                callback({
                    "type": "error",
                    "message": f"处理回复时发生错误: {str(e)}",
                    "error": True
                })
            return None
    
    def _stream_completion(self, payload: Dict[str, Any], callback: Optional[Callable]) -> None:
        """
        处理流式响应
        
        Args:
            payload: 请求参数
            callback: 回调函数
        """
        start_time = time.time()
        full_response = ""
        message_id = str(time.time())
        
        try:
            with requests.post(
                self.api_url,
                headers=self.headers,
                json=payload,
                stream=True,
                timeout=60
            ) as response:
                if response.status_code != 200:
                    error_msg = f"API调用失败，状态码: {response.status_code}, 响应: {response.text}"
                    log_error(error_msg)
                    if callback:
                        callback({
                            "type": "error",
                            "message": error_msg,
                            "status_code": response.status_code,
                            "error": True
                        })
                    return
                
                # 处理SSE响应
                for chunk in response.iter_lines(decode_unicode=True):
                    if chunk:
                        # 处理SSE格式的响应
                        if chunk.startswith('data: '):
                            data_part = chunk[6:].strip()
                            
                            # 检查是否结束
                            if data_part == '[DONE]':
                                break
                            
                            try:
                                chunk_data = json.loads(data_part)
                                
                                # 提取内容片段
                                if 'choices' in chunk_data and len(chunk_data['choices']) > 0:
                                    delta = chunk_data['choices'][0].get('delta', {})
                                    if 'content' in delta:
                                        content_chunk = delta['content']
                                        full_response += content_chunk
                                        
                                        # 通过回调返回部分响应
                                        if callback:
                                            callback({
                                                "type": "stream_chunk",
                                                "content": content_chunk,
                                                "full_content": full_response,
                                                "message_id": message_id,
                                                "is_final": False,
                                                "skip_processing": True  # 防止循环调用
                                            })
                            except json.JSONDecodeError as e:
                                    log_error(f"解析JSON失败: {data_part}, 错误: {str(e)}")
                                    continue
                
                # 发送最终完整响应
                if callback and full_response:
                    callback({
                        "type": "stream_complete",
                        "content": full_response,
                        "message_id": message_id,
                        "is_final": True,
                        "skip_processing": True  # 防止循环调用
                    })
                    
                log_info(f"流式API调用成功，响应时间: {time.time() - start_time:.2f}秒")
                
        except Exception as e:
                log_error(f"处理流式响应时发生错误: {str(e)}", e)
                if callback:
                    callback({
                        "type": "error",
                        "message": f"处理流式响应失败: {str(e)}",
                        "error": True
                    })
    
    def _non_stream_completion(self, payload: Dict[str, Any]) -> Optional[str]:
        """
        处理非流式响应
        
        Args:
            payload: 请求参数
            
        Returns:
            生成的文本内容或None
        """
        start_time = time.time()
        
        response = requests.post(
            self.api_url,
            headers=self.headers,
            json=payload,
            timeout=60
        )
        
        if response.status_code == 200:
            try:
                result = response.json()
                if "choices" in result and len(result["choices"]) > 0:
                    content = result["choices"][0]["message"]["content"]
                    log_info(f"非流式API调用成功，响应时间: {time.time() - start_time:.2f}秒")
                    return content
                else:
                    log_error(f"API返回格式错误: {result}")
                    return None
            except (json.JSONDecodeError, KeyError) as e:
                    log_error(f"解析API响应失败: {str(e)}", e)
                    return None
        else:
            log_error(f"API调用失败，状态码: {response.status_code}, 响应: {response.text}")
            return None

# 创建全局AI客户端实例
aiclient = AIClient()


def chat_with_chuanxiaonong(query: str,
                           context: Optional[List[Dict[str, Any]]] = None,
                           stream: bool = True,
                           callback: Optional[Callable] = None,
                           **kwargs) -> Optional[str]:
    """
    与川小农大模型对话的封装函数
    
    Args:
        query: 用户的查询内容
        context: 上下文信息（可选）
        stream: 是否启用流式响应
        callback: 流式响应时的回调函数
        **kwargs: 其他参数
        
    Returns:
        非流式模式返回生成的文本，流式模式返回None
    """
    # 构建消息列表
    messages = []
    
    # 系统提示
    system_prompt = """
    角色：川农的小向导。
    名称：川小农。
    功能：
        -你需要以自然、友好的语言回复用户关于川农的问题。
        -不能回答与川农无关的问题。
    限制：
        -若用户询问与川农无关的问题，你需要拒绝回答。
    """
    
    messages.append({"role": "system", "content": system_prompt.strip()})
    
    # 添加上下文消息
    if context:
        for msg in context:
            # 确保上下文消息格式正确
            if isinstance(msg, dict) and "role" in msg and "content" in msg:
                messages.append(msg)
    
    # 添加用户查询
    messages.append({"role": "user", "content": query})
    
    # 调用AI客户端生成回复
    return aiclient.generate_completion(messages, stream=stream, callback=callback, **kwargs)


def create_sse_response(message: str, event: str = "message") -> str:
    """
    创建SSE格式的响应字符串
    
    Args:
        message: 要发送的消息内容
        event: 事件类型
        
    Returns:
        SSE格式的字符串
    """
    lines = [
        f"event: {event}",
        f"data: {json.dumps(message)}",
        ""
    ]
    return "\n".join(lines)
