import os
import requests
import json
import time
from typing import TypedDict, Optional, List, Dict
from datetime import datetime, timedelta
import re

# LangChain/Graph 核心
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.runnables import RunnableLambda

# Reddit 和情感分析
import praw 
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# FinBERT 模型
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# 日志配置
import logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ==================== 配置部分 ====================

# 1. DeepSeek LLM 配置
DEEPSEEK_API_KEY = "sk-cafba043052344568e72f6d9be865c7d"
DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1" 
DEEPSEEK_MODEL = "deepseek-reasoner"

# 2. 金融数据 API 配置
FINNHUB_API_KEY = "d46s26hr01qgc9euamk0d46s26hr01qgc9euamkg"
FINNHUB_BASE_URL = "https://finnhub.io/api/v1"

# 3. Reddit PRAW 配置
REDDIT_CONFIG = {
    "client_id": "kpCP6k3-q3wWb0UGhGgk-w",
    "client_secret": "3JXSxS2Rs32EzEr09Ywd-XiWCpUCvA",
    "user_agent": "Financial_AI_Agent_V2",
    "username": "ParamedicRelative368",
    "password": "Tsm@928501"
}

# ==================== 初始化组件 ====================

# 初始化 LLM
try:
    llm = ChatOpenAI(
        model=DEEPSEEK_MODEL,
        openai_api_key=DEEPSEEK_API_KEY,
        openai_api_base=DEEPSEEK_BASE_URL,
        temperature=0.1
    )
    logger.info("✅ DeepSeek LLM 初始化成功")
except Exception as e:
    logger.error(f"❌ DeepSeek LLM 初始化失败：{e}")
    llm = None

# 初始化 Reddit 客户端
try:
    reddit = praw.Reddit(
        client_id=REDDIT_CONFIG["client_id"],
        client_secret=REDDIT_CONFIG["client_secret"],
        user_agent=REDDIT_CONFIG["user_agent"],
        username=REDDIT_CONFIG["username"],   
        password=REDDIT_CONFIG["password"],
        request_timeout=30.0
    )
    # 验证连接
    user = reddit.user.me()
    logger.info(f"✅ Reddit 连接成功：登录用户 u/{user.name}")
    
    # 初始化 VADER 情感分析器
    vader_analyzer = SentimentIntensityAnalyzer()
    
except Exception as e:
    logger.error(f"❌ Reddit/VADER 初始化失败：{e}")
    reddit = None
    vader_analyzer = None

# 初始化 FinBERT 模型
try:
    logger.info("正在加载 FinBERT 模型...")
    finbert_tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
    finbert_model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert")
    finbert_model.eval()
    
    # 如果有GPU可用，移动到GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    finbert_model.to(device)
    logger.info(f"✅ FinBERT 模型加载成功（设备: {device}）")
    
except Exception as e:
    logger.error(f"❌ FinBERT 模型加载失败：{e}")
    finbert_model = None
    finbert_tokenizer = None
    device = None

# ==================== Agent 状态定义 ====================

class AgentState(TypedDict):
    """Agent 的共享状态"""
    user_prompt: str
    target_ticker: Optional[str]
    breaking_news: Optional[str]
    sentiment_event_analysis: Optional[dict]
    social_sentiment: Optional[dict]
    final_report: Optional[str]

# ==================== 工具函数定义 ====================

def extract_ticker_from_prompt(prompt: str) -> str:
    """使用正则和LLM混合方法提取股票代码"""
    # 方法1: 正则匹配常见股票代码格式
    ticker_pattern = r'\b([A-Z]{1,5})\b'
    potential_tickers = re.findall(ticker_pattern, prompt.upper())
    
    # 过滤掉常见英文单词
    common_words = {'THE', 'AND', 'FOR', 'META', 'APPLE', 'GOOGLE', 'TESLA', 'AMAZON', 'MICROSOFT'}
    filtered_tickers = [t for t in potential_tickers if t in common_words or len(t) <= 4]
    
    if filtered_tickers:
        return filtered_tickers[0]
    
    # 方法2: 使用LLM提取
    if llm:
        try:
            extraction_prompt = f"""从以下用户查询中提取股票代码（Ticker Symbol）。
如果是公司名称，请转换为对应的股票代码。
只返回股票代码，不要有任何其他文字。

用户查询: {prompt}

股票代码:"""
            response = llm.invoke([HumanMessage(content=extraction_prompt)])
            ticker = response.content.strip().upper()
            # 验证格式
            if len(ticker) <= 5 and ticker.isalpha():
                return ticker
        except Exception as e:
            logger.error(f"LLM提取ticker失败: {e}")
    
    return "SPY"  # 默认返回标普500 ETF

@tool
def get_breaking_news(topic: str) -> str:
    """
    通过 Finnhub API 获取关于特定股票代码的最新金融新闻，
    并进行相关性过滤以提高质量。
    """
    logger.info(f"🔍 正在搜索 '{topic}' 的最新新闻...")
    
    # 扩大搜索时间范围到14天
    end_date = datetime.now()
    start_date = end_date - timedelta(days=14)
    
    url = (
        f"{FINNHUB_BASE_URL}/company-news?symbol={topic}"
        f"&from={start_date.strftime('%Y-%m-%d')}"
        f"&to={end_date.strftime('%Y-%m-%d')}"
        f"&token={FINNHUB_API_KEY}"
    )
    
    try:
        response = requests.get(url, timeout=15)
        
        if response.status_code == 429:
            logger.warning("⚠️ Finnhub API 速率限制")
            return f"API 请求过于频繁，请稍后重试。"
        
        response.raise_for_status()
        news_data: List[Dict] = response.json()
        
        if not news_data:
            return f"未找到关于 {topic} 的最新新闻（过去14天）。"
        
        # 定义相关关键词（更精确的过滤）
        high_priority_keywords = [
            'earnings', 'revenue', 'profit', 'loss', 'beat', 'miss',
            'acquisition', 'merger', 'partnership', 'deal',
            'product', 'launch', 'release', 'announce',
            'supply chain', 'manufacturing', 'production',
            'lawsuit', 'regulation', 'investigation',
            'upgrade', 'downgrade', 'target price',
            topic.lower()
        ]
        
        # 对新闻进行相关性评分
        scored_news = []
        for item in news_data:
            headline = item.get('headline', '').lower()
            summary = item.get('summary', '').lower()
            combined_text = f"{headline} {summary}"
            
            # 计算相关性分数
            relevance_score = sum(1 for kw in high_priority_keywords if kw in combined_text)
            
            # 时间衰减：越新的新闻权重越高
            news_timestamp = item.get('datetime', 0)
            news_date = datetime.fromtimestamp(news_timestamp)
            days_old = (datetime.now() - news_date).days
            time_weight = max(0, 10 - days_old)
            
            final_score = relevance_score * 10 + time_weight
            
            scored_news.append({
                'item': item,
                'score': final_score,
                'days_old': days_old
            })
        
        # 按分数排序
        scored_news.sort(key=lambda x: x['score'], reverse=True)
        
        # 格式化Top 3相关新闻
        formatted_news = []
        for entry in scored_news[:3]:
            item = entry['item']
            days_old = entry['days_old']
            
            dt_str = datetime.fromtimestamp(item.get('datetime', 0)).strftime('%Y-%m-%d %H:%M')
            age_str = f"({days_old}天前)" if days_old > 0 else "(今日)"
            
            formatted_news.append(
                f"【时间: {dt_str} {age_str}】\n"
                f"标题: {item.get('headline', 'N/A')}\n"
                f"摘要: {item.get('summary', 'N/A')}\n"
                f"来源: {item.get('source', 'Unknown')}"
            )
        
        if not formatted_news:
            return f"未找到与 {topic} 高度相关的新闻（已搜索过去14天）。"
            
        return "\n\n" + "="*60 + "\n\n".join(formatted_news)
        
    except requests.exceptions.Timeout:
        logger.error("Finnhub API 超时")
        return "网络连接超时，请检查网络后重试。"
    except requests.exceptions.HTTPError as e:
        logger.error(f"Finnhub HTTP 错误: {e}")
        return f"API 返回错误: {e.response.status_code}"
    except Exception as e:
        logger.exception("获取新闻时发生未知错误")
        return f"获取新闻失败: {str(e)}"

@tool
def analyze_article_sentiment_and_event(article_text: str) -> dict:
    """
    使用真实的 FinBERT 模型分析新闻文章的情感倾向，
    并通过规则引擎识别事件类型。
    """
    logger.info("🤖 正在执行 FinBERT 情感分析...")
    
    if not finbert_model or not finbert_tokenizer:
        logger.warning("FinBERT 模型不可用，使用备用规则引擎")
        return _fallback_sentiment_analysis(article_text)
    
    try:
        # 截断文本以适应模型（FinBERT最大512 tokens）
        inputs = finbert_tokenizer(
            article_text[:2000],  # 截取前2000字符
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True
        )
        
        # 移动到相同设备
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # 推理
        with torch.no_grad():
            outputs = finbert_model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
        
        # FinBERT 输出: [negative, neutral, positive]
        negative_prob = probs[0][0].item()
        neutral_prob = probs[0][1].item()
        positive_prob = probs[0][2].item()
        
        # 计算综合情感分数 [-1, 1]
        sentiment_score = positive_prob - negative_prob
        
        # 识别事件类型
        event_type = _detect_event_type(article_text, sentiment_score)
        
        logger.info(f"✅ 情感分析完成: {sentiment_score:.3f} | 事件类型: {event_type}")
        
        return {
            'sentiment': round(sentiment_score, 3),
            'event_type': event_type,
            'confidence': {
                'positive': round(positive_prob, 3),
                'neutral': round(neutral_prob, 3),
                'negative': round(negative_prob, 3)
            }
        }
        
    except Exception as e:
        logger.error(f"FinBERT 推理失败: {e}")
        return _fallback_sentiment_analysis(article_text)

def _fallback_sentiment_analysis(text: str) -> dict:
    """备用的基于规则的情感分析"""
    text_lower = text.lower()
    
    positive_keywords = ['beat', 'surge', 'gain', 'profit', 'growth', 'success', 'partnership', 'innovation']
    negative_keywords = ['miss', 'fall', 'loss', 'lawsuit', 'investigation', 'decline', 'concern', 'risk']
    
    pos_count = sum(1 for kw in positive_keywords if kw in text_lower)
    neg_count = sum(1 for kw in negative_keywords if kw in text_lower)
    
    sentiment = (pos_count - neg_count) / max(pos_count + neg_count, 1)
    event_type = _detect_event_type(text, sentiment)
    
    return {
        'sentiment': round(sentiment, 3),
        'event_type': event_type,
        'confidence': {'method': 'rule_based'}
    }

def _detect_event_type(text: str, sentiment: float) -> str:
    """基于规则的事件类型检测"""
    text_lower = text.lower()
    
    # 事件类型关键词映射
    event_patterns = {
        'Earnings_Positive': ['earnings beat', 'profit surge', 'revenue growth', 'beat estimate'],
        'Earnings_Negative': ['earnings miss', 'profit decline', 'miss estimate', 'revenue fall'],
        'Merger_Acquisition': ['acquisition', 'merger', 'acquire', 'buyout', 'takeover'],
        'Product_Launch': ['launch', 'release', 'unveil', 'introduce', 'new product'],
        'Legal_Issue': ['lawsuit', 'investigation', 'regulatory', 'fine', 'violation'],
        'Partnership': ['partnership', 'collaboration', 'deal', 'agreement', 'contract'],
        'Supply_Chain': ['supply chain', 'manufacturing', 'production', 'shortage', 'logistics'],
        'Analyst_Rating': ['upgrade', 'downgrade', 'target price', 'rating', 'analyst']
    }
    
    for event_type, keywords in event_patterns.items():
        if any(kw in text_lower for kw in keywords):
            # 根据情感调整事件类型
            if sentiment > 0.3:
                return f"{event_type}_Positive"
            elif sentiment < -0.3:
                return f"{event_type}_Negative"
            else:
                return event_type
    
    # 默认分类
    if sentiment > 0.3:
        return "General_Positive"
    elif sentiment < -0.3:
        return "General_Negative"
    else:
        return "General_Neutral"

@tool
def get_reddit_sentiment(ticker: str) -> Dict:
    """
    监控 Reddit 金融板块，计算关于特定股票的 VADER 情绪得分和提及次数。
    优化了速率限制处理和缓存机制。
    """
    if not reddit or not vader_analyzer:
        return {
            'vader_score': 0.0,
            'mentions': 0,
            'source': 'Error - Reddit未初始化'
        }

    logger.info(f"📱 正在监控 Reddit 上关于 {ticker} 的社交情绪...")
    
    # 检查速率限制
    try:
        limits = reddit.auth.limits
        remaining = limits.get('remaining', 1000)
        if remaining < 50:
            logger.warning(f"⚠️ Reddit API 配额不足 (剩余: {remaining})")
            return {
                'vader_score': 0.0,
                'mentions': 0,
                'source': 'Rate_Limited'
            }
    except:
        pass
    
    total_compound_score = 0.0
    mentions_count = 0
    subreddits_to_monitor = ['wallstreetbets', 'stocks', 'investing']
    search_limit = 50  # 降低限制以保护API配额
    
    try:
        for subreddit_name in subreddits_to_monitor:
            time.sleep(0.1)  # 添加延迟
            
            try:
                subreddit = reddit.subreddit(subreddit_name)
                
                # 搜索相关帖子
                for submission in subreddit.hot(limit=search_limit):
                    ticker_upper = ticker.upper()
                    title_upper = submission.title.upper()
                    selftext_upper = submission.selftext.upper()
                    
                    # 更精确的匹配：避免误匹配
                    if f"${ticker_upper}" in title_upper or f"${ticker_upper}" in selftext_upper or \
                       f" {ticker_upper} " in f" {title_upper} " or f" {ticker_upper} " in f" {selftext_upper} ":
                        
                        mentions_count += 1
                        
                        # VADER 情感分析
                        text_to_analyze = submission.title + " " + submission.selftext[:300]
                        vs = vader_analyzer.polarity_scores(text_to_analyze)
                        total_compound_score += vs['compound']
                        
            except Exception as sub_e:
                logger.error(f"抓取 r/{subreddit_name} 失败: {sub_e}")
                continue
        
        # 计算平均情绪
        avg_vader = total_compound_score / mentions_count if mentions_count > 0 else 0.0
        
        logger.info(f"✅ Reddit分析完成: VADER={avg_vader:.3f}, 提及次数={mentions_count}")
        
        return {
            'vader_score': round(avg_vader, 3),
            'mentions': mentions_count,
            'source': f'{len(subreddits_to_monitor)}个板块 (Top {search_limit} Posts)',
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
    
    except Exception as e:
        logger.error(f"Reddit 分析失败: {e}")
        return {
            'vader_score': 0.0,
            'mentions': 0,
            'source': f'Error: {str(e)}'
        }

# 定义工具列表
tools = [get_breaking_news, analyze_article_sentiment_and_event, get_reddit_sentiment]

# ==================== LangGraph 节点定义 ====================

def news_ingestor_node(state: AgentState) -> AgentState:
    """提取股票代码并调用新闻API"""
    ticker = extract_ticker_from_prompt(state["user_prompt"])
    logger.info(f"📊 提取的股票代码: {ticker}")
    
    news_text = get_breaking_news.invoke({"topic": ticker})
    
    return {
        "breaking_news": news_text,
        "target_ticker": ticker,
        "user_prompt": state["user_prompt"]
    }

def sentiment_event_node(state: AgentState) -> AgentState:
    """调用FinBERT模型分析新闻情感和事件类型"""
    analysis_result = analyze_article_sentiment_and_event.invoke({
        "article_text": state["breaking_news"]
    })
    return {"sentiment_event_analysis": analysis_result}

def social_sentiment_node(state: AgentState) -> AgentState:
    """调用Reddit API获取社交情绪"""
    sentiment_result = get_reddit_sentiment.invoke({
        "ticker": state["target_ticker"]
    })
    return {"social_sentiment": sentiment_result}

def synthesis_node(state: AgentState) -> AgentState:
    """
    整合所有信息，生成最终投资建议报告。
    使用当前时间确保信息的即时性。
    """
    logger.info("📝 正在生成最终报告...")
    
    # 提取所有数据
    ticker = state.get("target_ticker", "未知")
    news = state.get("breaking_news", "无新闻数据")
    sentiment_analysis = state.get("sentiment_event_analysis", {})
    social_sentiment = state.get("social_sentiment", {})
    user_query = state.get("user_prompt", "")
    
    # 获取当前时间
    current_time = datetime.now().strftime('%Y年%m月%d日 %H:%M')
    
    # 构建系统提示
    system_prompt = f"""你是一位经验丰富的金融分析师，专门撰写专业的股票投资分析报告。

**当前时间**: {current_time}

**重要**: 你必须基于以下**最新数据**进行分析，这些数据都是实时或近期的信息：
1. 最新新闻（过去14天内）
2. FinBERT AI模型的实时情感分析
3. Reddit社区的最新讨论情绪

你的报告必须：
- 明确标注分析时间为 {current_time}
- 强调所有数据的时效性（新闻日期、社交媒体时间戳等）
- 基于最新事件提供前瞻性建议
- 结构清晰：摘要 → 新闻分析 → 情感分析 → 社交情绪 → 投资建议
- 提供具体的操作建议（买入/持有/卖出）和理由
- 风险提示必不可少

输出格式要求：
## {ticker} 投资分析报告
**分析时间**: {current_time}
**分析师**: AI Financial Analyst

### 一、执行摘要
[3-5句话概括核心观点和建议]

### 二、最新新闻事件分析
[分析新闻的关键信息和市场影响]

### 三、AI情感分析结果
[FinBERT模型的情感评分和事件类型解读]

### 四、社交媒体情绪
[Reddit等平台的投资者情绪]

### 五、投资建议
**评级**: [买入/持有/卖出]
**目标价/止损位**: [如果适用]
**理由**: [详细说明]

### 六、风险提示
[列出主要风险因素]
"""

    # 构建用户上下文
    user_context = f"""
## 用户查询
{user_query}

## 最新新闻数据
{news}

## FinBERT AI情感分析结果
- 情感得分: {sentiment_analysis.get('sentiment', 'N/A')} (范围: -1到1，负值表示消极，正值表示积极)
- 事件类型: {sentiment_analysis.get('event_type', 'N/A')}
- 模型置信度: {json.dumps(sentiment_analysis.get('confidence', {}), indent=2)}

## Reddit社交情绪分析
- VADER情绪得分: {social_sentiment.get('vader_score', 'N/A')} (范围: -1到1)
- 提及次数: {social_sentiment.get('mentions', 0)}
- 数据来源: {social_sentiment.get('source', 'N/A')}
- 采集时间: {social_sentiment.get('timestamp', '未知')}

请基于以上**最新数据**生成详细的投资分析报告。
"""

    try:
        # 调用LLM生成报告
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_context)
        ]
        
        response = llm.invoke(messages)
        final_report = response.content
        
        logger.info("✅ 报告生成成功")
        
    except Exception as e:
        logger.error(f"报告生成失败: {e}")
        final_report = f"""
# 报告生成失败

抱歉，由于以下原因无法生成完整报告：
{str(e)}

## 原始数据摘要
- 股票代码: {ticker}
- 情感得分: {sentiment_analysis.get('sentiment', 'N/A')}
- Reddit提及: {social_sentiment.get('mentions', 0)}次

请检查API配置或稍后重试。
"""
    
    return {"final_report": final_report}

# ==================== 构建LangGraph ====================

def build_agent_graph():
    """构建并编译Agent工作流图"""
    workflow = StateGraph(AgentState)
    
    # 添加节点
    workflow.add_node("News_Ingestor", news_ingestor_node)
    workflow.add_node("Sentiment_Event_Agent", sentiment_event_node)
    workflow.add_node("Social_Sentiment_Agent", social_sentiment_node)
    workflow.add_node("Synthesis_Agent", synthesis_node)
    
    # 设置入口
    workflow.set_entry_point("News_Ingestor")
    
    # 定义边（工作流）
    workflow.add_edge("News_Ingestor", "Sentiment_Event_Agent")
    workflow.add_edge("News_Ingestor", "Social_Sentiment_Agent")
    workflow.add_edge("Sentiment_Event_Agent", "Synthesis_Agent")
    workflow.add_edge("Social_Sentiment_Agent", "Synthesis_Agent")
    workflow.add_edge("Synthesis_Agent", END)
    
    # 编译
    app = workflow.compile()
    logger.info("🎉 Agent工作流编译完成")
    
    return app

# 创建全局Agent实例
agent_app = build_agent_graph()

# ==================== 主运行函数 ====================

def run_analysis(user_prompt: str) -> Dict:
    """
    执行完整的金融分析流程
    
    Args:
        user_prompt: 用户的查询问题
        
    Returns:
        包含最终报告和中间数据的字典
    """
    if not llm:
        return {
            "final_report": "❌ 系统错误：LLM未初始化，请检查API配置。",
            "error": True
        }
    
    logger.info(f"\n{'='*60}\n🚀 开始分析: {user_prompt}\n{'='*60}")
    
    try:
        initial_state = {"user_prompt": user_prompt}
        result = agent_app.invoke(initial_state, config={"recursion_limit": 50})
        
        logger.info("✅ 分析完成")
        return result
        
    except Exception as e:
        logger.exception("分析过程中发生错误")
        return {
            "final_report": f"❌ 分析失败: {str(e)}",
            "error": True,
            "error_details": str(e)
        }

# ==================== 命令行测试 ====================

if __name__ == "__main__":
    # 测试查询
    test_queries = [
        "分析一下特斯拉(TSLA)最近的新闻和投资机会",
        "Meta最近有什么重大产品发布吗？现在适合买入吗？",
    ]
    
    for query in test_queries:
        result = run_analysis(query)
        print("\n" + "="*80)
        print(result.get('final_report', '未生成报告'))
        print("="*80 + "\n")
        time.sleep(2)  # 避免API速率限制