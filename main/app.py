import streamlit as st
import json
from datetime import datetime
import time
import sys

# 导入主程序
try:
    from agent_main import run_analysis, logger
except ImportError:
    st.error("❌ 无法导入 agent_main.py，请确保该文件在同一目录下。")
    st.stop()

# ==================== 页面配置 ====================

st.set_page_config(
    page_title="金融AI投资顾问",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== 自定义CSS ====================

st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1E88E5;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #1E88E5;
        color: white;
        font-size: 1.1rem;
        padding: 0.75rem;
        border-radius: 8px;
        border: none;
        font-weight: bold;
    }
    .stButton>button:hover {
        background-color: #1565C0;
        border: none;
    }
    .info-box {
        background-color: #E3F2FD;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #1E88E5;
        margin: 1rem 0;
    }
    .warning-box {
        background-color: #FFF3E0;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #FF9800;
        margin: 1rem 0;
    }
    .success-box {
        background-color: #E8F5E9;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #4CAF50;
        margin: 1rem 0;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        text-align: center;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

# ==================== 初始化Session State ====================

if 'analysis_history' not in st.session_state:
    st.session_state.analysis_history = []

if 'current_result' not in st.session_state:
    st.session_state.current_result = None

# ==================== 侧边栏 ====================

with st.sidebar:
    st.image("https://via.placeholder.com/300x100.png?text=AI+Financial+Advisor", use_container_width=True)
    
    st.markdown("### 📊 功能特性")
    st.markdown("""
    - ✅ **实时新闻监控** (Finnhub API)
    - ✅ **AI情感分析** (FinBERT模型)
    - ✅ **社交情绪监测** (Reddit)
    - ✅ **智能投资建议** (DeepSeek LLM)
    """)
    
    st.markdown("---")
    
    st.markdown("### 🔧 系统状态")
    
    # 显示系统组件状态
    try:
        from agent_main import llm, reddit, finbert_model
        
        st.markdown(f"**LLM**: {'🟢 运行中' if llm else '🔴 未连接'}")
        st.markdown(f"**Reddit**: {'🟢 运行中' if reddit else '🔴 未连接'}")
        st.markdown(f"**FinBERT**: {'🟢 已加载' if finbert_model else '🔴 未加载'}")
    except:
        st.warning("⚠️ 无法检测系统状态")
    
    st.markdown("---")
    
    st.markdown("### 📚 使用示例")
    example_queries = [
        "分析特斯拉(TSLA)最近的新闻",
        "苹果公司现在适合买入吗？",
        "Meta最近有什么产品发布？",
        "英伟达(NVDA)的投资价值如何？",
        "分析微软(MSFT)的最新动态"
    ]
    
    for i, example in enumerate(example_queries, 1):
        if st.button(f"示例 {i}", key=f"example_{i}"):
            st.session_state.user_input = example
            st.rerun()
    
    st.markdown("---")
    
    # 清除历史按钮
    if st.button("🗑️ 清除历史记录"):
        st.session_state.analysis_history = []
        st.session_state.current_result = None
        st.success("历史记录已清除")
        time.sleep(1)
        st.rerun()
    
    st.markdown("---")
    st.markdown("### ⚠️ 免责声明")
    st.caption("""
    本系统提供的分析仅供参考，不构成投资建议。
    投资有风险，决策需谨慎。请在专业顾问指导下做出投资决策。
    """)

# ==================== 主界面 ====================

# 标题
st.markdown('<div class="main-header">📈 AI金融投资顾问</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">基于实时新闻、AI情感分析和社交媒体情绪的智能投资决策系统</div>', unsafe_allow_html=True)

# 信息提示卡片
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="metric-card">
        <h3>🔍</h3>
        <h4>实时数据</h4>
        <p>监控最新14天的市场新闻</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="metric-card">
        <h3>🤖</h3>
        <h4>AI分析</h4>
        <p>FinBERT深度学习模型</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="metric-card">
        <h3>💡</h3>
        <h4>智能建议</h4>
        <p>综合多维度数据决策</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ==================== 输入区域 ====================

st.markdown("### 💬 输入您的问题")

# 获取用户输入
if 'user_input' not in st.session_state:
    st.session_state.user_input = ""

user_prompt = st.text_area(
    "请输入您想分析的股票或问题：",
    value=st.session_state.user_input,
    height=100,
    placeholder="例如：分析一下特斯拉(TSLA)最近的新闻和投资机会\n或：Meta最近有什么重大产品发布吗？现在适合买入吗？",
    help="支持股票代码（如 TSLA）或公司名称（如 特斯拉、Tesla）"
)

# 分析按钮
col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])

with col_btn2:
    analyze_button = st.button("🚀 开始分析", type="primary")

# ==================== 执行分析 ====================

if analyze_button and user_prompt.strip():
    
    # 清除之前的输入状态
    if 'user_input' in st.session_state:
        st.session_state.user_input = ""
    
    with st.spinner("🔄 正在分析中，请稍候..."):
        
        # 显示进度条
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        status_text.text("📡 正在获取最新新闻...")
        progress_bar.progress(20)
        time.sleep(0.5)
        
        status_text.text("🤖 正在执行AI情感分析...")
        progress_bar.progress(40)
        time.sleep(0.5)
        
        status_text.text("📱 正在监控社交媒体情绪...")
        progress_bar.progress(60)
        time.sleep(0.5)
        
        status_text.text("📝 正在生成投资建议报告...")
        progress_bar.progress(80)
        
        # 执行分析
        try:
            result = run_analysis(user_prompt)
            
            progress_bar.progress(100)
            status_text.text("✅ 分析完成！")
            time.sleep(0.5)
            
            # 清除进度显示
            progress_bar.empty()
            status_text.empty()
            
            # 保存结果
            st.session_state.current_result = result
            
            # 添加到历史记录
            st.session_state.analysis_history.append({
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'query': user_prompt,
                'result': result
            })
            
        except Exception as e:
            st.error(f"❌ 分析失败: {str(e)}")
            logger.exception("Streamlit 分析失败")

elif analyze_button and not user_prompt.strip():
    st.warning("⚠️ 请先输入您的问题")

# ==================== 显示结果 ====================

if st.session_state.current_result:
    result = st.session_state.current_result
    
    st.markdown("---")
    st.markdown("## 📊 分析结果")
    
    # 检查是否有错误
    if result.get('error'):
        st.error(f"❌ {result.get('final_report', '未知错误')}")
        if 'error_details' in result:
            with st.expander("🔍 查看错误详情"):
                st.code(result['error_details'])
    else:
        # 创建标签页
        tab1, tab2, tab3 = st.tabs(["📄 完整报告", "📈 数据详情", "💾 原始数据"])
        
        with tab1:
            # 显示完整报告
            st.markdown(result.get('final_report', '无报告内容'))
            
            # 下载按钮
            report_text = result.get('final_report', '')
            st.download_button(
                label="📥 下载报告 (Markdown)",
                data=report_text,
                file_name=f"investment_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
                mime="text/markdown"
            )
        
        with tab2:
            # 显示结构化数据
            st.markdown("### 🎯 关键指标")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("#### 📰 情感分析")
                sentiment_data = result.get('sentiment_event_analysis', {})
                
                sentiment_score = sentiment_data.get('sentiment', 0)
                event_type = sentiment_data.get('event_type', 'N/A')
                
                # 情感指示器
                if sentiment_score > 0.3:
                    sentiment_color = "green"
                    sentiment_label = "积极 🟢"
                elif sentiment_score < -0.3:
                    sentiment_color = "red"
                    sentiment_label = "消极 🔴"
                else:
                    sentiment_color = "orange"
                    sentiment_label = "中性 🟡"
                
                st.metric("情感得分", f"{sentiment_score:.3f}", sentiment_label)
                st.info(f"**事件类型**: {event_type}")
                
                # 显示置信度（如果有）
                if 'confidence' in sentiment_data:
                    confidence = sentiment_data['confidence']
                    with st.expander("🔍 查看模型置信度"):
                        if isinstance(confidence, dict) and 'positive' in confidence:
                            st.write(f"- 积极: {confidence.get('positive', 0):.3f}")
                            st.write(f"- 中性: {confidence.get('neutral', 0):.3f}")
                            st.write(f"- 消极: {confidence.get('negative', 0):.3f}")
                        else:
                            st.json(confidence)
            
            with col2:
                st.markdown("#### 📱 社交情绪")
                social_data = result.get('social_sentiment', {})
                
                vader_score = social_data.get('vader_score', 0)
                mentions = social_data.get('mentions', 0)
                
                # VADER指示器
                if vader_score > 0.2:
                    vader_label = "乐观 📈"
                elif vader_score < -0.2:
                    vader_label = "悲观 📉"
                else:
                    vader_label = "中立 ➡️"
                
                st.metric("VADER得分", f"{vader_score:.3f}", vader_label)
                st.metric("讨论热度", f"{mentions} 次提及")
                
                st.caption(f"数据来源: {social_data.get('source', 'N/A')}")
                if 'timestamp' in social_data:
                    st.caption(f"采集时间: {social_data['timestamp']}")
            
            st.markdown("---")
            
            # 新闻摘要
            st.markdown("#### 📰 最新新闻摘要")
            news_text = result.get('breaking_news', '无新闻数据')
            
            if "未找到" in news_text or "失败" in news_text:
                st.warning(news_text)
            else:
                # 分割新闻条目
                news_items = news_text.split("="*60)
                for i, item in enumerate(news_items[:3], 1):
                    if item.strip():
                        with st.expander(f"📄 新闻 {i}"):
                            st.markdown(item.strip())
        
        with tab3:
            # 显示原始JSON数据
            st.markdown("### 🔍 原始数据")
            st.json(result)

# ==================== 历史记录 ====================

if st.session_state.analysis_history:
    st.markdown("---")
    st.markdown("## 📚 历史分析记录")
    
    for i, record in enumerate(reversed(st.session_state.analysis_history[-5:]), 1):
        with st.expander(f"🕐 {record['timestamp']} - {record['query'][:50]}..."):
            st.markdown(f"**查询**: {record['query']}")
            st.markdown("**报告摘要**:")
            
            # 显示报告的前500字符
            report = record['result'].get('final_report', '')
            st.markdown(report[:500] + "..." if len(report) > 500 else report)
            
            if st.button("查看完整报告", key=f"view_history_{i}"):
                st.session_state.current_result = record['result']
                st.rerun()

# ==================== 页脚 ====================

st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 2rem 0;'>
    <p>📈 <strong>AI金融投资顾问</strong> | 基于 LangGraph + FinBERT + DeepSeek 构建</p>
    <p style='font-size: 0.9rem;'>数据来源: Finnhub API, Reddit API, FinBERT Model</p>
    <p style='font-size: 0.8rem; color: #999;'>⚠️ 本系统仅供参考，不构成投资建议 | © 2024</p>
</div>
""", unsafe_allow_html=True)