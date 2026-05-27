"""AI Class Worker 配置 — 从环境变量读取"""
import os
from dotenv import load_dotenv

load_dotenv()

# Supabase（使用 service_role_key 绕过 RLS）
SUPABASE_URL: str = os.environ["SUPABASE_URL"]
SUPABASE_SERVICE_ROLE_KEY: str = os.environ["SUPABASE_SERVICE_ROLE_KEY"]

# Gemini API Key
GEMINI_API_KEY: str = os.environ.get("GEMINI_API_KEY", "")

# 使用轻量文本模型，够用且速度快
AI_MODEL = "gemini-3.5-flash"

# Worker 轮询间隔（秒）
POLL_INTERVAL: int = int(os.environ.get("POLL_INTERVAL", "5"))
