"""AI Class — Gemini 文本分析客户端"""
import asyncio
from google import genai

import config


ANALYSIS_PROMPT_TEMPLATE = """\
你是一位经验丰富的小学三年级语文教师助手。

课堂题目：{question}

全班共提交了 {count} 条回答：
{submissions}

请分析以上回答，严格按照以下格式输出（每个标题单独一行，内容紧跟其后）：

【学生识别】
逐条列出每条回答中的学号和核心内容。若回答中未注明学号，标注"未标注"。

【整体情况】
用 1-2 句话总结全班对本题的整体理解水平。

【正确理解】
列出学生中常见的正确理解角度（用短句列举）。

【常见错误】
列出学生中常见的错误或不完整理解（用短句列举）。若无明显错误，写"暂未发现明显错误"。

【典型回答】
摘录 2-3 条最有代表性的回答原文（含学号或序号）。

【教学建议】
针对本班实际情况，给出 2-3 条具体的下一步讲解建议。

请用简洁中文回答，语言适合教师在课堂快速参考。\
"""


def _format_submissions(submissions: list[dict]) -> str:
    """将 submissions 列表格式化为带序号的文本块"""
    lines = []
    for i, sub in enumerate(submissions, 1):
        raw = sub.get("raw_text", "").strip()
        created = sub.get("created_at", "")[:16].replace("T", " ")
        lines.append(f"[{i}] {raw}  （提交时间：{created}）")
    return "\n".join(lines)


CUSTOM_PROMPT_WRAPPER = """\
课堂题目：{question}

全班共提交了 {count} 条回答：
{submissions}

请按照以下要求进行分析：
{custom_instruction}

请用简洁中文回答，语言适合教师在课堂快速参考。\
"""


def _build_prompt(question_content: str, submissions: list[dict], custom_prompt: str | None = None) -> str:
    if custom_prompt and custom_prompt.strip():
        return CUSTOM_PROMPT_WRAPPER.format(
            question=question_content,
            count=len(submissions),
            submissions=_format_submissions(submissions),
            custom_instruction=custom_prompt.strip(),
        )
    return ANALYSIS_PROMPT_TEMPLATE.format(
        question=question_content,
        count=len(submissions),
        submissions=_format_submissions(submissions),
    )


def _call_gemini_sync(prompt: str) -> str:
    """同步调用 Gemini，在线程池中执行"""
    if not config.GEMINI_API_KEY:
        raise RuntimeError("未配置 GEMINI_API_KEY 环境变量")

    client = genai.Client(api_key=config.GEMINI_API_KEY)
    response = client.models.generate_content(
        model=config.AI_MODEL,
        contents=[prompt],
    )

    if not response.candidates or not response.candidates[0].content.parts:
        raise RuntimeError("Gemini API 返回内容为空")

    text = ""
    for part in response.candidates[0].content.parts:
        if part.text:
            text += part.text

    if not text.strip():
        raise RuntimeError("Gemini API 未返回文本内容")

    return text.strip()


async def analyze(question_content: str, submissions: list[dict], custom_prompt: str | None = None) -> str:
    """
    异步分析学生回答，返回 Gemini 生成的分析文本。

    Args:
        question_content: 教师发布的题目内容
        submissions: 回答列表，每项含 raw_text 和 created_at
        custom_prompt: 教师自定义的分析指令，为 None 时使用默认 prompt

    Returns:
        AI 分析结果文本
    """
    prompt = _build_prompt(question_content, submissions, custom_prompt)
    print(f"   [AI] 题目：{question_content[:30]}...")
    print(f"   [AI] 回答数量：{len(submissions)}")

    result = await asyncio.to_thread(_call_gemini_sync, prompt)

    print(f"   [AI] 分析完成，结果长度：{len(result)} 字符")
    return result
