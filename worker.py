"""
AI Class Worker
轮询 Supabase analyses 表，对每条 pending 任务调用 Gemini 分析学生回答。
部署在本地或内网服务器，只需出站连接，无需公网入站端口。
"""
import asyncio
from datetime import datetime, timezone

from supabase import create_client, Client

import config
from ai_client import analyze


# ── Supabase 客户端（service_role，绕过 RLS）──────────────────────────────
supabase: Client = create_client(
    config.SUPABASE_URL,
    config.SUPABASE_SERVICE_ROLE_KEY,
)


# ── 任务处理 ──────────────────────────────────────────────────────────────

async def process_task(task: dict):
    """处理单条 analyses 任务"""
    analysis_id = task["id"]
    question_id = task["question_id"]
    custom_prompt: str | None = task.get("prompt")

    print(f"\n{'='*60}")
    print(f"[Worker] 开始处理分析任务: {analysis_id}")
    print(f"[Worker] 问题 ID: {question_id}")

    # 1. 标记为 processing（防止重复消费）
    supabase.table("analyses").update({"status": "processing"}).eq("id", analysis_id).execute()

    try:
        # 2. 读取问题内容
        q_res = supabase.table("questions").select("content").eq("id", question_id).single().execute()
        if not q_res.data:
            raise RuntimeError(f"问题 {question_id} 不存在")
        question_content: str = q_res.data["content"]

        # 3. 读取所有回答
        s_res = (
            supabase.table("submissions")
            .select("raw_text, created_at")
            .eq("question_id", question_id)
            .order("created_at", desc=False)
            .execute()
        )
        submissions: list[dict] = s_res.data or []

        print(f"[Worker] 题目：{question_content[:40]}...")
        print(f"[Worker] 共 {len(submissions)} 条回答")

        if not submissions:
            raise RuntimeError("该问题暂无学生回答，无法分析")

        # 4. 调用 Gemini 分析
        if custom_prompt:
            print(f"[Worker] 使用自定义 Prompt（{len(custom_prompt)} 字）")
        result_text = await analyze(question_content, submissions, custom_prompt)

        # 5. 写回结果
        now = datetime.now(timezone.utc).isoformat()
        supabase.table("analyses").update({
            "status": "done",
            "result": result_text,
            "completed_at": now,
        }).eq("id", analysis_id).execute()

        print(f"[Worker] 任务完成: {analysis_id}")

    except Exception as e:
        error_msg = str(e)
        print(f"[Worker] 任务失败: {analysis_id} — {error_msg}")
        supabase.table("analyses").update({
            "status": "error",
            "error_msg": error_msg,
        }).eq("id", analysis_id).execute()


# ── 主轮询循环 ────────────────────────────────────────────────────────────

async def main():
    print("[Worker] AI Class 分析 Worker 启动")
    print(f"[Worker] Supabase URL: {config.SUPABASE_URL}")
    print(f"[Worker] 轮询间隔: {config.POLL_INTERVAL} 秒")
    print(f"[Worker] AI 模型: {config.AI_MODEL}")

    if not config.GEMINI_API_KEY:
        print("[Worker] ⚠️  警告：GEMINI_API_KEY 未配置，AI 分析将失败")

    while True:
        try:
            # 取一条最早的 pending 任务
            res = (
                supabase.table("analyses")
                .select("id, question_id, prompt")
                .eq("status", "pending")
                .order("created_at", desc=False)
                .limit(1)
                .execute()
            )
            tasks = res.data or []

            if tasks:
                await process_task(tasks[0])
            else:
                # 无任务时静默等待
                pass

        except Exception as e:
            print(f"[Worker] 轮询异常: {e}")

        await asyncio.sleep(config.POLL_INTERVAL)


if __name__ == "__main__":
    asyncio.run(main())
