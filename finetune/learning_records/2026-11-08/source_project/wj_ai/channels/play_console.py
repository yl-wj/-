import asyncio
import os
from pathlib import Path

from dotenv import load_dotenv

from wj_ai.agent.agent import Agent
from wj_ai.channels.console_channel import ConsoleChannel


async def main():
    # 1. 在加载 Agent（可能解压模型到临时目录）之前读取本地开发配置。
    # 仓库根目录的 .env 用于 Docker，其映射端口不适用于本地服务。
    repo_dir = Path(__file__).resolve().parents[2]
    project_dir = repo_dir / "ecs_demo"
    env_file = project_dir / ".env"
    load_dotenv(env_file)

    required_vars = ("MYSQL_PASSWORD", "NEO4J_PASSWORD", "DASHSCOPE_API_KEY")
    missing = [name for name in required_vars if not os.getenv(name)]
    if missing:
        raise RuntimeError(
            f"缺少配置: {', '.join(missing)}。请在 {env_file} 中填写，"
            "可参考 ecs_demo/.env.example。若 IDE 设置了同名的空环境变量，请删除或填写。"
        )

    # 模型路径相对于 ecs_demo 解析，避免受 IDE 工作目录影响。
    model_path = Path(os.getenv("EMBEDDING_MODEL", "./models/bge-base-zh-v1.5"))
    if not model_path.is_absolute():
        model_path = project_dir / model_path
    os.environ["EMBEDDING_MODEL"] = str(model_path.resolve())

    agent = Agent.load(str(project_dir))

    # 2. 创建控制台通道
    channel = ConsoleChannel(sender_id="my-user")

    # 3. 定义消息处理函数
    async def handle_message(user_message):
        response = await agent.handle_message(
            message=user_message.text,
            sender_id=user_message.sender_id,
        )

        # 4. 通过输出通道显示回复
        output = channel.get_output_channel()
        for msg in response.messages:
            await output.send_response(user_message.sender_id, msg)

    # 5. 运行交互式控制台
    await channel.run_interactive(handle_message)


if __name__ == "__main__":
    asyncio.run(main())
