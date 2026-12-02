"""Project application entry point using the local command-model profile."""
from pathlib import Path
import sys,os,logging
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'ecs_demo'))
from dotenv import load_dotenv
load_dotenv(ROOT/'ecs_demo/.env')
os.environ.setdefault('EMBEDDING_MODEL',str(ROOT/'ecs_demo/models/bge-base-zh-v1.5'))
os.environ['HF_HUB_OFFLINE']='1'
os.chdir(ROOT/'ecs_demo')
logging.basicConfig(level=logging.INFO)
from wj_ai.agent.agent import Agent,AgentConfig
from wj_ai.api.server import WJServer
config=AgentConfig(prefer_project_source=True,config_path=str(ROOT/'deployment/local_model/config.yml'),endpoints_path=str(ROOT/'deployment/local_model/endpoints.yml'))
agent=Agent.load(ROOT/'ecs_demo',config=config)
assert agent.command_generator.config.model=='customer-command-4b-v3-20261201'
assert agent.command_generator.config.max_tokens==128
server=WJServer(agent=agent)
@server.app.get('/deployment/health')
async def deployment_health():
    return {'profile':'local-command-4b-v3-20261201','model':agent.command_generator.config.model,'api_base':agent.command_generator.config.api_base,'max_tokens':agent.command_generator.config.max_tokens,'timeout':agent.command_generator.config.timeout}
server.run(host='127.0.0.1',port=5005)
