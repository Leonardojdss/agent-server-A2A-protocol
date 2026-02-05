import sys
import os
import logging
from dotenv import load_dotenv

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Load env vars
load_dotenv()

# Ensure src is in python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Mount, Route
import uvicorn

from a2a.server.apps import A2AStarletteApplication
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import AgentCard, AgentSkill, AgentCapabilities

# Agent Executors
from src.agent_server.research_web_agent.src.agent_executor import ResearchWebAgentExecutor
from src.agent_server.portuguese_dict_agent.src.executor import PortugueseDictAgentExecutor

async def discovery_endpoint(request):
    """
    Discovery endpoint that lists available agents.
    The orchestrator uses this to know what's available without hardcoding.
    """
    base_url = str(request.base_url).rstrip('/')
    # In a dynamic system, this list could be populated by a registration mechanism.
    agents = [
        {
            "id": "research-web",
            "path": "/research",
            "description": "Realiza pesquisas na web para encontrar artigos, noticias e dados recentes.",
            "card_url": f"{base_url}/research/.well-known/a2a/agent-card"
        },
        {
            "id": "portuguese-dict",
            "path": "/dict",
            "description": "Especialista em língua portuguesa. Use para definições, correções, sinônimos e dúvidas gerais sobre o idioma.",
            "card_url": f"{base_url}/dict/.well-known/a2a/agent-card"
        }
    ]
    return JSONResponse({"agents": agents})

# --- Research Agent Setup ---
skill_research = AgentSkill(
    id='research-web', 
    name='Research Web', 
    description='Pesquisa na web.',
    tags=['research', 'web']
)
card_research = AgentCard(
    name='Research Web Agent',
    description='Agente de pesquisa web.',
    url='/research', 
    version='1.0.0',
    skills=[skill_research],
    capabilities=AgentCapabilities(streaming=True),
    default_input_modes=['text'],
    default_output_modes=['text']
)
app_research = A2AStarletteApplication(
    agent_card=card_research,
    http_handler=DefaultRequestHandler(
        agent_executor=ResearchWebAgentExecutor(),
        task_store=InMemoryTaskStore(),
    )
).build()

# --- Dictionary Agent Setup ---
skill_dict = AgentSkill(
    id='portuguese-dict',
    name='Portuguese Dictionary',
    description='Especialista em língua portuguesa.',
    tags=['dictionary', 'language', 'grammar']
)
card_dict = AgentCard(
    name='Portuguese Dictionary Agent',
    description='Agente especialista em língua portuguesa.',
    url='/dict',
    version='1.0.0',
    skills=[skill_dict],
    capabilities=AgentCapabilities(streaming=True),
    default_input_modes=['text'],
    default_output_modes=['text']
)
app_dict = A2AStarletteApplication(
    agent_card=card_dict,
    http_handler=DefaultRequestHandler(
        agent_executor=PortugueseDictAgentExecutor(),
        task_store=InMemoryTaskStore(),
    )
).build()

# --- Root App ---
# Exposes the discovery endpoint and mounts the agents
routes = [
    Route('/', discovery_endpoint),
    Mount('/research', app=app_research),
    Mount('/dict', app=app_dict),
]

app = Starlette(routes=routes)

if __name__ == '__main__':
    print("Starting Multi-Agent Server on port 9999...")
    uvicorn.run(app, host='0.0.0.0', port=9999)
