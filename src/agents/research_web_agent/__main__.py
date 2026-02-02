import uvicorn

from a2a.server.apps import A2AStarletteApplication
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentSkill,
)

from agent.agent_executor import (
    ResearchWebAgentExecutor,
)


if __name__ == '__main__':

    # Skills definition
    skill = AgentSkill(
        id='Research Web',
        name='Returns research web results',
        description='Agent that can research the web and return results.',
        tags=['research', 'web'],
        examples=['search for AI news of conference the send brazil 2026', 'find latest research papers on machine learning'],
    )

    #Public agent card definition
    public_agent_card = AgentCard(
        name='Research Web Agent',
        description='Agent that can research the web and return results.',
        url='http://localhost:9999/',
        version='1.0.0',
        default_input_modes=['text'],
        default_output_modes=['text'],
        capabilities=AgentCapabilities(streaming=True),
        skills=[skill],  # Only the basic skill for the public card
        supports_authenticated_extended_card=False, #More detailer need authentication
    )

    request_handler = DefaultRequestHandler(
        agent_executor=ResearchWebAgentExecutor(),
        task_store=InMemoryTaskStore(),
    )

    server = A2AStarletteApplication(
        agent_card=public_agent_card,
        http_handler=request_handler,
        extended_agent_card=None,
    )

    uvicorn.run(
        server.build(), 
        host='0.0.0.0', 
        port=9999
    )