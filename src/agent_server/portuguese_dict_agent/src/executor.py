from typing import Any
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.utils import new_agent_text_message
from .agent import PortugueseLangChainAgent

class PortugueseDictAgentExecutor(AgentExecutor):
    
    def __init__(self):
        self.agent = PortugueseLangChainAgent()

    async def execute(
        self,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> None:
        user_input = context.get_user_input()

        # Use LangChain Agent
        response_text = await self.agent.arun(user_input)
        
        await event_queue.enqueue_event(
            new_agent_text_message(response_text)
        )
        
    async def cancel(
        self,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> None:
        pass
