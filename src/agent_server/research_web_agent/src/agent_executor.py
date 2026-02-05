from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.utils import new_agent_text_message
from .agent_research_web import ResearchWebAgent


class ResearchWebAgentExecutor(AgentExecutor):
    
    
    def __init__(self):
        self.agent = ResearchWebAgent()
    
    async def execute(
        self,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> None:
        user_input = context.get_user_input()

        # Pass input to the LangGraph agent
        result = await self.agent.invoke(user_input)
        
        await event_queue.enqueue_event(
            new_agent_text_message(result)
        )
        
    async def cancel(
        self,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> None:
        raise Exception("Cancelamento não é permitido")