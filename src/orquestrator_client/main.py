import asyncio
import json
import logging
import os
import sys
from uuid import uuid4

import httpx
from dotenv import load_dotenv

from a2a.client import A2ACardResolver, A2AClient
from a2a.types import (
    AgentCard,
    Message,
    MessageSendParams,
    Part,
    SendMessageRequest,
    SendStreamingMessageRequest,
)

# Load environment variables from .env file
load_dotenv()

# Try to import OpenAI (assuming it's installed in the env)
try:
    from openai import AsyncOpenAI
except ImportError:
    AsyncOpenAI = None

SERVER_URL = "http://localhost:9999"

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(message)s') # info defaults can be noisy
logger = logging.getLogger(__name__)

async def orchestrate(user_message: str):
    """
    Orchestration logic: Discovery -> Decision (LLM) -> Execution.
    """
    logger.info(f"\n--- [Orchestrator Client] ---")
    logger.info(f"User Input: '{user_message}'")
    
    # 1. DISCOVERY: Find out what agents are available on the server.
    logger.info(f"[1] Discovery: Querying {SERVER_URL} for agents registry...")
    
    # Use httpx for initial discovery of paths
    discovery_list= []
    async with httpx.AsyncClient() as client:
        try:
            resp = await client.get(f"{SERVER_URL}/")
            resp.raise_for_status()
            data = resp.json()
            discovery_list = data.get('agents', [])
        except Exception as e:
            logger.error(f"Failed to discover agents: {e}")
            logger.info("Make sure the Agent Server is running (src/agent_server/main.py)")
            return

    if not discovery_list:
        logger.error("[Error] No agents found on server.")
        return
        
    logger.info(f"Found {len(discovery_list)} agents in registry.")

    # 1.5 ENRICHMENT: Fetch full Agent Cards using A2ACardResolver (SDK standard)
    logger.info(f"[1.5] Fetching full Agent Cards using SDK...")
    enriched_agents = []
    
    # We will also map 'path' to the 'AgentCard' object to use it later for invocation
    path_to_card_map = {}

    async with httpx.AsyncClient() as httpx_client:
        for agent_entry in discovery_list:
            agent_path = agent_entry['path']
            # Construct base URL for this specific agent (e.g. http://localhost:9999/research)
            agent_base_url = f"{SERVER_URL}{agent_path}"
            
            # Using SDK A2ACardResolver
            resolver = A2ACardResolver(
                httpx_client=httpx_client,
                base_url=agent_base_url,
            )
            
            try:
                # Fetches from default public path (.well-known/a2a/agent-card)
                card = await resolver.get_agent_card()
                
                # Store for LLM context
                ag_info = {
                    "path": agent_path,
                    "discovery_description": agent_entry['description'],
                    "full_card": card.model_dump(mode='json', exclude_none=True)
                }
                enriched_agents.append(ag_info)
                path_to_card_map[agent_path] = card
                
            except Exception as e:
                logger.warning(f"Failed to fetch card for {agent_path}: {e}")

    # 2. DECISION: Use LLM to pick the right agent.
    agents_context = json.dumps(enriched_agents, indent=2, ensure_ascii=False)
    
    system_prompt = f"""
    You are an intelligent Orchestrator. 
    Your goal is to route the user's message to the correct Agent based on their detailed capabilities (Agent Card).
    
    Available Agents:
    {agents_context}
    
    Return a JSON object with:
    {{
        "chosen_path": "<path_of_agent>",
        "reason": "<short_reason>"
    }}
    If no agent fits, set "chosen_path": null.
    """

    api_key = os.getenv("OPENAI_API_KEY")
    choice = None
    
    if api_key and AsyncOpenAI:
        logger.info("[2] Decision: asking LLM...")
        try:
            client_ai = AsyncOpenAI(api_key=api_key)
            completion = await client_ai.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message}
                ],
                response_format={"type": "json_object"}
            )
            choice = json.loads(completion.choices[0].message.content or "{}")
        except Exception as e:
            logger.error(f"LLM call failed: {e}")
    else: 
        logger.info("[2] Decision: LLM info not found. Using simple fallback.")
        # Fallback simulation
        msg_enc = user_message.lower()
        if any(w in msg_enc for w in ["defin", "significado", "dicion", "traduzi", "palavra", "correction", "correção", "gramatica"]):
            choice = {"chosen_path": "/dict", "reason": "Detected dictionary keywords"}
        else:
            choice = {"chosen_path": "/research", "reason": "Defaulting to research agent"}

    if not choice or not choice.get('chosen_path'):
        logger.warning("[Orchestrator] Could not determine a suitable agent.")
        return

    target_path = choice['chosen_path']
    selected_card = path_to_card_map.get(target_path)
    
    if not selected_card:
        logger.error(f"[Error] Selected path {target_path} but failed to resolve its card earlier.")
        return

    logger.info(f"    Selected Agent: {target_path} (Reason: {choice.get('reason')})")

    # 3. INVOCATION: Call the selected agent using A2AClient (Legacy wrapper per user request)
    logger.info(f"[3] Invocation: Using A2AClient to interact with {selected_card.name}...")
    
    try:
        # Construct absolute URL
        target_base_url = f"{SERVER_URL}{target_path}"
        
        # Patch the card URL to be absolute
        selected_card.url = target_base_url
        
        async with httpx.AsyncClient(timeout=60.0, follow_redirects=True) as httpx_client:

            client = A2AClient(
                httpx_client=httpx_client, 
                agent_card=selected_card,
                url=target_base_url
            )
            
            send_message_payload = {
                'message': {
                    'role': 'user',
                    'parts': [
                        {'kind': 'text', 'text': user_message}
                    ],
                    'messageId': uuid4().hex,
                }
            }
            
            # Create Request
            request = SendMessageRequest(
                id=str(uuid4()), 
                params=MessageSendParams(**send_message_payload)
            )

            logger.info("    Sending message (non-streaming)...")
            
            # Use send_message (non-streaming)
            response = await client.send_message(request)
            
            # response is SendMessageResponse
            # response.root is SendMessageSuccessResponse
            # response.root.result is Message (or Task, but usually Message for sync/buffered)
            
            if hasattr(response, 'root'):
                result = getattr(response.root, 'result', None)
                
                # Handling if legacy wrapper returns Message directly or nested
                if isinstance(result, Message) or (result is not None and hasattr(result, 'parts')):
                     for part in result.parts:
                         # Part might be wrapped in RootModel or direct
                         content = getattr(part, 'root', part)
                         if getattr(content, 'kind', None) == 'text':
                             logger.info(f"\n>>> Agent Response: {getattr(content, 'text', '')}")
                else: 
                     logger.info(f"\n>>> Agent Response: {result}")
            else:
                 logger.info(f"\n>>> Response (Unexpected format): {response}")
                    
    except Exception as e:
        logger.error(f"Invocation failed: {e}", exc_info=True)

if __name__ == "__main__":
    if len(sys.argv) > 1:
        message = " ".join(sys.argv[1:])
    else:
        message = input("Enter your message: ")
    
    asyncio.run(orchestrate(message))
