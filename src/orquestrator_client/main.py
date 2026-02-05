import asyncio
import httpx
import json
import os
import sys
import uuid
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Try to import OpenAI (assuming it's installed in the env)
try:
    from openai import AsyncOpenAI
except ImportError:
    AsyncOpenAI = None

SERVER_URL = "http://localhost:9999"

async def orchestrate(user_message: str):
    """
    Orchestration logic: Discovery -> Decision (LLM) -> Execution.
    """
    print(f"\n--- [Orchestrator Client] ---")
    print(f"User Input: '{user_message}'")
    
    # 1. DISCOVERY: Find out what agents are available on the server.
    # The client doesn't know their names beforehand.
    print(f"[1] Discovery: Querying {SERVER_URL} for agents...")
    async with httpx.AsyncClient() as client:
        try:
            resp = await client.get(f"{SERVER_URL}/")
            resp.raise_for_status()
            data = resp.json()
            agents = data.get('agents', [])
        except Exception as e:
            print(f"[Error] Failed to discover agents: {e}")
            print("Make sure the Agent Server is running (src/agent_server/main.py)")
            return

    if not agents:
        print("[Error] No agents found on server.")
        return
        
    print(f"    Found {len(agents)} agents: {[a['id'] for a in agents]}")

    # 1.5 ENRICHMENT: Fetch full Agent Cards
    print(f"[1.5] Fetching full Agent Cards for detailed context...")
    enriched_agents = []
    async with httpx.AsyncClient() as client:
        for agent in agents:
            # Basic info from discovery
            ag_info = {
                "path": agent['path'], 
                "discovery_description": agent['description']
            }
            
            # Fetch full card content
            card_url = agent.get('card_url')
            if card_url:
                try:
                    resp = await client.get(card_url, timeout=5.0)
                    if resp.status_code == 200:
                        ag_info['full_card'] = resp.json()
                    else:
                        print(f"    [Warn] Failed to fetch card from {card_url} ({resp.status_code})")
                except Exception as e:
                    print(f"    [Warn] Error fetching card from {card_url}: {e}")
            
            enriched_agents.append(ag_info)

    # 2. DECISION: Use LLM to pick the right agent.
    # We construct a context with the agent descriptions.
    agents_context = json.dumps(enriched_agents, indent=2, ensure_ascii=False)
    print("contexto dos agentes:")
    print(agents_context)
    
    system_prompt = f"""
    You are an intelligent Orchestrator. 
    Your goal is to route the user's message to the correct Agent based on their capabilities.
    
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
        print("[2] Decision: asking LLM...")
        try:
            client_ai = AsyncOpenAI(api_key=api_key)
            completion = await client_ai.chat.completions.create(
                model="gpt-4.1",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message}
                ],
                response_format={"type": "json_object"}
            )
            choice = json.loads(completion.choices[0].message.content or "{}")
        except Exception as e:
            print(f"[Warning] LLM call failed: {e}")
    else: 
        if not api_key:
            print("[2] Decision: OPENAI_API_KEY not found. Using simulation logic.")
        else:
            print("[2] Decision: OpenAI library not found. Using simulation logic.")
            
        # Simulation Logic (Keyword matching)
        msg_enc = user_message.lower()
        if any(w in msg_enc for w in ["defin", "significado", "dicion", "traduzi", "palavra"]):
            choice = {"chosen_path": "/dict", "reason": "Detected dictionary keywords"}
        else:
            # Default to research for everything else
            choice = {"chosen_path": "/research", "reason": "Defaulting to research agent"}

    if not choice or not choice.get('chosen_path'):
        print("[Orchestrator] Could not determine a suitable agent.")
        return

    target_path = choice['chosen_path']
    print(f"    Selected Agent: {target_path} (Reason: {choice.get('reason')})")

    # 3. INVOCATION: Call the selected agent.
    # We use a standard A2A-like JSON-RPC payload.
    target_url = f"{SERVER_URL}{target_path}"
    # Ensure trailing slash for the RPC endpoint if necessary, usually Starlette mount handles it 
    # but requests often need exact match.
    if not target_url.endswith('/'):
        target_url += '/'
        
    payload = {
        "jsonrpc": "2.0",
        "method": "message/send", # method name for message sending
        "params": {
            "message": {
                "message_id": str(uuid.uuid4()),
                "role": "user",
                "parts": [
                    {
                        "kind": "text",
                        "text": user_message
                    }
                ]
            }
        },
        "id": "req-1"
    }

    print(f"[3] Invocation: POST {target_url}")
    async with httpx.AsyncClient() as client:
        try:
            # High timeout for research/LLM agents
            resp = await client.post(target_url, json=payload, timeout=60.0)
            
            if resp.status_code == 200:
                result = resp.json()
                print("\n>>> Agent Response <<<")
                
                # Check for standard error
                if 'error' in result:
                    print(f"Agent Error: {result['error']}")
                elif 'result' in result:
                     print(result['result']) # Might be an event list
                else:
                    print(result)
            else:
                print(f"[Error] Agent returned {resp.status_code}")
                print(resp.text)
                
        except Exception as e:
            print(f"[Error] Request failed: {e}")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        # Allow running with arguments: python main.py "my query"
        message = " ".join(sys.argv[1:])
    else:
        message = input("Enter your message: ")
    
    asyncio.run(orchestrate(message))
