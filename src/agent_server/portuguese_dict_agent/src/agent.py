from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
import os
import logging
from dotenv import load_dotenv

# Load env if not already loaded
load_dotenv()

logger = logging.getLogger(__name__)

class PortugueseLangChainAgent:
    def __init__(self):
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            # Fallback or error, but for this agent we typically need the key
            logger.warning("Warning: OPENAI_API_KEY not found for PortugueseLangChainAgent")
            
        self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", "Você é um especialista em língua portuguesa, atuando como um dicionário inteligente e corretor gramatical. "
                       "Forneça definições, correções, sinônimos e explicações claras e concisas. "
                       "Se o usuário pedir uma correção, explique o erro e a forma correta."),
            ("user", "{input}")
        ])
        
        self.chain = self.prompt | self.llm | StrOutputParser()

    async def arun(self, input_text: str) -> str:
        try:
            return await self.chain.ainvoke({"input": input_text})
        except Exception as e:
            return f"Erro ao processar com a IA: {str(e)}"
