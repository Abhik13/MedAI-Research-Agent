from agent.llm_client import call_llm
import config

result = call_llm("Say hello in one word.", config.LLM_FAST)
print(result)