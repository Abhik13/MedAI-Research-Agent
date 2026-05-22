import logging
from agent.loop import DeepResearchAgent

logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")

def main():
    print("=== TESTING E2E AGENT LOOP ===")
    
    # We use a known conflicting query to test the conflict detector and gate
    query = "What is the recommended daily sodium intake? Compare WHO guidelines vs the AHA (American Heart Association)."
    
    agent = DeepResearchAgent()
    
    for update in agent.run(query):
        if isinstance(update, str):
            # These are the streaming UI updates
            print(f"> {update}")
        else:
            # This is the final AgentState dataclass
            print("\n" + "="*50)
            print("RESEARCH COMPLETE")
            print("="*50)
            print(f"Total Iterations: {update.iterations}")
            print(f"Queries Issued: {len(update.queries_issued)}")
            print(f"URLs Opened: {len(update.urls_opened)}")
            print(f"Conflict Note: {update.conflict_note}")
            print("\nFINAL ANSWER:")
            print(update.final_answer)

if __name__ == "__main__":
    main()