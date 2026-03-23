"""Run evaluation comparing multi-agent vs single-agent. Usage: python -m evaluation.run_eval"""
import asyncio
import json
import time
from datetime import datetime
from deepeval import evaluate
from evaluation.tasks import EVAL_TASKS
from evaluation.metrics import create_test_case, get_metrics
from src.multi_agent.graph import build_graph
from src.multi_agent.state import default_state
from src.single_agent.agent import create_single_agent


async def run_multi_agent(topic: str) -> dict:
    graph = build_graph()
    state = default_state(topic)
    start = time.time()
    result = await graph.ainvoke(state)
    elapsed = time.time() - start
    sources = [s.url for s in result.get("sources", [])]
    return {"report": result.get("final_report", ""), "sources": sources, "latency": elapsed}


async def run_single_agent(topic: str) -> dict:
    agent = create_single_agent()
    start = time.time()
    result = await agent.ainvoke(
        {"messages": [{"role": "user", "content": f"Research this topic and write a report: {topic}"}]}
    )
    elapsed = time.time() - start
    report = result["messages"][-1].content if result.get("messages") else ""
    return {"report": report, "sources": [], "latency": elapsed}


async def main():
    results = []
    for task in EVAL_TASKS:
        print(f"\n{'='*60}\nTask: {task['id']} ({task['complexity']})\nTopic: {task['topic']}\n{'='*60}")

        print("\nRunning multi-agent...")
        multi = await run_multi_agent(task["topic"])

        print("Running single-agent...")
        single = await run_single_agent(task["topic"])

        multi_metrics = get_metrics()
        single_metrics = get_metrics()
        multi_case = create_test_case(task["topic"], multi["report"], multi["sources"])
        single_case = create_test_case(task["topic"], single["report"], single["sources"])

        evaluate(test_cases=[multi_case], metrics=multi_metrics)
        evaluate(test_cases=[single_case], metrics=single_metrics)

        results.append({
            "task": task,
            "multi_agent": {"latency": multi["latency"], "source_count": len(multi["sources"]), "metrics": {m.name: m.score for m in multi_metrics}},
            "single_agent": {"latency": single["latency"], "source_count": len(single["sources"]), "metrics": {m.name: m.score for m in single_metrics}},
        })

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = f"evaluation/results_{timestamp}.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    asyncio.run(main())
