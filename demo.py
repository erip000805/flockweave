"""Compare an offline workflow with a local model using the same task graph."""

import argparse
from flockweave import Agent, local_chat, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="Exact model ID on your local server")
    parser.add_argument("--port", type=int, default=1234)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    def handler(role, offline):
        return local_chat(args.model, role, port=args.port) if args.model else offline

    agents = [
        Agent("guide", handler("Suggest one hands-on activity for the goal.",
                               lambda goal, data: "Sketch the moon through binoculars.")),
        Agent("planner", handler("Give one practical tip for the goal.",
                                 lambda goal, data: "Bring a red flashlight and a pencil.")),
        Agent("editor", handler("Write a short invitation using both inputs.",
                                lambda goal, data: f"{goal}\n{data['guide']} {data['planner']}"),
              needs=("guide", "planner")),
    ]
    report = run("Join our Saturday stargazing workshop!", agents, workers=args.workers)
    for name, result in report.items():
        print(f"{name}: {result.status} ({result.seconds:.2f}s) {result.error}")
    if report["editor"].status != "ok":
        raise SystemExit("Check the local server, port and model ID.")
    print(report["editor"].text)


if __name__ == "__main__":
    main()
