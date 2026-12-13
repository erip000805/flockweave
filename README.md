# Flockweave

Run several AI agents on one machine with a small Python dependency graph.
Two agents can work independently while a third waits for both outputs.
Use ordinary functions, a local language model, or a mix of the two.

**Python 3.10+ · MIT · No runtime dependencies**

## Try it offline

Download the repository and run these commands from its root.

```sh
python demo.py
python -m unittest -v
```

The demo uses fixed responses so you can inspect the handoff without downloading
a model. The guide suggests an activity, the planner adds a practical tip, and
the editor combines them into an invitation.

```text
Join our Saturday stargazing workshop!
Sketch the moon through binoculars. Bring a red flashlight and a pencil.
```

## Use a local model

Start a local chat-completions server such as LM Studio, load a model,
and replace MODEL_ID with the identifier shown by the server.

```sh
python demo.py --model MODEL_ID --port 1234 --workers 1
```

One worker keeps requests sequential on smaller machines. Use two if your
server supports concurrent requests. The included adapter sends each role,
goal and direct inputs to 127.0.0.1 at /v1/chat/completions. It does not
follow redirects. Use a locally hosted model for offline operation.
The model server controls its own logging and processing.

## Build a workflow

Run from the checkout or install the module with `python -m pip install .`.

```python
from flockweave import Agent, local_chat, run

model = "MODEL_ID"
agents = [
    Agent("outline", local_chat(model, "Outline a five-minute talk.")),
    Agent("questions", local_chat(model, "Suggest two audience questions.")),
    Agent("speaker", local_chat(model, "Use both inputs to write a talk."),
          needs=("outline", "questions")),
    Agent("count", lambda goal, inputs: str(len(inputs["speaker"].split())),
          needs=("speaker",)),
]
report = run("How bees navigate", agents, workers=2)
for name, result in report.items():
    print(name, result.status, result.text, result.error)
```

### Execution rules

- Each handler takes a goal string and a read-only mapping of direct upstream
  outputs. It returns a string. The full graph is validated before work starts.
- Independent handlers run in a thread pool. Results keep declaration order.
  Shared handlers must support concurrent calls when using multiple workers.
- A handler that raises an exception fails its branch. Downstream agents are
  skipped while unrelated branches continue. Inspect each result's status,
  attempts, seconds and error. Errors record the exception type or blockers.
- Set `retries=1` on an agent to allow one immediate retry. Only retry work
  that is safe to repeat. Set timeouts inside custom handlers. Running threads
  cannot be forcibly stopped. The local adapter defaults to a 120-second socket timeout.
- Runs are in memory. There is no persistent history or background service.

## Contributing

Open an issue with a minimal example, expected output and Python version.
For a pull request, include a regression test that runs without a model.
Run `python -m unittest -v` before submitting.
