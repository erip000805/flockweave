"""Small, local-first orchestration for synchronous Python agents."""

from collections.abc import Callable, Mapping
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from graphlib import TopologicalSorter
from http.client import HTTPConnection
import json
from time import monotonic
from types import MappingProxyType
from typing import Literal

Handler = Callable[[str, Mapping[str, str]], str]


@dataclass(frozen=True)
class Agent:
    name: str
    run: Handler
    needs: tuple[str, ...] = ()
    retries: int = 0

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Expected a nonempty agent name")
        if not callable(self.run):
            raise TypeError("Agent.run must be callable")
        if isinstance(self.needs, str):
            raise TypeError("Use a sequence of names, e.g. ('draft',)")
        object.__setattr__(self, "needs", tuple(self.needs))
        if type(self.retries) is not int or self.retries < 0:
            raise ValueError("Expected a nonnegative retry count")


@dataclass(frozen=True)
class Result:
    status: Literal["ok", "failed", "skipped"]
    text: str = ""
    attempts: int = 0
    seconds: float = 0.0
    error: str = ""


def _execute(agent, goal, inputs):
    start = monotonic()
    for attempt in range(1, agent.retries + 2):
        try:
            output = agent.run(goal, inputs)
            if not isinstance(output, str):
                raise TypeError("Expected a string result")
            return Result("ok", output, attempt, monotonic() - start)
        except Exception as exc:
            if attempt > agent.retries:
                return Result("failed", attempts=attempt, seconds=monotonic() - start,
                              error=type(exc).__name__)


def run(goal: str, agents: list[Agent], *, workers: int = 4) -> dict[str, Result]:
    """Check the whole graph before starting. Return results in declaration order."""
    if not isinstance(goal, str):
        raise TypeError("Expected a string goal")
    if type(workers) is not int or workers < 1:
        raise ValueError("Expected a positive worker count")
    nodes = {agent.name: agent for agent in agents}
    if not nodes or len(nodes) != len(agents):
        raise ValueError("Supply at least one agent and unique names")
    graph = TopologicalSorter()
    for agent in nodes.values():
        for parent in agent.needs:
            if parent not in nodes:
                raise ValueError(f"{agent.name} needs unknown agent {parent}")
        graph.add(agent.name, *agent.needs)
    graph.prepare()
    results = {}
    pending = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while graph.is_active():
            for name in graph.get_ready():
                agent = nodes[name]
                blocked = [p for p in agent.needs if results[p].status != "ok"]
                if blocked:
                    results[name] = Result("skipped", error="Blocked by " + ", ".join(blocked))
                    graph.done(name)
                    continue
                inputs = MappingProxyType({p: results[p].text for p in agent.needs})
                pending[pool.submit(_execute, agent, goal, inputs)] = name
            if pending:
                finished, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in finished:
                    name = pending.pop(future)
                    results[name] = future.result()
                    graph.done(name)
    return {name: results[name] for name in nodes}


def local_chat(model: str, role: str, *, port: int = 1234, timeout: float = 120) -> Handler:
    """Build a handler for a local chat-completions server on IPv4 loopback."""
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("Invalid port")
    if not model.strip() or not role.strip() or timeout <= 0:
        raise ValueError("Supply a model, a role and a positive timeout")

    def chat(goal, inputs):
        messages = [
            {"role": "system", "content": role},
            {"role": "user", "content": json.dumps({"goal": goal, "inputs": dict(inputs)})},
        ]
        body = json.dumps({"model": model, "messages": messages, "stream": False})
        connection = HTTPConnection("127.0.0.1", port, timeout=timeout)
        try:
            connection.request("POST", "/v1/chat/completions", body,
                               {"Content-Type": "application/json"})
            response = connection.getresponse()
            if response.status != 200:
                raise RuntimeError(f"Local model returned HTTP {response.status}")
            return json.load(response)["choices"][0]["message"]["content"]
        finally:
            connection.close()

    return chat
