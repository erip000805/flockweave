import json
import threading
import unittest
from graphlib import CycleError
from http.server import BaseHTTPRequestHandler, HTTPServer

from flockweave import Agent, local_chat, run


def echo(goal, inputs):
    return goal


class WorkflowTests(unittest.TestCase):
    def test_parallel_join_and_order(self):
        gate = threading.Barrier(2, timeout=5)

        def branch(goal, inputs):
            gate.wait()
            return goal.upper()

        agents = [Agent("end", lambda g, d: "-".join(d.values()), ("a", "b")),
                  Agent("a", branch), Agent("b", branch)]
        results = run("go", agents, workers=2)
        self.assertEqual(list(results), ["end", "a", "b"])
        self.assertEqual(results["end"].text, "GO-GO")

    def test_retry(self):
        events = []

        def flaky(goal, inputs):
            events.append(goal)
            if len(events) == 1:
                raise TimeoutError()
            return goal

        item = run("done", [Agent("a", flaky, retries=1)])["a"]
        self.assertEqual((item.text, item.attempts), ("done", 2))

    def test_failed_branch_does_not_stop_others(self):
        def fail(goal, inputs):
            raise ValueError("internal detail")

        results = run("ok", [Agent("a", fail, retries=2), Agent("b", echo, ("a",)),
                             Agent("c", echo, ("b",)), Agent("d", echo)], workers=1)
        self.assertEqual(results["a"].attempts, 3)
        self.assertEqual(results["a"].error, "ValueError")
        self.assertEqual(results["b"].status, "skipped")
        self.assertEqual(results["c"].attempts, 0)
        self.assertEqual(results["d"].text, "ok")

    def test_direct_inputs_only(self):
        def verify(goal, inputs):
            with self.assertRaises(TypeError):
                inputs["b"] = "edit"
            return ",".join(inputs)

        report = run("", [Agent("a", echo), Agent("b", echo, ("a",)),
                          Agent("c", verify, ("b",))])
        self.assertEqual(report["c"].text, "b")

    def test_cycle_before_work(self):
        calls = []
        with self.assertRaises(CycleError):
            run("", [Agent("free", lambda g, d: calls.append(g)),
                     Agent("a", echo, ("b",)), Agent("b", echo, ("a",))])
        self.assertFalse(calls)

    def test_missing(self):
        with self.assertRaises(ValueError):
            run("", [Agent("a", echo, ("missing",))])

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            run("", [Agent("a", echo)] * 2)

    def test_bad_options(self):
        with self.assertRaises(ValueError):
            Agent("a", echo, retries=-1)
        with self.assertRaises(TypeError):
            Agent("a", echo, "other")
        with self.assertRaises(ValueError):
            run("", [Agent("a", echo)], workers=0)
        with self.assertRaises(ValueError):
            local_chat("model", "writer", port=0)

    def test_output_contract(self):
        self.assertEqual(run("", [Agent("a", lambda g, d: None)])["a"].error, "TypeError")

    def test_local_protocol(self):
        received = []

        class Stub(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                received.append((self.path, data))
                self.send_response(200 if data["model"] == "demo" else 404)
                self.end_headers()
                self.wfile.write(b'{"choices":[{"message":{"content":"hello"}}]}')

        with HTTPServer(("127.0.0.1", 0), Stub) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                chat = local_chat("demo", "edit", port=server.server_port, timeout=3)
                self.assertEqual(chat("go", {"a": "draft"}), "hello")
                with self.assertRaises(RuntimeError):
                    local_chat("missing", "edit", port=server.server_port, timeout=3)("", {})
            finally:
                server.shutdown()
                thread.join()
        path, data = received[0]
        self.assertEqual(path, "/v1/chat/completions")
        self.assertEqual(data["messages"][0]["content"], "edit")
        self.assertEqual(json.loads(data["messages"][1]["content"])["inputs"], {"a": "draft"})
