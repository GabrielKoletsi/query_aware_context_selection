"""qkvsel.demo without a GPU or vLLM: a fake OpenAI-compatible reader (streams the words of a fixed answer, records
the system message it got, serves vLLM-style /metrics), the selector proxy in front of it with BM25, and grid
against both (plain output, then one rich render).

    python tests/demo_tiny.py
"""
import json
import os
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from qkvsel import demo

SEEN = []
RESETS = []
ASKED = []


class Reader(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, *a):
        pass

    def do_GET(self):
        txt = (b'{"data": [{"id": "fake"}]}' if self.path == "/v1/models" else
               b'vllm:num_requests_running{model_name="fake"} 2.0\nvllm:num_requests_waiting{model_name="fake"} 1.0\n')
        self.send_response(200)
        self.end_headers()
        self.wfile.write(txt)

    def do_POST(self):
        if self.path == "/reset_prefix_cache":
            RESETS.append(1)
            self.send_response(200)
            self.end_headers()
            return
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append(body["messages"][0]["content"])
        ASKED.append(body["messages"][-1]["content"])
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for w in ["The", " answer", " is", " Target7."]:
            self.wfile.write(f"data: {json.dumps({'choices': [{'delta': {'content': w}}]})}\n\n".encode())
            self.wfile.flush()
            time.sleep(0.01)
        self.wfile.write(b"data: [DONE]\n\n")


def main():
    up = demo.Server(("127.0.0.1", 0), Reader)
    threading.Thread(target=up.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{up.server_port}"
    filler = " ".join(f"Line {i}: the weather was mild and nothing happened." for i in range(300))
    docs = [f"Session 1 (2023/05/20 (Sat) 02:21):\nUser: {filler}\n\nSession 2 (2023/05/21 (Sun) 10:00):\nUser: my code word for chat {k} is "
            f"Target{k}. The code word for chat {k} is Target{k}. {filler}\n" for k in range(6)]  # LongMemEval-like
    q = "What is the code word?"
    tmp = os.environ.get("TMPDIR", "/tmp")
    # 1. straight to the reader: the reader gets each whole document
    s = demo.main(["grid", "--url", base, "--doc", "/dev/null", "--n", "1", "--plain", "--max_tokens", "8"])
    assert s["done"] == 1 and s["output_tokens"] == 4, s
    # 2. through the proxy: the reader gets only the selection, the stream carries the selection comment
    srv = demo.main(["proxy", "--upstream", base, "--scorer", "bm=bm25", "--device", "cpu", "--port", "0",
                     "--budget", "64", "--cp", "0.9", "--max_batch", "4", "--wait_ms", "200", "--ready"])
    purl = f"http://127.0.0.1:{srv.server_port}"
    doc_dir = os.path.join(tmp, "demo_tiny")
    os.makedirs(doc_dir, exist_ok=True)
    rows = []
    for k, d in enumerate(docs):
        a = d.index(f"The code word for chat {k}")
        rows.append({"id": f"x{k}", "task": "lme_x", "context": d, "query": f"Question: {q}",
                     "question": f"Code word {k}?", "answer_full": f"Target{k}", "evidence": [[a, a + 30]]})
    path = os.path.join(doc_dir, "chats.jsonl")
    with open(path, "w") as f:
        f.write("".join(json.dumps(r) + "\n" for r in rows))
    SEEN.clear()
    out = os.path.join(doc_dir, "grid.json")
    s = demo.main(["grid", "--url", purl, "--data", path, "--n", "6", "--every", "0", "--plain", "--out", out])
    assert s["done"] == 6 and "select_s_median" in s and s["ttft_s_median"] >= s["select_s_median"], s
    assert len(SEEN) == 6 and all(len(x) < len(docs[0]) / 5 for x in SEEN), [len(x) for x in SEEN]
    for k in range(6):  # BM25 keeps each chat's own code-word sentence
        assert any(f"Target{k}." in x for x in SEEN), k
    chats = json.load(open(out))["chats"]
    assert all(c["state"] == "done" and c["tokens"] == 4 for c in chats)
    # 6 requests at once, batches of up to 4 within 200 ms: two batches
    assert demo.reader_metrics(purl) == (2.0, 1.0)  # /metrics relayed from the reader
    s = demo.main(["grid", "--url", base, "--data", path, "--n", "3", "--followups", "Any pets?", "Any trips?",
                   "--every", "0", "--plain", "--out", out])  # 3 users x 3 questions, in rounds
    qs = [c["question"] for c in json.load(open(out))["chats"]]
    s2 = demo.main(["grid", "--url", base, "--doc", "/dev/null", "--n", "5", "--every", "0.02", "--poisson", "--plain"])
    assert s2["done"] == 5 and s2["poisson"] and "ttft_s_p90" in s2, s2
    assert s["done"] == 9 and qs[3:] == ["Any pets?"] * 3 + ["Any trips?"] * 3, (s, qs)
    # ask: typed questions (Enter alone = the history's own question, /sel, /next, /q); both sides answer, the proxy's
    # side reads only the selection
    import contextlib
    import io
    SEEN.clear()
    RESETS.clear()
    sys.stdin = io.StringIO("\n/sel\nAny pets?\n/next\n\n/q\n")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        demo.main(["ask", "--full", base, "--sel", purl, "--sel_reader", base, "--data", path, "--skip", "2"])
    sys.stdin = sys.__stdin__
    txt = buf.getvalue()
    # each history read once by the full side on loading (2), then 3 questions x 2 sides; caches kept
    assert len(SEEN) == 8 and not RESETS, (len(SEEN), len(RESETS))
    full_docs = [x for x in SEEN if len(x) == len(docs[0])]
    assert len(full_docs) == 5 and SEEN[0] == docs[2] and docs[3] in full_docs, [len(x) for x in SEEN]
    assert "history cached" in txt, txt[:2000]
    SEEN.clear()
    sys.stdin = io.StringIO("Any pets?\n")  # --cold --no_warm: no warm-up read, both caches emptied per question
    with contextlib.redirect_stdout(io.StringIO()):
        demo.main(["ask", "--full", base, "--sel", purl, "--sel_reader", base, "--data", path, "--cold", "--no_warm"])
    sys.stdin = sys.__stdin__
    assert len(SEEN) == 2 and len(RESETS) == 2, (len(SEEN), len(RESETS))
    assert "Target2." in txt and "selected" in txt and "Target7." in txt, txt[-2000:]  # /sel printed the selection
    # mix: a base history of many small sessions takes the evidence sessions of other samples in place of some of
    # its own; the same length, every question the dataset's; ask lists them and asks one by number
    import random

    def lme(i, n_sess, fact):
        ctx, ev = "Intro.\n\n", []
        for j in range(n_sess):
            ctx += f"Session {j + 1} (2023/05/{j + 1:02d} (Mon) 10:00):\n"
            line = f"User: {fact}" if j == 1 and fact else f"User: chat {i}-{j} " + "about nothing much. " * 20
            if j == 1 and fact:
                ev.append([len(ctx), len(ctx) + len(line)])
            ctx += line + "\nAssistant: ok.\n\n"
        return {"id": f"m{i}", "task": "lme_ssu", "context": ctx, "query": f"Question: q{i}",
                "question": ["What is my cat called?", "Which car do I drive?", "Where do I work?",
                             "Where was my last trip?", "Which book am I reading?"][i],
                "answer_full": f"F{i}", "evidence": ev}
    base_s = lme(0, 30, "My cat is F0.")
    others = [lme(i, 3, f"My thing {i} is F{i}.") for i in range(1, 5)]
    pool = [{"id": s["id"], "task": s["task"], "question": s["question"], "answer": s["answer_full"],
             "blocks": demo.evidence_blocks(s)} for s in others]
    m = demo.mix_history(base_s, pool, 3, random.Random(0))
    assert len(m["questions"]) == 4 and m["questions"][0]["answer"] == "F0", m["questions"]
    dup = dict(pool[0], id="dup", question="What is my cat named?", answer="X")  # close to the base's: skipped
    assert "X" not in [q["answer"] for q in demo.mix_history(base_s, [dup], 3, random.Random(0))["questions"]]
    for q in m["questions"]:
        assert f"is {q['answer']}." in m["context"], q  # each question's evidence is in the mixed history
    assert len(m["context"]) <= len(base_s["context"]) + 200, (len(m["context"]), len(base_s["context"]))
    nums = [int(x) for x in re.findall(r"^Session (\d+) ", m["context"], re.M)]
    assert nums == list(range(1, len(nums) + 1)), nums  # renumbered, in date order
    mpath = os.path.join(doc_dir, "mix.jsonl")
    with open(mpath, "w") as f:
        f.write(json.dumps(m) + "\n")
    ASKED.clear()
    sys.stdin = io.StringIO("3\n9\n/q\n")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        demo.main(["ask", "--full", base, "--sel", purl, "--data", mpath, "--no_warm"])
    sys.stdin = sys.__stdin__
    assert ASKED == [m["questions"][2]["question"]] * 2, ASKED  # "3" asks question 3 on both sides; 9 is refused
    assert "dataset answer: " + m["questions"][2]["answer"] in buf.getvalue() and "1 to 4" in buf.getvalue()
    try:
        import rich  # noqa: F401
    except ImportError:
        print("rich not installed: render not checked")
    else:
        from rich.console import Console
        c = demo.Chat(0, "d", "q?", 0)
        c.sent, c.first, c.state, c.text, c.tokens = time.time() - 2, time.time() - 1, "generating", "hello", 5
        con = Console(record=True, width=120)
        con.print(demo.render([c, demo.Chat(1, "d", "q2?", 1)], "test", (2.0, 1.0), time.time() - 3, 3))
        txt = con.export_text()
        assert "generating" in txt and "running 2" in txt and "queued" in txt, txt
    srv.shutdown()
    up.shutdown()
    print("demo_tiny OK")


if __name__ == "__main__":
    sys.exit(main())
