"""Live demo of design B: the same reader served normally and behind the selector, side by side.

    # the reader, twice (vLLM's OpenAI-compatible server; prefix caching on, as a normal deployment has it)
    vllm serve Qwen/Qwen3.5-4B --port 8000 --max-model-len 140000 --enable-prefix-caching
    # the selector in front of the second one (project venv, its own GPU): an OpenAI-compatible endpoint that
    # replaces the system message (the document) by the selected sentences for the user's last question
    python -m qkvsel.demo proxy --upstream http://<node>:8000 --scorer rrevb2=enc:results/encoders/rrevb2 --port 8100
    # a terminal per side: N chats, each with its own long document, arriving every --every seconds
    python -m qkvsel.demo grid --url http://<node>:8000 --data 'data/lme/lme_ms_131072.jsonl' --n 32 --every 1
    python -m qkvsel.demo grid --url http://<node>:8100 --data 'data/lme/lme_ms_131072.jsonl' --n 32 --every 1
    # one chat over a book: --doc book.txt --question "..." (--n 1)

proxy: requests are queued, and whatever arrives within --wait_ms of the first is selected as one batch
(serve.select_batch: the oracle's selection, one tokenizer call per batch, shared encoder forward passes), up to
--max_batch. The reply is the upstream's, relayed as it streams; a streamed reply first carries an SSE comment
(": qkvsel selected <k> of <n> tokens in <s>s, batch <b>"), which OpenAI clients ignore and grid shows. The selector
GPU never sees the reader and the reader never sees the full document.

grid: every chat is one streamed /v1/chat/completions request (system = its document, user = its question). Each
tile shows its state (queued: not sent yet; waiting: sent, nothing back; selected: the proxy's selection arrived,
the reader is prefilling or queued; generating; done), time to first token, tokens/s and the answer's last lines.
The header shows the reader's own running / waiting request counts from its /metrics (--metrics, default the
reader at --url, or the proxy's upstream), the total token rate, and the time. Give each chat its own document
(--data): with one shared document the baseline would reuse a single cached prefill for every chat, which is not
the many-users case. --out writes per-chat times as JSON; --plain prints lines instead of the live view.
"""
import argparse
import glob
import json
import queue
import re
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from qkvsel import data


# ------------------------------------------------------------------------------------------------------- proxy --
class Selector:
    """One worker thread owns the GPU; requests wait in a queue and are selected in batches."""

    def __init__(self, sc, tok, cp, budget, sink, max_batch, wait_ms):
        self.sc, self.tok, self.cp, self.budget, self.sink = sc, tok, cp, budget, sink
        self.max_batch, self.wait = max_batch, wait_ms / 1000
        self.q = queue.Queue()
        threading.Thread(target=self._loop, daemon=True).start()

    def select(self, context, question):
        done, box = threading.Event(), {}
        self.q.put(({"context": context, "query": question}, done, box))
        done.wait()
        if "error" in box:
            raise box["error"]
        return box

    def _loop(self):
        from qkvsel import cost, serve
        while True:
            group = [self.q.get()]
            t_end = time.time() + self.wait
            while len(group) < self.max_batch:
                try:
                    group.append(self.q.get(timeout=max(t_end - time.time(), 0)))
                except queue.Empty:
                    break
            t = time.time()
            try:
                sel, _ = serve.select_batch(self.sc, self.tok, [g[0] for g in group], self.cp, self.budget,
                                            self.sink)
                dt = time.time() - t
                for (s, done, box), (keep, off) in zip(group, sel):
                    box.update(text=cost.kept_text(s["context"], off, keep), kept=int(keep.sum()), n=len(off),
                               seconds=dt, batch=len(group))
                    done.set()
            except Exception as e:  # noqa: BLE001  (every waiting request gets the error, the worker lives on)
                for _, done, box in group:
                    box["error"] = e
                    done.set()


class Server(ThreadingHTTPServer):
    request_queue_size = 256  # the default listen backlog (5) refuses connections when many chats arrive at once
    daemon_threads = True


def make_handler(upstream, selector):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"  # the connection closes after each reply: a stream ends when it closes

        def log_message(self, *a):
            pass

        def _relay(self, req):  # the upstream's status and headers; the caller reads (and closes) its body
            try:
                r = urllib.request.urlopen(req, timeout=3600)
            except urllib.error.HTTPError as e:  # relay the upstream's error as it is
                r = e
            self.send_response(r.status)
            for k, v in r.headers.items():
                if k.lower() not in ("content-length", "transfer-encoding", "connection"):
                    self.send_header(k, v)
            self.end_headers()
            return r, self.wfile

        def do_GET(self):  # /v1/models, /metrics, /health: the upstream's
            r, w = self._relay(urllib.request.Request(upstream + self.path))
            with r:
                w.write(r.read())

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            info = None
            msgs = body.get("messages")
            if self.path.endswith("/chat/completions") and msgs:
                sys_i = [i for i, m in enumerate(msgs) if m.get("role") == "system"]
                user = [m for m in msgs if m.get("role") == "user"]
                if sys_i and user:
                    doc = msgs[sys_i[0]]["content"]
                    info = selector.select(doc, user[-1]["content"])
                    msgs[sys_i[0]] = {**msgs[sys_i[0]], "content": info["text"]}
            req = urllib.request.Request(upstream + self.path, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            r, w = self._relay(req)
            if info and body.get("stream"):
                w.write((f": qkvsel selected {info['kept']} of {info['n']} tokens in {info['seconds']:.2f}s, "
                         f"batch {info['batch']}\n\n").encode())
                w.write(f": qkvsel-text {json.dumps(info['text'])}\n\n".encode())  # the text the reader got (ask /sel)
                w.flush()
            with r:
                while True:
                    line = r.readline()
                    if not line:
                        break
                    w.write(line)
                    w.flush()

    return Handler


def proxy(args):
    from transformers import AutoTokenizer
    from qkvsel import model as qmodel, scorers as qscorers
    name, spec = args.scorer.split("=", 1)
    sc = qscorers.load(spec, args.device)
    tok = AutoTokenizer.from_pretrained(qmodel.MODEL_ID)
    sel = Selector(sc, tok, args.cp, args.budget, args.sink, args.max_batch, args.wait_ms)
    sel.select("warm-up. " * 50, "warm-up?")
    srv = Server(("0.0.0.0", args.port), make_handler(args.upstream.rstrip("/"), sel))
    srv.daemon_threads = True
    print(f"qkvsel proxy on :{args.port} -> {args.upstream} (selector {name}, cp {args.cp:g}, cap {args.budget}, "
          f"batches of up to {args.max_batch} within {args.wait_ms} ms)", flush=True)
    if args.ready:  # tests: serve in the background and return the server
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return srv
    srv.serve_forever()


# -------------------------------------------------------------------------------------------------------- grid --
class Chat:
    def __init__(self, i, doc, question, start):
        self.i, self.doc, self.question, self.start = i, doc, question, start
        self.state, self.text, self.tokens, self.note = "queued", "", 0, ""
        self.sent = self.first = self.selected = self.end = self.selection = None


def stream_chat(c, url, model, max_tokens, t0):
    while time.time() - t0 < c.start:
        time.sleep(0.05)
    body = {"model": model, "stream": True, "temperature": 0.0, "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},  # as every evaluation here: answer directly
            "messages": [{"role": "system", "content": c.doc}, {"role": "user", "content": c.question}]}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    c.sent, c.state = time.time(), "waiting"
    try:
        with urllib.request.urlopen(req, timeout=3600) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if line.startswith(": qkvsel-text "):
                    c.selection = json.loads(line[len(": qkvsel-text "):])
                elif line.startswith(": qkvsel"):
                    c.selected, c.state = time.time(), "selected"
                    c.note = line[2:].replace("qkvsel ", "")
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                ch = json.loads(line[5:])
                delta = (ch.get("choices") or [{}])[0].get("delta", {}).get("content")
                if delta:
                    if c.first is None:
                        c.first, c.state = time.time(), "generating"
                    c.text += delta
                    c.tokens += 1
        c.state = "done"
    except Exception as e:  # noqa: BLE001
        c.state, c.note = "error", str(e)[:80]
    c.end = time.time()


def reader_metrics(url):
    """(running, waiting) requests of a vLLM server from its Prometheus /metrics, or None."""
    try:
        with urllib.request.urlopen(url + "/metrics", timeout=2) as r:
            txt = r.read().decode()
    except Exception:  # noqa: BLE001
        return None
    get = lambda name: sum(float(m) for m in re.findall(rf"^vllm:{name}\{{[^}}]*\}} ([0-9.e+]+)", txt, re.M))  # noqa: E731
    return get("num_requests_running"), get("num_requests_waiting")


def chat_stats(c):
    out = {"chat": c.i, "state": c.state, "tokens": c.tokens, "question": c.question}
    if c.sent:
        if c.selected:
            out["select_s"] = round(c.selected - c.sent, 2)
        if c.first:
            out["ttft_s"] = round(c.first - c.sent, 2)
        if c.first and c.end and c.tokens > 1:
            out["tok_per_s"] = round((c.tokens - 1) / max(c.end - c.first, 1e-9), 1)
    return out


def render(chats, title, metrics, t0, lines):
    from rich.console import Group
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text
    now = time.time()
    gen = [c for c in chats if c.first]
    rate = sum((c.tokens - 1) / max(now - c.first, 1e-9) for c in gen if c.state == "generating")
    count = lambda s: sum(c.state == s for c in chats)  # noqa: E731
    head = Text(f"{title}   t={now - t0:5.1f}s   generating {count('generating')}   waiting {count('waiting')}"
                f"{'   selected ' + str(count('selected')) if any(c.selected for c in chats) else ''}"
                f"   done {count('done')}/{len(chats)}", style="bold")
    if metrics:
        head.append(f"   reader: running {metrics[0]:.0f}, queued {metrics[1]:.0f}", style="bold cyan")
    head.append(f"   {rate:.0f} tok/s now, {sum(c.tokens for c in gen)} tokens", style="bold")
    colour = {"queued": "grey50", "waiting": "yellow", "selected": "magenta", "generating": "green",
              "done": "blue", "error": "red"}
    cols = 1 if len(chats) == 1 else min(8, max(2, int(len(chats) ** 0.5 + 0.999)))
    grid = Table.grid(expand=True, padding=(0, 0))
    for _ in range(cols):
        grid.add_column(ratio=1)
    tiles = []
    for c in chats:
        s = chat_stats(c)
        wait = (c.first or now) - c.sent if c.sent else 0.0
        sub = (f"ttft {s['ttft_s']:.1f}s" if "ttft_s" in s else (f"{wait:.1f}s" if c.sent else ""))
        if c.first:
            sub += f"  {(c.tokens - 1) / max((c.end or now) - c.first, 1e-9):.0f} tok/s"
        body = c.text.strip().replace("\n", " ") if len(chats) > 1 else c.text
        if len(chats) > 1:
            width = 200 // cols
            body = body[-width * lines:]
        if c.note and not c.text:
            body = c.note
        tiles.append(Panel(Text(body or c.question[:120], style=None if c.text else "dim"),
                           title=f"#{c.i} {c.state}", subtitle=sub, border_style=colour[c.state],
                           height=None if len(chats) == 1 else lines + 2))
    for r in range(0, len(tiles), cols):
        row = tiles[r: r + cols]
        grid.add_row(*(row + [""] * (cols - len(row))))
    return Group(head, grid)


def grid(args):
    if args.data:
        samples = []
        for p in sorted({p for g in args.data for p in glob.glob(g)}):
            samples += data.load_samples([p])
        samples = [s for s in samples if not s.get("mcq")][args.skip: args.skip + args.n]
        from qkvsel.scorers import question_text
        pairs = [(s["context"], question_text(s)) for s in samples]
        # --followups: each user (sample) asks its own question, then each follow-up, in rounds over all users (a
        # prefix cache helps a follow-up only if that user's history is still resident when it arrives)
        pairs += [(s["context"], q) for q in args.followups for s in samples]
    else:
        doc = open(args.doc).read()
        qs = args.question or ["Summarize the document in three sentences."]
        pairs = [(doc, qs[i % len(qs)]) for i in range(args.n)]
    url = args.url.rstrip("/")
    model = args.model
    if not model:
        with urllib.request.urlopen(url + "/v1/models", timeout=30) as r:
            model = json.load(r)["data"][0]["id"]
    murl = (args.metrics or url).rstrip("/")
    if args.poisson:  # arrivals of a Poisson process with mean gap --every (seeded: both sides get the same times)
        import random
        rng, t, starts = random.Random(args.seed), 0.0, []
        for _ in pairs:
            starts.append(t)
            t += rng.expovariate(1 / args.every) if args.every > 0 else 0.0
    else:
        starts = [i * args.every for i in range(len(pairs))]
    chats = [Chat(i, d, q, st) for i, ((d, q), st) in enumerate(zip(pairs, starts))]
    t0 = time.time()
    threads = [threading.Thread(target=stream_chat, args=(c, url, model, args.max_tokens, t0), daemon=True)
               for c in chats]
    for t in threads:
        t.start()
    title = args.title or url
    if args.plain:
        seen = {}
        while any(t.is_alive() for t in threads):
            for c in chats:
                if seen.get(c.i) != c.state:
                    seen[c.i] = c.state
                    print(f"{time.time() - t0:7.2f}s  #{c.i} {c.state} {c.note}", flush=True)
            time.sleep(0.1)
        for c in chats:
            print(f"{time.time() - t0:7.2f}s  #{c.i} {c.state} {json.dumps(chat_stats(c))}", flush=True)
    else:
        from rich.live import Live
        metrics, last = None, 0.0
        with Live(render(chats, title, metrics, t0, args.lines), refresh_per_second=8, screen=args.screen) as live:
            while any(t.is_alive() for t in threads):
                if time.time() - last > 1:
                    metrics, last = reader_metrics(murl), time.time()
                live.update(render(chats, title, metrics, t0, args.lines))
                time.sleep(0.12)
            live.update(render(chats, title, reader_metrics(murl), t0, args.lines))
            if args.screen:
                input("done; press Enter to exit ")
    for t in threads:
        t.join()
    st = [chat_stats(c) for c in chats]
    ok = [s for s in st if s["state"] == "done"]
    summ = {"url": url, "chats": len(chats), "done": len(ok), "every_s": args.every, "poisson": args.poisson,
            "arrivals_per_min": round(60 * (len(chats) - 1) / max(chats[-1].start, 1e-9), 2), "max_tokens": args.max_tokens,
            "wall_s": round(max((c.end or t0) for c in chats) - t0, 2),
            "output_tokens": sum(s["tokens"] for s in st)}
    for k in ("ttft_s", "select_s", "tok_per_s"):
        v = sorted(s[k] for s in ok if k in s)
        if v:
            summ[f"{k}_median"] = v[len(v) // 2]
            summ[f"{k}_p90"] = v[min(len(v) - 1, int(0.9 * len(v)))]
            summ[f"{k}_max"] = v[-1]
    summ["output_tokens_per_s"] = round(summ["output_tokens"] / max(summ["wall_s"], 1e-9), 1)
    print(json.dumps(summ))
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"summary": summ, "chats": st}, f, indent=1)
    return summ

# --------------------------------------------------------------------------------------------------------- ask --
def reset_prefix_cache(url):
    """Empty a vLLM server's prefix cache (needs VLLM_SERVER_DEV_MODE=1); True when it answered 200."""
    try:
        with urllib.request.urlopen(urllib.request.Request(url + "/reset_prefix_cache", data=b"", method="POST"),
                                    timeout=10) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001
        return False


def ask_view(pair, question, expect=None):
    from rich.console import Group
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text
    now = time.time()
    colour = {"queued": "grey50", "waiting": "yellow", "selected": "magenta", "generating": "green",
              "done": "blue", "error": "red"}
    g = Table.grid(expand=True, padding=(0, 1))
    g.add_column(ratio=1)
    g.add_column(ratio=1)
    tiles = []
    for name, c in pair:
        s = chat_stats(c)
        sub = (f"first token {s['ttft_s']:.1f}s" if "ttft_s" in s else
               f"{now - c.sent:.1f}s" if c.sent else "")
        if c.first:
            sub += f"  {(c.tokens - 1) / max((c.end or now) - c.first, 1e-9):.0f} tok/s"
        body = Text(c.text or ("" if c.selected else c.note) or "...", style=None if c.text else "dim")
        if c.selected:  # the proxy's "selected k of n tokens in s" line
            body = Text(c.note + "\n\n", style="magenta") + body
        tiles.append(Panel(body, title=f"{name} · {c.state}", subtitle=sub, border_style=colour[c.state]))
    g.add_row(*tiles)
    head = Text(f"Q: {question}", style="bold")
    if expect:
        head.append(f"   dataset answer: {expect}", style="green")
    return Group(head, g)


def session_blocks(doc):
    """The 'Session k (date):' blocks of a LongMemEval history: start, end, date and body."""
    hs = list(re.finditer(r"^Session \d+ \((.*)\):\n", doc, re.M))
    return [{"start": m.start(), "end": hs[i + 1].start() if i + 1 < len(hs) else len(doc), "date": m.group(1),
             "body": doc[m.end():hs[i + 1].start() if i + 1 < len(hs) else len(doc)].strip()}
            for i, m in enumerate(hs)]


def evidence_blocks(s):
    """The sessions of a sample that hold its evidence."""
    starts = [a for a, _ in s.get("evidence", [])]
    return [b for b in session_blocks(s["context"]) if any(b["start"] <= a < b["end"] for a in starts)]


def mix_history(base, pool, n, rng):
    """One history that answers n + 1 dataset questions: the base sample's history with the evidence sessions of n
    other samples put in place of some of its other sessions (same length, sessions in date order, renumbered).
    Every question and answer is the dataset's; candidates whose question is close to one already taken are
    skipped (two simulated users could otherwise disagree about the same thing)."""
    from qkvsel.scorers import question_text
    blocks = session_blocks(base["context"])
    intro = base["context"][:blocks[0]["start"]]
    size = lambda bs: sum(len(b["body"]) + 40 for b in bs)  # noqa: E731
    ev = evidence_blocks(base)
    bodies = {b["body"] for b in ev}
    fill = [b for b in blocks if b["body"] not in bodies]
    budget = size(blocks)
    stop = set("i my me the a an did do does what which where when who whom how many much to of in is was were are "
               "for on at you your it its and or with that this have has had am be been".split())
    words = lambda q: set(re.findall(r"[a-z]+", q.lower())) - stop  # noqa: E731
    qs = [{"task": base.get("task", ""), "question": base.get("question") or question_text(base),
           "answer": base.get("answer_full")}]
    for c in rng.sample(pool, len(pool)):
        if len(qs) > n:
            break
        w = words(c["question"])
        if any(len(w & words(q["question"])) >= 0.5 * max(1, min(len(w), len(words(q["question"])))) for q in qs):
            continue
        new = [b for b in c["blocks"] if b["body"] not in bodies]
        if size(ev) + size(new) > budget:
            continue
        ev += new
        bodies |= {b["body"] for b in new}
        qs.append({"task": c["task"], "question": c["question"], "answer": c["answer"]})
    rng.shuffle(fill)
    while fill and size(ev) + size(fill) > budget:
        fill.pop()
    key = lambda b: re.sub(r"\s*\([A-Za-z]+\)", "", b["date"])  # noqa: E731  "2023/05/20 (Sat) 02:21"
    ctx = intro + "".join(f"Session {i + 1} ({b['date']}):\n{b['body']}\n\n"
                          for i, b in enumerate(sorted(ev + fill, key=key)))
    return {"id": f"mix-{base.get('id', '')}", "bench": "lme", "task": "lme_mix", "context": ctx.rstrip() + "\n",
            "query": f"Question: {qs[0]['question']}", "answer_full": qs[0]["answer"], "questions": qs}


def mix(args):
    pool, base = [], None
    for p in sorted({p for g in args.pool for p in glob.glob(g)}):
        with open(p) as f:
            for line in f:
                s = json.loads(line)
                if s.get("task") in args.tasks and s.get("evidence") and s.get("question"):
                    pool.append({"id": s.get("id"), "task": s["task"], "question": s["question"],
                                 "answer": s.get("answer_full"), "blocks": evidence_blocks(s)})
    base = data.load_samples([args.base])[args.k]
    pool = [c for c in pool if c["id"] != base.get("id") and c["blocks"]]
    import random
    m = mix_history(base, pool, args.n, random.Random(args.seed))
    with open(args.out, "w") as f:
        f.write(json.dumps(m) + "\n")
    print(f"wrote {args.out}: {len(m['context']):,} characters (base {len(base['context']):,}), "
          f"{len(m['questions'])} questions")
    for i, q in enumerate(m["questions"]):
        print(f"{i + 1:3}  {q['task']:8} {q['question']}   answer: {q['answer']}")
    return m


def ask(args):
    """Type questions about one long history; the normal server and the selector answer side by side. The full side
    keeps each history in its prefix cache (read once on loading), so the comparison is of answers, not speed."""
    from rich.console import Console
    from rich.live import Live
    from rich.text import Text
    con = Console()
    samples = []
    if args.data:
        for p in sorted({p for g in args.data for p in glob.glob(g)}):
            samples += data.load_samples([p])
        samples = [s for s in samples if not s.get("mcq")]
        if not samples:
            raise SystemExit(f"no samples in {args.data}")
    full, sel = args.full.rstrip("/"), args.sel.rstrip("/")
    readers = [u.rstrip("/") for u in (args.full, args.sel_reader or args.sel)]
    models = {}
    for u in (full, sel):
        with urllib.request.urlopen(u + "/v1/models", timeout=30) as r:
            models[u] = json.load(r)["data"][0]["id"]
    k, last = args.skip, None

    def load(k):
        if samples:
            from qkvsel.scorers import question_text
            s = samples[k % len(samples)]
            ans = s.get("answer_full") or ", ".join(map(str, s.get("answers", [])))
            return s["context"], question_text(s), ans, s.get("questions") or []
        return open(args.doc).read(), None, None, []

    def intro():
        con.rule(f"history {k % len(samples) if samples else args.doc}: {len(doc):,} characters "
                 f"(~{len(doc) // 4:,} tokens)")
        if qlist:
            con.print("[dim]its dataset questions (type the number to ask one):[/]")
            for i, x in enumerate(qlist):
                con.print(f"[dim]{i + 1:3}  {x['task']:8}[/] {x['question']}   [dim]answer:[/] [green]{x['answer']}[/]")
        elif q0:
            con.print(f"[dim]its benchmark question:[/] {q0}" + (f"   [dim]answer:[/] {a0}" if a0 else ""))
        if not args.no_warm:  # the full side reads the history once, as a deployed server would keep it cached:
            # its answers then come from the prefix cache, and the demo compares answers, not prefill speed
            w = Chat(0, doc, "Hi", 0)
            with con.status("the full-context side is reading the history into its cache (~10-15 s)"):
                stream_chat(w, full, models[full], 1, time.time())
            con.print(f"[dim]full-context side: history cached ({w.end - w.sent:.1f} s)[/]" if w.state == "done"
                      else f"[yellow]full-context side: warm-up failed: {w.note}[/]")
        con.print("[dim]type a question · Enter alone asks the benchmark question · /sel shows what the "
                  "selector let the model read · /next, /prev, /go N switch history · /q quits[/]")

    doc, q0, a0, qlist = load(k)
    intro()
    while True:
        try:
            q = con.input("[bold cyan]question> [/]").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q in ("/q", "/quit", "exit"):
            break
        if q in ("/next", "/prev") or q.startswith("/go "):
            if not samples:
                con.print("[red]one --doc only[/]")
                continue
            k = k + 1 if q == "/next" else k - 1 if q == "/prev" else int(q.split()[1])
            doc, q0, a0, qlist = load(k)
            last = None
            intro()
            continue
        if q == "/sel":
            if last is None or not last.selection:
                con.print("[red]no selection yet: ask something first[/]")
            else:
                con.print(Text(last.selection), style="magenta")
                con.print(f"[dim]({len(last.selection):,} of {len(doc):,} characters)[/]")
            continue
        expect = None
        if q.isdigit() and qlist:
            if not 1 <= int(q) <= len(qlist):
                con.print(f"[red]1 to {len(qlist)}[/]")
                continue
            q, expect = qlist[int(q) - 1]["question"], qlist[int(q) - 1]["answer"]
        if not q:
            if not q0:
                continue
            q, expect = q0, a0
        if args.cold:  # both start cold: the full side may not reuse the history's prefill
            for u in readers:
                if not reset_prefix_cache(u):
                    con.print(f"[yellow]{u}: prefix cache not reset (VLLM_SERVER_DEV_MODE=1 off?)[/]")
        a, b = Chat(0, doc, q, 0), Chat(1, doc, q, 0)
        pair = [("Full context", a), ("Selector + reader", b)]
        t0 = time.time()
        th = [threading.Thread(target=stream_chat, args=(c, u, models[u], args.max_tokens, t0), daemon=True)
              for c, u in ((a, full), (b, sel))]
        for t in th:
            t.start()
        with Live(ask_view(pair, q, expect), console=con, refresh_per_second=8) as live:
            while any(t.is_alive() for t in th):
                live.update(ask_view(pair, q, expect))
                time.sleep(0.12)
            live.update(ask_view(pair, q, expect))
        last = b


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("proxy")
    p.add_argument("--upstream", required=True, help="the reader's OpenAI-compatible server, e.g. http://node:8000")
    p.add_argument("--scorer", required=True, help="name=spec (qkvsel.scorers.load)")
    p.add_argument("--port", type=int, default=8100)
    p.add_argument("--cp", type=float, default=0.999)
    p.add_argument("--budget", type=int, default=4096)
    p.add_argument("--sink", type=int, default=4)
    p.add_argument("--max_batch", type=int, default=32)
    p.add_argument("--wait_ms", type=float, default=50)
    p.add_argument("--device", default="cuda")
    p.add_argument("--ready", action="store_true", help=argparse.SUPPRESS)
    g = sub.add_parser("grid")
    g.add_argument("--url", required=True)
    g.add_argument("--model", default=None, help="default: the server's first model")
    g.add_argument("--data", nargs="*", default=[], help="sample files: each chat its own document and question")
    g.add_argument("--skip", type=int, default=0)
    g.add_argument("--doc", help="one document for every chat (a book)")
    g.add_argument("--question", nargs="*", default=[])
    g.add_argument("--n", type=int, default=1, help="chats; with --data, users (samples)")
    g.add_argument("--followups", nargs="*", default=[], help="with --data: questions every user asks after its "
                   "own, in rounds over all users (n x (1 + followups) chats)")
    g.add_argument("--every", type=float, default=0.0, help="seconds between chat arrivals")
    g.add_argument("--poisson", action="store_true", help="random arrivals (exponential gaps, mean --every)")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--max_tokens", type=int, default=200)
    g.add_argument("--metrics", default=None, help="the reader's base URL for /metrics (default --url)")
    g.add_argument("--title", default=None)
    g.add_argument("--lines", type=int, default=3, help="answer lines per tile")
    g.add_argument("--screen", action="store_true", help="full-screen view")
    g.add_argument("--plain", action="store_true", help="print state changes instead of the live view")
    g.add_argument("--out", default=None)
    a = sub.add_parser("ask", help="type questions; both sides answer next to each other")
    a.add_argument("--full", required=True, help="the normal server, e.g. http://node:8000")
    a.add_argument("--sel", required=True, help="the selector proxy, e.g. http://node:8100")
    a.add_argument("--sel_reader", default=None, help="the proxy's reader, to empty its prefix cache")
    a.add_argument("--data", nargs="*", default=[], help="sample files: their histories (/next, /go N)")
    a.add_argument("--skip", type=int, default=0, help="the first history")
    a.add_argument("--doc", help="one document instead")
    a.add_argument("--max_tokens", type=int, default=300)
    a.add_argument("--cold", action="store_true", help="empty both prefix caches before every question (default: "
                   "keep them, so the full side answers from its cached history)")
    a.add_argument("--no_warm", action="store_true", help="don't have the full side read each history on loading")
    x = sub.add_parser("mix", help="one history holding many dataset questions, for ask")
    x.add_argument("--base", default="data/lme/lme_ssu_131072.jsonl", help="the file of the base history")
    x.add_argument("--k", type=int, default=5, help="which history of --base")
    x.add_argument("--pool", nargs="*", default=["data/lme/lme_*_131072.jsonl"], help="where the questions come from")
    x.add_argument("--tasks", nargs="*", default=["lme_ssu", "lme_ssa", "lme_ku"],
                   help="their tasks (temporal questions depend on the date they were asked; multi-session ones "
                        "on several sessions)")
    x.add_argument("--n", type=int, default=12, help="questions added to the base's own")
    x.add_argument("--seed", type=int, default=0)
    x.add_argument("--out", default="results/demo_mix.jsonl")
    args = ap.parse_args(argv)
    if args.cmd == "mix":
        return mix(args)
    if args.cmd == "ask":
        if not args.data and not args.doc:
            ap.error("ask needs --data or --doc")
        return ask(args)
    if args.cmd == "grid" and not args.data and not args.doc:
        ap.error("grid needs --data or --doc")
    return proxy(args) if args.cmd == "proxy" else grid(args)


if __name__ == "__main__":
    main()
