"""Judge the LongMemEval (lme_*) predictions of an oracle run with a model, as LongMemEval scores them: does the
response give the gold answer? Writes <run>_judged/shard0.jsonl, a copy of the run with each lme line's score replaced
by the verdict (1/0; the substring score kept as score_key), so qkvsel.paired runs on it unchanged.

    python -m qkvsel.judge results/oracle/run34 --data 'data/lme/*.jsonl'
    python -m qkvsel.paired results/oracle/run34_judged --ref full

The verdict is P(yes) > P(no) for the judge's first answer token (no sampling). It prints, per task, how often the
judge agrees with the substring score on the samples that have short answer keys: a check of the judge itself.
"""
import argparse
import collections
import glob
import json
import os

import torch

from qkvsel import data, model as qmodel, selection

PROMPT, EXTRA = data.JUDGE_PROMPT, data.JUDGE_EXTRA


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--data", nargs="+", required=True, help="the lme jsonl files of the run (globs)")
    ap.add_argument("--judge_model", default=qmodel.MODEL_ID)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    samples = {}
    for p in sorted({p for pat in args.data for p in glob.glob(pat)}):
        with open(p) as f:
            for line in f:
                s = json.loads(line)
                samples[s["id"]] = {k: s[k] for k in ("task", "question", "answer_full", "keyed")}
    lines = []
    for p in sorted(glob.glob(os.path.join(args.run, "shard*.jsonl"))):
        with open(p) as f:
            lines += [json.loads(x) for x in f]
    todo = sorted({(x["id"], x.get("pred", "").strip()) for x in lines if x["id"] in samples})
    if not todo:
        raise SystemExit(f"no lines of {args.run} are samples of {args.data}")
    runner = qmodel.load(args.judge_model, args.device)
    tok = runner.tok
    yes = [tok(w, add_special_tokens=False).input_ids[0] for w in ("yes", "Yes")]
    no = [tok(w, add_special_tokens=False).input_ids[0] for w in ("no", "No")]
    selection.CTL.active = False  # plain attention: no context cache here
    verdict = {}
    with torch.no_grad():
        for n, (sid, pred) in enumerate(todo):
            s = samples[sid]
            text = PROMPT.format(extra=EXTRA.get(s["task"], ""), q=s["question"], a=s["answer_full"], r=pred)
            ids = tok(qmodel.USER + text + qmodel.ASSISTANT, add_special_tokens=False, return_tensors="pt").input_ids
            lp = runner.model(input_ids=ids.to(args.device)).logits[0, -1].float().log_softmax(-1)
            verdict[sid, pred] = float(torch.logsumexp(lp[yes], 0) > torch.logsumexp(lp[no], 0))
            if (n + 1) % 500 == 0:
                print(f"  {n + 1}/{len(todo)}", flush=True)
    agree = collections.defaultdict(list)
    out = args.run.rstrip("/") + "_judged"
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "shard0.jsonl"), "w") as f:
        for x in lines:
            if x["id"] in samples:
                v = verdict[x["id"], x.get("pred", "").strip()]
                if samples[x["id"]]["keyed"]:
                    agree[samples[x["id"]]["task"]].append(v == x["score"])
                x = {**x, "score_key": x["score"], "score": v}
            f.write(json.dumps(x) + "\n")
    print(f"judged {len(todo)} distinct predictions with {args.judge_model}; wrote {out}/shard0.jsonl")
    for t, a in sorted(agree.items()):
        print(f"  {t}: judge agrees with the answer-key score on {sum(a) / len(a):.3f} of {len(a)} keyed lines")


if __name__ == "__main__":
    main()
