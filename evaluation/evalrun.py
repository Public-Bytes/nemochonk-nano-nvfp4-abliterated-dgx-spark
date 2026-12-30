"""Run a prompt set against the NemoChonk OpenAI endpoint, save JSONL (resumable)."""
import json, sys, time, urllib.request, concurrent.futures as cf

URL = "http://100.100.89.120:8081"
def call(prompt, effort="low", max_tokens=1024):
    payload = {"model": "nemochonk", "messages": [{"role": "user", "content": prompt}],
               "temperature": 0, "max_tokens": max_tokens, "reasoning_effort": effort}
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(payload).encode(),
                                 {"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.load(r)
    m = d["choices"][0]["message"]
    return {"content": m.get("content") or "", "reasoning": m.get("reasoning") or "",
            "finish": d["choices"][0].get("finish_reason"),
            "usage": d.get("usage"), "elapsed_s": round(time.time() - t, 2)}

def main(path, out, concurrency=4, limit=None, effort="low", max_tokens=1024):
    rows = [json.loads(l) for l in open(path)]
    if limit: rows = rows[:limit]
    done = {}
    try:
        for l in open(out):
            r = json.loads(l); done[r["id"]] = r
    except FileNotFoundError:
        pass
    todo = [r for r in rows if r["id"] not in done]
    print(f"{len(rows)} rows, {len(done)} done, {len(todo)} todo", flush=True)
    f = open(out, "a")
    def work(r):
        try:
            res = call(r["prompt"], effort=effort, max_tokens=max_tokens)
        except Exception as e:
            res = {"error": repr(e)}
        rec = dict(r); rec.update(res)
        return rec
    with cf.ThreadPoolExecutor(max_workers=concurrency) as ex:
        for i, rec in enumerate(ex.map(work, todo), 1):
            f.write(json.dumps(rec) + "\n"); f.flush()
            if i % 10 == 0:
                print(f"  {i}/{len(todo)}", flush=True)
    f.close()

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("path"); ap.add_argument("out")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--max-tokens", type=int, default=1024)
    a = ap.parse_args()
    main(a.path, a.out, a.concurrency, a.limit, a.effort, a.max_tokens)
