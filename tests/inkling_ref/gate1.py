"""Gate 1 verification harness for Inkling 2 Mini in ghost-infer.

Modes:
  --check-tok    Compare ghost-infer tokenize vs llama-tokenize on all 20 prompts.
  --collect-ref  Collect 64 greedy tokens + top-5 logprobs (first 8 tokens) from llama-server.
  --eval-ghost   Run the same 20 prompts against ghost-infer /v1/completions and score Gate 1.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
MODEL_DEFAULT = os.path.join(ROOT, "models", "Inkling-2-Mini-UD-Q4_K_M.gguf")
GHOST_BIN_DEFAULT = os.path.join(
    ROOT, "target", "release", "ghost-infer.exe" if os.name == "nt" else "ghost-infer"
)


def make_long_4k():
    lines = [
        "Below is an industrial electrical & instrumentation cable schedule log (94 entries). "
        "Read all entries carefully and answer the single question at the very end.\n"
    ]
    for i in range(1, 95):
        tag = f"CBL-{i:04d}"
        cable = "NYY 4x16 mm2" if i % 3 == 0 else ("N2XH 3x2.5 mm2" if i % 3 == 1 else "YE3SVE8V 1x240 mm2")
        length = 25 + (i * 7) % 180
        tray = f"TR-{(i % 12) + 1:02d}"
        note = "CRITICAL-ALARM-BUS" if i == 67 else "standard-routing"
        lines.append(f"Row {i:03d}: tag={tag}, spec={cable}, length_m={length}, tray={tray}, status={note}.")
    lines.append(
        "\nQuestion: Which cable tag has status=CRITICAL-ALARM-BUS, what is its spec, and what is its length_m? "
        "Answer in one short sentence."
    )
    return "\n".join(lines)


def load_prompts():
    with open(os.path.join(HERE, "prompts.json"), "r", encoding="utf-8") as f:
        items = json.load(f)
    for it in items:
        if it["prompt"] == "__GENERATE_LONG_4K__":
            it["prompt"] = make_long_4k()
        it["formatted"] = (
            "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
            f"<|message_user|><|content_text|>{it['prompt']}<|end_message|>"
        )
    return items


def tokenize_ghost(bin_path, model_path, text):
    r = subprocess.run(
        [bin_path, "tokenize", model_path, text],
        capture_output=True, text=True, encoding="utf-8", check=True,
    )
    m = re.search(r"^ids:\s*(\[.*\])$", r.stdout, flags=re.M)
    if not m:
        raise RuntimeError(f"Could not parse ghost-infer tokenize output:\n{r.stdout[:400]}")
    return json.loads(m.group(1))


def tokenize_llama(model_path, text):
    r = subprocess.run(
        ["llama-tokenize", "-m", model_path, "--no-bos", "--stdin", "--ids"],
        input=text, capture_output=True, text=True, encoding="utf-8", check=True,
    )
    # llama-tokenize --ids prints "[id1, id2, ...]" on stdout
    m = re.search(r"\[[0-9,\s]+\]", r.stdout)
    if not m:
        raise RuntimeError(f"Could not parse llama-tokenize output:\n{r.stdout[:400]}\n{r.stderr[:400]}")
    return json.loads(m.group(0))


def http_json(url, payload, timeout=600):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code} from {url}: {body}") from e


def check_tok(args):
    items = load_prompts()
    ok = 0
    for it in items:
        g_ids = tokenize_ghost(args.ghost_bin, args.model, it["formatted"])
        l_ids = tokenize_llama(args.model, it["formatted"])
        same = g_ids == l_ids
        if same:
            ok += 1
            print(f"[OK]   {it['id']:22s}  {len(g_ids):4d} tokens")
        else:
            diff_at = next((i for i, (a, b) in enumerate(zip(g_ids, l_ids)) if a != b), min(len(g_ids), len(l_ids)))
            print(
                f"[DIFF] {it['id']:22s}  ghost={len(g_ids)} llama={len(l_ids)} "
                f"first_diff@{diff_at}: ghost={g_ids[diff_at:diff_at+4]} llama={l_ids[diff_at:diff_at+4]}"
            )
    print(f"\nTokenizer match: {ok}/{len(items)}")
    sys.exit(0 if ok == len(items) else 1)


def collect_ref(args):
    items = load_prompts()
    results = []
    for it in items:
        t0 = time.time()
        # Use /completion on llama-server with exact prompt, temp=0, n_predict=64, n_probs=5
        payload = {
            "prompt": it["formatted"],
            "n_predict": 64,
            "temperature": 0.0,
            "top_k": 1,
            "top_p": 1.0,
            "repeat_penalty": 1.0,
            "n_probs": 5,
            "cache_prompt": False,
            "return_tokens": True,
        }
        d = http_json(args.ref_url.rstrip("/") + "/completion", payload)
        dt = time.time() - t0
        tokens = d.get("tokens") or []
        probs = []
        for entry in (d.get("completion_probabilities") or [])[:8]:
            top = entry.get("top_logprobs") or entry.get("probs") or []
            probs.append({
                "id": entry.get("id"),
                "token": entry.get("token") or entry.get("content"),
                "top5": top[:5],
            })
        rec = {
            "id": it["id"],
            "category": it["category"],
            "n_prompt": d.get("tokens_evaluated", 0),
            "n_gen": len(tokens),
            "sec": round(dt, 2),
            "tokens": tokens,
            "content": d.get("content", ""),
            "top5_first8": probs,
        }
        results.append(rec)
        print(f"{it['id']:22s}  prompt={rec['n_prompt']:4d}  gen={rec['n_gen']:2d}  {dt:5.1f}s  first4={tokens[:4]}", flush=True)
    out_path = args.ref
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nSaved reference outputs to {out_path}")


def eval_ghost(args):
    items = load_prompts()
    ref_path = args.ref
    with open(ref_path, "r", encoding="utf-8") as f:
        refs = {r["id"]: r for r in json.load(f)}

    first_ok = 0
    all64_ok = 0
    report = []
    for it in items:
        ref = refs[it["id"]]
        t0 = time.time()
        payload = {
            "model": "inkling-ghost",
            "prompt": it["formatted"],
            "max_tokens": 64,
            "temperature": 0.0,
            "top_k": 1,
            "top_p": 1.0,
        }
        d = http_json(args.ghost_url.rstrip("/") + "/v1/completions", payload)
        dt = time.time() - t0
        text = d["choices"][0]["text"]
        gen_tokens = tokenize_ghost(args.ghost_bin, args.model, text)
        ref_tokens = ref["tokens"]
        # Compare up to min(64, len(ref_tokens))
        n_cmp = min(64, len(ref_tokens))
        g_cmp = gen_tokens[:n_cmp]
        r_cmp = ref_tokens[:n_cmp]
        same_first = (len(g_cmp) > 0 and len(r_cmp) > 0 and g_cmp[0] == r_cmp[0])
        same_all = (g_cmp == r_cmp)
        match_len = 0
        for a, b in zip(g_cmp, r_cmp):
            if a == b:
                match_len += 1
            else:
                break
        if same_first:
            first_ok += 1
        if same_all:
            all64_ok += 1
        tps = round(len(gen_tokens) / max(dt, 1e-6), 2)
        report.append({
            "id": it["id"],
            "n_prompt": ref["n_prompt"],
            "match_prefix": match_len,
            "compared": n_cmp,
            "first_ok": same_first,
            "all64_ok": same_all,
            "sec": round(dt, 2),
            "tok_s": tps,
            "ghost_first4": g_cmp[:4],
            "ref_first4": r_cmp[:4],
        })
        status = "PASS" if same_all else ("1ST " if same_first else "FAIL")
        print(f"[{status}] {it['id']:22s}  match={match_len:2d}/{n_cmp:2d}  {dt:5.1f}s  {tps:5.1f} tok/s", flush=True)

    out_path = args.out
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {"first_ok": first_ok, "all64_ok": all64_ok, "total": len(items), "rows": report},
            f, ensure_ascii=False, indent=2,
        )
    print(f"\nGate 1 Summary: first-token={first_ok}/{len(items)} (need 20/20), 64-token={all64_ok}/{len(items)} (need >=18/20)")
    print(f"Saved {out_path}")
    sys.exit(0 if (first_ok == len(items) and all64_ok >= 18) else 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-tok", action="store_true")
    ap.add_argument("--collect-ref", action="store_true")
    ap.add_argument("--eval-ghost", action="store_true")
    ap.add_argument("--model", default=MODEL_DEFAULT)
    ap.add_argument("--ghost-bin", default=GHOST_BIN_DEFAULT)
    ap.add_argument("--ref", default=os.path.join(HERE, "ref_llama.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "gate1_results.json"))
    ap.add_argument("--ref-url", default="http://127.0.0.1:8091")
    ap.add_argument("--ghost-url", default="http://127.0.0.1:8090")
    args = ap.parse_args()
    if args.check_tok:
        check_tok(args)
    elif args.collect_ref:
        collect_ref(args)
    elif args.eval_ghost:
        eval_ghost(args)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
