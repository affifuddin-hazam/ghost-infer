"""Context-length benchmark (16k / 32k / 49k / 65k / 128k) for Inkling 2 Mini in ghost-infer serve.

For each ctx in [16384, 32768, 49152, 65536]:
  - Starts ghost-infer serve --gpu --port 8090 --ctx <ctx> --threads 12 --repeat-penalty 1.1
  - Records load status, VRAM used (nvidia-smi + serve log), GPU expert layers
  - Measures short-prompt (~64 tok) decode tok/s (128 tokens, streaming SSE)
  - Measures ~90%-filled ctx prompt prefill time (TTFT) and decode tok/s (64 tokens, streaming SSE)
  - Stops server cleanly and appends result to ctx_bench.json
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
BIN_DEFAULT = os.path.join(
    ROOT, "target", "release", "ghost-infer.exe" if os.name == "nt" else "ghost-infer"
)
MODEL_DEFAULT = os.path.join(ROOT, "models", "Inkling-2-Mini-UD-Q4_K_M.gguf")


def nvidia_vram_mb():
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True,
        )
        u, t = [int(x.strip()) for x in r.stdout.strip().splitlines()[0].split(",")]
        return u, t
    except Exception:
        return None, None


def wait_ready(port, timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def make_filled_prompt(target_tokens):
    # Each row is ~29 tokens in GPT-4o / inkling2 tokenizer.
    # Calibrate once per call using a ~30-token line.
    unit = (
        "Row {i:05d}: tag=CBL-{i:05d}, spec=NYY 4x16 mm2, length_m=125, tray=TR-04, status=standard-routing.\n"
    )
    # Empirical: exactly 44.0 tokens/row in GPT-4o / inkling2 tokenizer.
    n_rows = max(10, int((target_tokens - 60) / 44.0))
    lines = ["Below is an industrial cable schedule log. Read it and answer the question at the end.\n"]
    for i in range(1, n_rows + 1):
        lines.append(unit.format(i=i))
    lines.append("\nQuestion: Confirm you read the final row number and reply in one short sentence.")
    return "".join(lines)


def stream_completion(port, prompt_text, max_tokens, raw_prompt=False):
    url = f"http://127.0.0.1:{port}/v1/completions"
    full_prompt = prompt_text if raw_prompt else (
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        f"<|message_user|><|content_text|>{prompt_text}<|end_message|>"
    )
    payload = {
        "model": "inkling-ghost",
        "prompt": full_prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_k": 1,
        "top_p": 1.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    t0 = time.time()
    t_first = None
    chunks = 0
    out_parts = []
    prompt_tokens = 0
    completion_tokens = 0
    with urllib.request.urlopen(req, timeout=3600) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                obj = json.loads(body)
            except Exception:
                continue
            if "error" in obj:
                raise RuntimeError(f"API error: {obj['error']}")
            usage = obj.get("usage")
            if usage:
                prompt_tokens = usage.get("prompt_tokens", prompt_tokens)
                completion_tokens = usage.get("completion_tokens", completion_tokens)
            ch = (obj.get("choices") or [{}])[0]
            txt = ch.get("text") or ""
            if txt:
                if t_first is None:
                    t_first = time.time()
                chunks += 1
                out_parts.append(txt)
    t_end = time.time()
    if t_first is None:
        t_first = t_end
    ttft = t_first - t0
    gen_dt = max(t_end - t_first, 1e-6)
    n_gen = completion_tokens or chunks
    decode_tps = (max(n_gen - 1, 1)) / gen_dt
    prefill_tps = (prompt_tokens / ttft) if (prompt_tokens and ttft > 0) else 0.0
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": n_gen,
        "ttft_sec": round(ttft, 2),
        "prefill_tok_s": round(prefill_tps, 1),
        "decode_sec": round(gen_dt, 2),
        "decode_tok_s": round(decode_tps, 2),
        "total_sec": round(t_end - t0, 2),
    }, full_prompt, "".join(out_parts)


def parse_load_log(err_path):
    info = {}
    if not os.path.exists(err_path):
        return info
    txt = open(err_path, encoding="utf-8", errors="replace").read()
    for key, pat in [
        ("vram_free_after_session_mb", r"\[vram free after session:\s*(\d+)\s*MB\]"),
        ("partial_layer", r"\[(layer \d+: \d+ of \d+ experts on the GPU)[^\]]*\]"),
        ("cpu_experts_ram_mb", r"\[(\d+)\s*MB of CPU experts copied to RAM"),
        ("gpu_expert_layers", r"inkling2_loop,\s*(\d+)\s*GPU expert layers"),
        ("load_sec", r"in\s*([\d.]+)s,\s*\d+-token context"),
    ]:
        m = re.search(pat, txt)
        if m:
            info[key] = m.group(1)
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=BIN_DEFAULT)
    ap.add_argument("--model", default=MODEL_DEFAULT)
    ap.add_argument("--ctxs", default="16384,32768,49152,65536")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--draft", default=None)
    ap.add_argument("--draft-k", type=int, default=2)
    ap.add_argument("--turn2", action="store_true")
    ap.add_argument("--out", default="ctx_bench.json")
    args = ap.parse_args()
    ctxs = [int(x) for x in args.ctxs.split(",")]
    out_path = os.path.join(HERE, args.out)
    results = {}
    if os.path.exists(out_path):
        for r in json.load(open(out_path, encoding="utf-8")):
            results[r["ctx"]] = r

    env = os.environ.copy()
    env["GHOST_INFER_THREADS"] = str(args.threads)

    short_prompt = "Write a concise 6-bullet technical checklist for inspecting an industrial centrifugal pump before startup."

    for ctx in ctxs:
        err_path = os.path.join(HERE, f"ctx_bench_{ctx}.err")
        err_f = open(err_path, "w", encoding="utf-8")
        cmd = [args.bin, "serve", args.model, "--gpu", "--port", str(args.port), "--ctx", str(ctx), "--threads", str(args.threads), "--repeat-penalty", "1.1"]
        if args.draft:
            cmd += ["--draft", args.draft, "--draft-k", str(args.draft_k)]
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=err_f, env=env)
        rec = {"ctx": ctx, "loads_ok": False}
        try:
            if not wait_ready(args.port, timeout=120):
                rec["error"] = "server failed to become ready"
            else:
                rec["loads_ok"] = True
                time.sleep(1.0)
                used_mb, total_mb = nvidia_vram_mb()
                rec["vram_used_mb"] = used_mb
                rec["vram_total_mb"] = total_mb
                # Short prompt (128 gen tokens)
                rec["short"], _, _ = stream_completion(args.port, short_prompt, 128)
                # ~90% filled prompt (64 gen tokens)
                filled_prompt = make_filled_prompt(int(ctx * 0.90))
                rec["filled_90"], filled_raw, filled_reply = stream_completion(args.port, filled_prompt, 64)
                if args.turn2:
                    # Turn 2 appends a short follow-up onto the exact Turn 1 prompt+reply to test prefix reuse.
                    t2_raw = (
                        filled_raw
                        + filled_reply
                        + "<|end_message|><|content_model_end_sampling|>"
                        + "<|message_user|><|content_text|>What was the cable spec in Row 00001? Reply in 5 words.<|end_message|>"
                    )
                    rec["turn2_reuse"], _, _ = stream_completion(args.port, t2_raw, 32, raw_prompt=True)
        except Exception as e:
            rec["error"] = str(e)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except Exception:
                proc.kill()
            err_f.close()
            rec["load_info"] = parse_load_log(err_path)
            try:
                os.remove(err_path)
            except Exception:
                pass
        results[ctx] = rec
        ordered = [results[k] for k in sorted(results)]
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(ordered, f, ensure_ascii=False, indent=2)
        if rec["loads_ok"] and "short" in rec and "filled_90" in rec:
            sh = rec["short"]
            fl = rec["filled_90"]
            t2_s = ""
            if "turn2_reuse" in rec:
                t2 = rec["turn2_reuse"]
                t2_s = f" | turn2({t2['prompt_tokens']} tok): TTFT={t2['ttft_sec']:.2f}s, decode={t2['decode_tok_s']:5.2f} tok/s"
            print(
                f"ctx={ctx:6d} | VRAM={rec['vram_used_mb']}/{rec['vram_total_mb']} MB | "
                f"GPU_layers={rec['load_info'].get('gpu_expert_layers')} | "
                f"short={sh['decode_tok_s']:5.2f} tok/s | "
                f"filled({fl['prompt_tokens']} tok): prefill={fl['ttft_sec']:6.1f}s ({fl['prefill_tok_s']:5.1f} tok/s), "
                f"decode={fl['decode_tok_s']:5.2f} tok/s{t2_s}",
                flush=True,
            )
        else:
            print(f"ctx={ctx:5d} | FAILED: {rec.get('error')}", flush=True)


if __name__ == "__main__":
    main()
