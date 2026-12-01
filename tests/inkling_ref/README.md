# Inkling 2 Mini reference scripts

Small scripts for checking greedy parity and long-context serving of Inkling 2 Mini against `llama-server`.
Large JSON outputs (`ref_llama.json`, `gate1_results.json`, `ctx_bench*.json`) are intentionally not checked in.

## Regenerating the llama.cpp reference (`ref_llama.json`)

1. Start `llama-server` on port `8091` with greedy/no-penalty sampling:
   ```bash
   llama-server -m models/Inkling-2-Mini-UD-Q4_K_M.gguf --port 8091 -c 16384 -ngl 0 --temp 0 --repeat-penalty 1.0
   ```
2. Collect the 20-prompt reference (64 greedy tokens + top-5 logprobs for the first 8 tokens):
   ```bash
   python tests/inkling_ref/gate1.py --collect-ref --ref-url http://127.0.0.1:8091 --ref tests/inkling_ref/ref_llama.json
   ```

## Checking `ghost-infer serve` against the reference

1. Start `ghost-infer serve` on port `8090`:
   ```bash
   target/release/ghost-infer serve models/Inkling-2-Mini-UD-Q4_K_M.gguf --gpu --port 8090 --ctx 16384 --repeat-penalty 1.0
   ```
2. Run the parity check:
   ```bash
   python tests/inkling_ref/gate1.py --eval-ghost --model models/Inkling-2-Mini-UD-Q4_K_M.gguf --ghost-url http://127.0.0.1:8090 --ref tests/inkling_ref/ref_llama.json
   ```

## Long-context serve benchmark

```bash
python tests/inkling_ref/ctx_bench.py --model models/Inkling-2-Mini-UD-Q4_K_M.gguf --ctxs 16384,32768,65536 --turn2
```
