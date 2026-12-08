#!/usr/bin/env python
# This file is part of OpenCV project.
# It is subject to the license terms in the LICENSE file found in the top-level directory
# of this distribution and at http://opencv.org/license.html.

'''
Sample demonstrating cv.dnn.TextGenerationModel for autoregressive LLM inference:
  1. Real-time token streaming for a single prompt (default).
  2. Interactive multi-turn chatbot reusing the KV-cache across turns (--chat).
  3. Parallel batched generation across multiple prompts (--prompts).

Supported ONNX exports (all handled automatically by TextGenerationModel):
  - Paged KV-cache: opset-23 dynamo export without past_key_values
    (see samples/dnn/qwen_inference.py for the export snippet).
  - Routed KV-cache: optimum-cli export onnx --task causal-lm-with-past.
  - Stateless / no KV-cache: optimum-cli export onnx --task causal-lm or GPT-2.

Examples:
  # Single-prompt streaming (Qwen2.5)
  python text_generation.py --model qwen2.5/model.onnx \
                            --tokenizer qwen2.5/ \
                            --preset qwen2.5 \
                            --prompt "Explain optical flow in two sentences."

  # Interactive multi-turn chatbot (reuses KV-cache across turns)
  python text_generation.py --model qwen2.5/model.onnx \
                            --tokenizer qwen2.5/ \
                            --preset qwen2.5 \
                            --chat

  # Parallel batched generation
  python text_generation.py --model qwen2.5/model.onnx \
                            --tokenizer qwen2.5/ \
                            --preset qwen2.5 \
                            --prompts "What is OpenCV?" "What is a Kalman filter?"
'''

import argparse
import sys
import time
import cv2 as cv


PRESETS = {
    "qwen2.5": {
        "bos": -1,
        "stop": [151645, 151643],  # <|im_end|>, <|endoftext|>
        "first_turn": lambda user: f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n",
        "next_turn": lambda user: f"<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n",
    },
    "gemma3": {
        "bos": 2,
        "stop": [1, 106],  # <eos>, <end_of_turn>
        "first_turn": lambda user: f"<start_of_turn>user\n{user}<end_of_turn>\n<start_of_turn>model\n",
        "next_turn": lambda user: f"<end_of_turn>\n<start_of_turn>user\n{user}<end_of_turn>\n<start_of_turn>model\n",
    },
    "gpt2": {
        "bos": -1,
        "stop": [50256],  # <|endoftext|>
        "first_turn": lambda user: user,
        "next_turn": lambda user: f"\n{user}",
    },
    "plain": {
        "bos": -1,
        "stop": [],
        "first_turn": lambda user: user,
        "next_turn": lambda user: f"\n{user}",
    },
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run streaming, multi-turn chat, or parallel batched LLM generation with cv.dnn.TextGenerationModel.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model", type=str, required=True, help="Path to the causal-LM ONNX model file.")
    parser.add_argument("--tokenizer", type=str, required=True, help="Path to tokenizer directory or config.json.")
    parser.add_argument("--preset", type=str, default="qwen2.5", choices=sorted(PRESETS.keys()),
                        help="Prompt template and default special token IDs.")
    parser.add_argument("--prompt", type=str, default="What is OpenCV?",
                        help="Single prompt for streaming generation.")
    parser.add_argument("--prompts", type=str, nargs="+", default=None,
                        help="Multiple prompts to generate in parallel as a single batch.")
    parser.add_argument("--chat", action="store_true",
                        help="Run an interactive multi-turn streaming chatbot reusing the KV-cache.")
    parser.add_argument("--max_new_tokens", type=int, default=128,
                        help="Maximum number of new tokens to generate per turn.")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="Sampling temperature (0.0 uses deterministic greedy decoding).")
    parser.add_argument("--top_k", type=int, default=0, help="Top-k filtering (0 disables).")
    parser.add_argument("--top_p", type=float, default=1.0, help="Top-p nucleus sampling threshold in (0, 1].")
    parser.add_argument("--repetition_penalty", type=float, default=1.0,
                        help="Penalty > 1.0 discourages repeating previously seen tokens.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for sampling.")
    parser.add_argument("--stop_tokens", type=int, nargs="*", default=None,
                        help="Override preset stop token IDs.")
    parser.add_argument("--bos_token", type=int, default=None,
                        help="Override preset BOS token ID (-1 disables).")
    parser.add_argument("--no_kv_cache", action="store_true",
                        help="Disable KV-cache and feed the full sequence at every step.")
    return parser.parse_args()


def build_model(args):
    preset = PRESETS[args.preset]
    stop_tokens = preset["stop"] if args.stop_tokens is None else args.stop_tokens
    bos_token = preset["bos"] if args.bos_token is None else args.bos_token

    model = cv.dnn.TextGenerationModel(args.model, args.tokenizer, cv.dnn.ENGINE_OPENCV)
    (
        model.setMaxNewTokens(args.max_new_tokens)
        .setTemperature(args.temperature)
        .setTopK(args.top_k)
        .setTopP(args.top_p)
        .setRepetitionPenalty(args.repetition_penalty)
        .setSeed(args.seed)
        .setStopTokens(stop_tokens)
        .setBosToken(bos_token)
        .setUseKVCache(not args.no_kv_cache)
    )
    return model


def stream_turn(model):
    t_start = time.perf_counter()
    first_token_time = None
    tokens = 0
    while not model.isFinished():
        piece, tid = model.step()
        if tid >= 0:
            tokens += 1
            if first_token_time is None:
                first_token_time = time.perf_counter()
        if piece:
            sys.stdout.write(piece)
            sys.stdout.flush()
    t_end = time.perf_counter()
    sys.stdout.write("\n")
    elapsed = max(t_end - t_start, 1e-9)
    ttft = (first_token_time - t_start) if first_token_time is not None else elapsed
    print(f"[{tokens} tokens | TTFT: {ttft:.2f}s | {tokens / elapsed:.2f} tok/s]", file=sys.stderr)


def run_single_stream(model, args):
    prompt_text = PRESETS[args.preset]["first_turn"](args.prompt)
    model.start(prompt_text)
    stream_turn(model)


def run_chat(model, args):
    preset = PRESETS[args.preset]
    print("Interactive chat started. Type 'exit' or 'quit' to stop, '/reset' to clear context.")
    first = True
    while True:
        try:
            user_input = input("\nUser> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit"):
            break
        if user_input == "/reset":
            model.reset()
            first = True
            print("Context reset.")
            continue

        sys.stdout.write("Assistant> ")
        sys.stdout.flush()
        if first:
            model.start(preset["first_turn"](user_input))
            first = False
        else:
            model.appendPrompt(preset["next_turn"](user_input))
        stream_turn(model)


def run_parallel_batch(model, args):
    preset = PRESETS[args.preset]
    formatted = [preset["first_turn"](p) for p in args.prompts]

    t_start = time.perf_counter()
    model.startBatch(formatted)
    outputs = [""] * len(formatted)
    counts = [0] * len(formatted)

    while True:
        ok, ids, pieces = model.stepBatch()
        if not ok:
            break
        for i, (tid, piece) in enumerate(zip(ids, pieces)):
            if tid >= 0:
                counts[i] += 1
            if piece:
                outputs[i] += piece
    elapsed = max(time.perf_counter() - t_start, 1e-9)

    for i, (prompt, response) in enumerate(zip(args.prompts, outputs)):
        print(f"=== Prompt [{i}] ({counts[i]} tokens) ===")
        print(f"Q: {prompt}")
        print(f"A: {response}\n")
    total_tokens = sum(counts)
    print(f"[Batch of {len(formatted)}: {total_tokens} total tokens in {elapsed:.2f}s "
          f"({total_tokens / elapsed:.2f} tok/s)]", file=sys.stderr)


def main():
    args = parse_args()
    model = build_model(args)
    if args.chat:
        run_chat(model, args)
    elif args.prompts:
        run_parallel_batch(model, args)
    else:
        run_single_stream(model, args)


if __name__ == "__main__":
    main()
