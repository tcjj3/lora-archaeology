#!/usr/bin/env python3
"""
06_logits_probe.py

Teacher-forced probability comparison for llama.cpp servers.

Why teacher forcing:
  If two models independently generate and diverge at token 3, comparing token
  20 no longer compares the same conditional distribution. This tool always
  evaluates both models on the SAME token context derived from the official
  Aura reference run.

Workflow:

  A) Start OFFICIAL Aura server.
     python 06_logits_probe.py capture --server http://127.0.0.1:8080 \
         --probes aura_probe_suite.json --out official_trace.json

  B) Stop it. Start RECOVERED model (base + recovered LoRA).
     python 06_logits_probe.py evaluate --server http://127.0.0.1:8080 \
         --reference official_trace.json --label recovered --out recovered_eval.json

  C) Optional control: start plain BASE without LoRA and run evaluate again.
     python 06_logits_probe.py evaluate --server http://127.0.0.1:8080 \
         --reference official_trace.json --label base --out base_eval.json

The reference trace stores token IDs, not just strings, so the same exact
teacher-forced context is used on every model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
import urllib.error
import urllib.request
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple


def post_json(base_url: str, path: str, payload: dict, timeout: int = 120):
    """
    Robust JSON POST.

    On Windows, prefer curl.exe. This avoids an HTTP keep-alive/chunking edge
    case where llama-server finishes the task but urllib waits for the body
    to terminate.
    """
    url = base_url.rstrip("/") + path
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    if sys.platform.startswith("win"):
        cmd = [
            "curl.exe",
            "--silent",
            "--show-error",
            "--http1.1",
            "--max-time", str(timeout),
            "--connect-timeout", "10",
            "--header", "Content-Type: application/json",
            "--header", "Accept: application/json",
            "--header", "Connection: close",
            "--data-binary", "@-",
            url,
        ]
        proc = subprocess.run(
            cmd,
            input=body,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout + 10,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"curl failed ({proc.returncode}) for {url}: "
                + proc.stderr.decode("utf-8", errors="replace")
            )
        raw = proc.stdout.decode("utf-8", errors="strict")
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            sample = raw[:1000]
            raise RuntimeError(
                f"Non-JSON response from {url}; first 1000 chars:\n{sample}"
            ) from exc

    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Connection": "close",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        response_body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code} {url}: {response_body}") from e


def get_json(base_url: str, path: str, timeout: int = 60):
    url = base_url.rstrip("/") + path
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def canonical_hash(tokens: List[int]) -> str:
    s = ",".join(str(int(x)) for x in tokens).encode("ascii")
    return hashlib.sha256(s).hexdigest()


def load_probes(path: Path):
    obj = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(obj, dict):
        obj = obj.get("probes", [])
    if not isinstance(obj, list):
        raise ValueError("probe file must be a list or {'probes': [...]}")

    for i, p in enumerate(obj):
        if "id" not in p:
            p["id"] = f"probe_{i:03d}"
        if "messages" not in p:
            raise ValueError(f"{p['id']}: missing messages")
    return obj


def apply_template(server: str, messages: list):
    r = post_json(server, "/apply-template", {"messages": messages})
    prompt = r["prompt"]

    # The 2026 Gemma 4 canonical template renders very differently when
    # llama-server has thinking enabled. For this experiment we intentionally
    # require thinking OFF, matching the normal WebUI path used for the
    # behavioral sanity check.
    if "<|think|>" in prompt:
        raise RuntimeError(
            "Rendered prompt contains <|think|>. The server has thinking enabled. "
            "Restart llama-server with --reasoning off (or -rea off) before capture."
        )
    return prompt


def tokenize(server: str, prompt: str):
    # Chat template already contains the special-token text it wants.
    r = post_json(
        server,
        "/tokenize",
        {
            "content": prompt,
            "add_special": False,
            "parse_special": True,
        },
    )
    toks = r["tokens"]
    if toks and isinstance(toks[0], dict):
        toks = [x["id"] for x in toks]
    return [int(x) for x in toks]


def completion(
    server: str,
    prompt_tokens: List[int],
    n_predict: int,
    n_probs: int,
    ignore_eos: bool = False,
    timeout: int = 120,
):
    payload = {
        "prompt": prompt_tokens,
        "n_predict": n_predict,
        "temperature": 0.0,
        "top_k": 0,
        "top_p": 1.0,
        "min_p": 0.0,
        "typical_p": 1.0,
        "repeat_penalty": 1.0,
        "repeat_last_n": 0,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "seed": 3407,
        "samplers": ["temperature"],
        "n_probs": n_probs,
        "post_sampling_probs": False,
        "return_tokens": True,
        # llama.cpp docs note cache reuse can change floating-point execution
        # due to prompt-vs-token batch shape. Disable it for reproducibility.
        "cache_prompt": False,
        "stream": False,
        "ignore_eos": ignore_eos,
    }
    return post_json(server, "/completion", payload, timeout=timeout)


def extract_step_probs(resp: dict, step: int = 0):
    probs = resp.get("probs") or resp.get("completion_probabilities") or []
    if not probs:
        return None
    if step >= len(probs):
        return None
    row = probs[step]
    top = row.get("top_logprobs") or row.get("top_probs") or []
    out = []
    for x in top:
        lp = x.get("logprob")
        if lp is None and "prob" in x:
            p = max(float(x["prob"]), 1e-45)
            lp = math.log(p)
        out.append({
            "id": int(x["id"]),
            "logprob": float(lp),
            "token": x.get("token"),
        })
    return {
        "chosen_id": int(row.get("id")) if row.get("id") is not None else None,
        "chosen_logprob": float(row.get("logprob")) if row.get("logprob") is not None else None,
        "top": out,
    }


def dist_dict(step_probs):
    if not step_probs:
        return {}
    return {int(x["id"]): float(x["logprob"]) for x in step_probs["top"]}


def compare_top_probs(ref_step, test_step, topk=10):
    if not ref_step or not test_step:
        return {
            "top1_match": False,
            "topk_jaccard": None,
            "intersection_count": 0,
            "logprob_rmse_intersection": None,
            "reference_token_logprob_test": None,
            "reference_token_rank_test": None,
        }

    rr = ref_step["top"]
    tt = test_step["top"]
    ref_ids = [x["id"] for x in rr[:topk]]
    test_ids = [x["id"] for x in tt[:topk]]
    a, b = set(ref_ids), set(test_ids)

    ref_map = dist_dict(ref_step)
    test_map = dist_dict(test_step)
    inter = sorted(set(ref_map) & set(test_map))

    rmse = None
    if inter:
        sq = [(ref_map[k] - test_map[k]) ** 2 for k in inter]
        rmse = math.sqrt(sum(sq) / len(sq))

    ref_chosen = ref_step.get("chosen_id")
    rank_test = None
    lp_test = test_map.get(ref_chosen)
    for idx, x in enumerate(tt, 1):
        if x["id"] == ref_chosen:
            rank_test = idx
            break

    return {
        "top1_match": ref_step.get("chosen_id") == test_step.get("chosen_id"),
        "topk_jaccard": len(a & b) / len(a | b) if (a | b) else 1.0,
        "intersection_count": len(inter),
        "logprob_rmse_intersection": rmse,
        "reference_token_logprob_test": lp_test,
        "reference_token_rank_test": rank_test,
    }


def server_fingerprint(server: str):
    out = {}
    for path in ("/props", "/health"):
        try:
            out[path] = get_json(server, path)
        except Exception as exc:
            out[path] = {"error": str(exc)}
    try:
        out["lora_adapters"] = get_json(server, "/lora-adapters")
    except Exception as exc:
        out["lora_adapters"] = {"error": str(exc)}
    return out


def capture(args):
    probes = load_probes(args.probes)
    prefix_positions = sorted(set(int(x) for x in args.prefix_positions.split(",") if x.strip()))

    # Fail fast before running the whole suite.
    preview_prompt = apply_template(args.server, probes[0]["messages"])
    print("template preflight: OK (thinking disabled)")
    print("prompt preview:", repr(preview_prompt[:160]))

    result = {
        "mode": "official_reference",
        "server": args.server,
        "server_fingerprint": server_fingerprint(args.server),
        "generated_tokens": args.generate_tokens,
        "n_probs": args.n_probs,
        "prefix_positions_requested": prefix_positions,
        "probes": [],
    }

    for pi, p in enumerate(probes, 1):
        print(f"[{pi}/{len(probes)}] capture {p['id']}")
        prompt_text = apply_template(args.server, p["messages"])
        prompt_tokens = tokenize(args.server, prompt_text)

        # Initial continuation generation only needs token IDs.
        # Do NOT request per-token probability tables here: some llama-server
        # builds stall while serializing/sending a large non-streaming n_probs
        # response for multi-token generations.
        gen = completion(
            args.server,
            prompt_tokens,
            n_predict=args.generate_tokens,
            n_probs=0,
        )
        generated = [int(x) for x in gen.get("tokens", [])]
        gen_probs = gen.get("probs") or gen.get("completion_probabilities") or []
        print(f"    generated reference tokens: {len(generated)}")

        # Keep only positions that exist. Add final available position too.
        positions = [x for x in prefix_positions if x < max(1, len(generated))]
        if generated and (len(generated) - 1) not in positions:
            positions.append(len(generated) - 1)
        positions = sorted(set(positions))

        states = []
        for si, pos in enumerate(positions, 1):
            ctx = prompt_tokens + generated[:pos]
            one = completion(args.server, ctx, n_predict=1, n_probs=args.n_probs)
            sp = extract_step_probs(one, 0)
            reference_next = generated[pos] if pos < len(generated) else None
            states.append({
                "prefix_len": pos,
                "context_tokens": ctx,
                "context_sha256": canonical_hash(ctx),
                "reference_next_token": reference_next,
                "official_probs": sp,
            })
            print(f"    state {si}/{len(positions)} prefix={pos}")

        result["probes"].append({
            "id": p["id"],
            "messages": p["messages"],
            "tags": p.get("tags", []),
            "prompt_text": prompt_text,
            "prompt_tokens": prompt_tokens,
            "prompt_sha256": canonical_hash(prompt_tokens),
            "reference_content": gen.get("content", ""),
            "reference_tokens": generated,
            "states": states,
        })

        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print()
    print("Reference captured:", args.out)


def evaluate(args):
    ref = json.loads(args.reference.read_text(encoding="utf-8"))

    selected = set(args.probe or [])
    ref_probes = [
        p for p in ref["probes"]
        if not selected or p["id"] in selected
    ]
    if selected:
        found = {p["id"] for p in ref_probes}
        missing = sorted(selected - found)
        if missing:
            raise RuntimeError(f"Unknown probe id(s): {missing}")

    current_fp = server_fingerprint(args.server)

    # Resume from an existing partial result if requested.
    if args.resume and args.out.exists():
        result = json.loads(args.out.read_text(encoding="utf-8"))
        if result.get("label") != args.label:
            raise RuntimeError(
                f"Resume label mismatch: file={result.get('label')!r}, "
                f"requested={args.label!r}"
            )
        old_ref = result.get("reference_file")
        if old_ref is not None and Path(old_ref).name != args.reference.name:
            raise RuntimeError(
                f"Resume reference mismatch: file={old_ref!r}, "
                f"requested={str(args.reference)!r}"
            )
        result.pop("summary", None)
        result.setdefault("resume_server_fingerprints", [])
        result["resume_server_fingerprints"].append(current_fp)
        print(f"RESUME: loaded partial output {args.out}")
    else:
        result = {
            "mode": "teacher_forced_evaluation",
            "label": args.label,
            "server": args.server,
            "server_fingerprint": current_fp,
            "resume_server_fingerprints": [],
            "reference_file": str(args.reference),
            "probes": [],
        }

    # Existing completed rows, keyed by probe id and stable context identity.
    probe_out_by_id = {p["id"]: p for p in result.get("probes", [])}
    completed = set()
    for p in result.get("probes", []):
        for st in p.get("states", []):
            completed.add((
                p["id"],
                int(st["prefix_len"]),
                st.get("context_sha256"),
            ))

    def checkpoint():
        args.out.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    new_states = 0

    for pi, p in enumerate(ref_probes, 1):
        existing_probe = probe_out_by_id.get(p["id"])
        if existing_probe is None:
            existing_probe = {
                "id": p["id"],
                "tags": p.get("tags", []),
                "prompt_token_match": True,
                "states": [],
            }
            result["probes"].append(existing_probe)
            probe_out_by_id[p["id"]] = existing_probe

        done_here = sum(
            1 for st in p["states"]
            if (p["id"], int(st["prefix_len"]), st.get("context_sha256")) in completed
        )
        print(
            f"[{pi}/{len(ref_probes)}] evaluate {p['id']} "
            f"(already {done_here}/{len(p['states'])})"
        )

        for si, st in enumerate(p["states"], 1):
            key = (p["id"], int(st["prefix_len"]), st.get("context_sha256"))
            if key in completed:
                continue

            if args.max_new_states is not None and new_states >= args.max_new_states:
                checkpoint()
                print()
                print(
                    f"CHUNK COMPLETE: wrote {new_states} new states to {args.out}. "
                    "Restart llama-server if desired, then rerun with --resume."
                )
                return

            ctx = [int(x) for x in st["context_tokens"]]
            requested_n_probs = (
                args.n_probs if args.n_probs is not None else ref["n_probs"]
            )

            try:
                one = completion(
                    args.server,
                    ctx,
                    n_predict=1,
                    n_probs=requested_n_probs,
                    timeout=args.request_timeout,
                )
                test_probs = extract_step_probs(one, 0)

                # Some llama.cpp builds stop before serializing a probability row
                # when the greedy first token is EOG/EOS. Retry with EOG ignored.
                retried_ignore_eos = False
                if test_probs is None:
                    one = completion(
                        args.server,
                        ctx,
                        n_predict=1,
                        n_probs=requested_n_probs,
                        ignore_eos=True,
                        timeout=args.request_timeout,
                    )
                    test_probs = extract_step_probs(one, 0)
                    retried_ignore_eos = True

                cmp = compare_top_probs(
                    st["official_probs"], test_probs, topk=args.topk
                )

                official_teacher = st.get("reference_next_token")
                teacher_match = (
                    test_probs is not None
                    and test_probs.get("chosen_id") == official_teacher
                )

                row = {
                    "prefix_len": st["prefix_len"],
                    "context_sha256": st["context_sha256"],
                    "reference_next_token": official_teacher,
                    "test_probs": test_probs,
                    "requested_n_probs": requested_n_probs,
                    "retried_ignore_eos": retried_ignore_eos,
                    "teacher_token_match": teacher_match,
                    **cmp,
                }
                existing_probe["states"].append(row)
                completed.add(key)
                new_states += 1

                # Checkpoint EVERY state so a server crash loses at most one request.
                checkpoint()
                print(
                    f"    state {si}/{len(p['states'])} "
                    f"prefix={st['prefix_len']} saved"
                )

            except Exception as exc:
                checkpoint()
                print()
                print(
                    f"FAILED at probe={p['id']} prefix={st['prefix_len']}. "
                    f"Partial result is safely saved to {args.out}."
                )
                print(
                    "After restarting llama-server, rerun the same command "
                    "with --resume."
                )
                raise

    # Rebuild summary from all rows present in the output, including resumed rows.
    all_rows = []
    selected_ids = {p["id"] for p in ref_probes}
    for p in result["probes"]:
        if p["id"] in selected_ids:
            all_rows.extend(p.get("states", []))

    def vals(k):
        return [r[k] for r in all_rows if r.get(k) is not None]

    summary = {
        "label": args.label,
        "probe_count": len(ref_probes),
        "state_count": len(all_rows),
        "expected_state_count": sum(len(p["states"]) for p in ref_probes),
        "prompt_token_match_rate": 1.0,
        "teacher_token_match_rate": (
            sum(1 for r in all_rows if r.get("teacher_token_match"))
            / max(1, len(all_rows))
        ),
        "top1_match_rate": (
            sum(1 for r in all_rows if r.get("top1_match"))
            / max(1, len(all_rows))
        ),
        "topk_jaccard_mean": (
            statistics.mean(vals("topk_jaccard"))
            if vals("topk_jaccard") else None
        ),
        "topk_jaccard_median": (
            statistics.median(vals("topk_jaccard"))
            if vals("topk_jaccard") else None
        ),
        "logprob_rmse_intersection_mean": (
            statistics.mean(vals("logprob_rmse_intersection"))
            if vals("logprob_rmse_intersection") else None
        ),
        "reference_token_rank_test_mean": (
            statistics.mean(vals("reference_token_rank_test"))
            if vals("reference_token_rank_test") else None
        ),
    }
    result["summary"] = summary
    checkpoint()

    print()
    print("=== SUMMARY ===")
    for k, v in summary.items():
        print(f"{k}: {v}")
    print("output:", args.out)

def rebaseline(args):
    """
    Recompute Official reference probability distributions on EXACTLY the same
    token contexts stored in an existing trace.

    This is for precision-ablation experiments:
      Q5 Official trace contexts
          -> Official BF16 logits on same contexts
          -> Recovered BF16 / Base BF16 evaluated against those logits

    No chat template is rendered and no new continuation trajectory is generated.
    Therefore the contexts are held fixed across precision levels.
    """
    src = json.loads(args.reference.read_text(encoding="utf-8"))

    out = {
        "mode": "rebaselined_official_reference",
        "label": args.label,
        "server": args.server,
        "server_fingerprint": server_fingerprint(args.server),
        "source_reference_file": str(args.reference),
        "context_policy": "exact_token_ids_preserved_from_source_trace",
        "n_probs": args.n_probs,
        "probes": [],
    }

    state_count = 0

    for pi, p in enumerate(src["probes"], 1):
        print(f"[{pi}/{len(src['probes'])}] rebaseline {p['id']}")
        states = []

        for si, st in enumerate(p["states"], 1):
            ctx = [int(x) for x in st["context_tokens"]]

            one = completion(
                args.server,
                ctx,
                n_predict=1,
                n_probs=args.n_probs,
            )
            probs = extract_step_probs(one, 0)
            if not probs or probs.get("chosen_id") is None:
                raise RuntimeError(
                    f"{p['id']} prefix={st['prefix_len']}: no probability row returned"
                )

            # Preserve the old trajectory token for audit, but define the new
            # BF16 reference token as the BF16 Official argmax on this fixed context.
            new_ref = int(probs["chosen_id"])

            states.append({
                "prefix_len": int(st["prefix_len"]),
                "context_tokens": ctx,
                "context_sha256": st["context_sha256"],
                "source_reference_next_token": st.get("reference_next_token"),
                "reference_next_token": new_ref,
                "official_probs": probs,
            })
            state_count += 1
            print(
                f"    state {si}/{len(p['states'])} "
                f"prefix={st['prefix_len']} ref={new_ref}"
            )

        out["probes"].append({
            "id": p["id"],
            "messages": p.get("messages", []),
            "tags": p.get("tags", []),
            "prompt_text": p.get("prompt_text"),
            "prompt_tokens": p.get("prompt_tokens"),
            "prompt_sha256": p.get("prompt_sha256"),
            # These are retained only as provenance from the old trajectory.
            "source_reference_content": p.get("reference_content"),
            "source_reference_tokens": p.get("reference_tokens"),
            "states": states,
        })

        args.out.write_text(
            json.dumps(out, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    out["summary"] = {
        "label": args.label,
        "probe_count": len(out["probes"]),
        "state_count": state_count,
        "n_probs": args.n_probs,
        "context_policy": out["context_policy"],
    }
    args.out.write_text(
        json.dumps(out, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print()
    print("=== REBASELINE DONE ===")
    print("label:", args.label)
    print("probes:", len(out["probes"]))
    print("states:", state_count)
    print("output:", args.out)

def smoke(args):
    """One tiny request to verify HTTP transport before the full probe suite."""
    print("health:", get_json(args.server, "/health"))
    # Use the same endpoint style as the real experiment, but with a tiny prompt.
    r = completion(
        args.server,
        prompt_tokens=[2],
        n_predict=1,
        n_probs=4,
    )
    print("completion response received")
    print("content:", repr(r.get("content", "")))
    print("tokens:", r.get("tokens"))
    probs = r.get("completion_probabilities") or r.get("probs")
    print("prob rows:", len(probs or []))

def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("capture")
    c.add_argument("--server", default="http://127.0.0.1:8080")
    c.add_argument("--probes", required=True, type=Path)
    c.add_argument("--out", required=True, type=Path)
    c.add_argument("--generate-tokens", type=int, default=32)
    c.add_argument("--n-probs", type=int, default=32)
    c.add_argument(
        "--prefix-positions",
        default="0,1,2,4,8,16,31",
        help="Teacher-forced prefix lengths sampled from official continuation",
    )
    c.set_defaults(func=capture)

    e = sub.add_parser("evaluate")
    e.add_argument("--server", default="http://127.0.0.1:8080")
    e.add_argument("--reference", required=True, type=Path)
    e.add_argument("--label", required=True)
    e.add_argument("--out", required=True, type=Path)
    e.add_argument("--topk", type=int, default=10)
    e.add_argument(
        "--n-probs",
        type=int,
        default=None,
        help="Override probability window for evaluation; default uses reference n_probs",
    )
    e.add_argument(
        "--probe",
        action="append",
        default=[],
        help="Evaluate only this probe id; repeatable. Default: all probes.",
    )
    e.add_argument(
        "--resume",
        action="store_true",
        help="Resume an existing partial --out file and skip completed states.",
    )
    e.add_argument(
        "--request-timeout",
        type=int,
        default=120,
        help="Per /completion request timeout in seconds (default: 120).",
    )
    e.add_argument(
        "--max-new-states",
        type=int,
        default=None,
        help="Stop cleanly after N newly evaluated states; useful for chunking around server leaks.",
    )
    e.set_defaults(func=evaluate)

    t = sub.add_parser("smoke")
    t.add_argument("--server", default="http://127.0.0.1:8080")
    t.set_defaults(func=smoke)

    r = sub.add_parser("rebaseline")
    r.add_argument("--server", default="http://127.0.0.1:8080")
    r.add_argument("--reference", required=True, type=Path)
    r.add_argument("--label", default="official_bf16")
    r.add_argument("--out", required=True, type=Path)
    r.add_argument("--n-probs", type=int, default=32)
    r.set_defaults(func=rebaseline)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()