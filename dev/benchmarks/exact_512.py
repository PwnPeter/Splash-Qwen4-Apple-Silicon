"""One greedy AR witness, then independent speculative runs on the same token IDs."""

import argparse
import hashlib
import json
import re
import struct
import subprocess
import time
from array import array
from contextlib import closing
from pathlib import Path

from dev.benchmarks import chat_prompts
from server import protocol as wire
from server.runtime import GenerationRequest, MultiplexedRuntime

TOKENS = 512
BUDGET = 8 << 30


def parse_memory_bytes(spec):
    if isinstance(spec, int):
        if spec <= 0:
            raise ValueError(f"invalid memory budget: {spec}")
        return spec
    text = str(spec).strip().upper()
    suffixes = (("GIB", 1 << 30), ("GB", 1 << 30), ("G", 1 << 30), ("MIB", 1 << 20), ("MB", 1 << 20), ("M", 1 << 20))
    for suffix, unit in suffixes:
        if text.endswith(suffix):
            value = float(text[: -len(suffix)].strip())
            if value <= 0:
                raise ValueError(f"invalid memory budget: {spec}")
            return int(value * unit)
    value = int(text)
    if value <= 0:
        raise ValueError(f"invalid memory budget: {spec}")
    return value
PROMPTS = {
    "code_py": "Write Python implementations and tests for 40 sorting algorithms.",
    "prose_tech": "Write a numbered 80-part technical specification for a 64-bit RISC pipeline.",
    "math_step": "Derive the sum of the first n powers step by step for powers 1 through 20.",
    "json_struct": "Output a JSON array of 100 distinct cities with country, name and coordinates.",
}


def request(prompt, salt):
    frame = wire.RequestFrame(
        request_id=0,
        priority=wire.RequestPriority.NORMAL,
        absolute_deadline_unix_micros=0,
        remaining_deadline_micros=0,
        logical_max_output_tokens=TOKENS,
        prompt_tokens=array("I", prompt),
        sampling=wire.SamplingParameters(temperature=0),
        seed=42,
        constraint=wire.ConstraintMode.NONE,
        image_spans=(),
        score_tokens=(),
        generation_prompt_tokens=0,
        flags=wire.RequestFlag.IGNORE_END_OF_SEQUENCE,
        cache_salt=salt,
    )
    return GenerationRequest(
        frame, time.monotonic() + 1800, None, wire.request_fingerprint(frame)
    )


def capture(engine, mode, prompt, salt):
    ids = []

    def collect(call, event):
        if isinstance(event, wire.TokensEvent):
            ids.extend(event.tokens)

    done = engine.submit(request(prompt, salt), on_event=collect).result(timeout=1800)
    if (
        done.reason != wire.FinishReason.LENGTH
        or done.bounded
        or done.prompt_tokens != len(prompt)
        or done.completion_tokens != TOKENS
        or len(ids) != TOKENS
    ):
        raise ValueError(f"{mode} incomplete generation ({len(ids)} tokens)")
    if mode == "ar":
        if done.drafted_tokens or done.accepted_draft_tokens or done.draft_cycles:
            raise ValueError("the AR witness speculated")
    elif done.drafted_tokens <= 0 or done.draft_cycles <= 0:
        raise ValueError(f"{mode} never speculated")
    return ids, {
        "token_sha256": hashlib.sha256(struct.pack(f"<{TOKENS}I", *ids)).hexdigest(),
        "drafted_tokens": done.drafted_tokens,
        "accepted_draft_tokens": done.accepted_draft_tokens,
        "draft_cycles": done.draft_cycles,
        "decode_ms": done.decode_micros / 1000,
        "wall_ms": done.wall_micros / 1000,
    }


def checked_status(engine, max_memory=BUDGET):
    status = json.loads(engine.status().json)
    budget = status["memory_plan"]["budget"]
    if not status["ready"] or status["memory_pressure"] != "normal":
        raise ValueError("engine unready or under memory pressure")
    peak = status["memory_actual"]["peak_bytes"]
    if not 0 < peak <= budget["hard_budget_bytes"] <= max_memory:
        raise ValueError("invalid or exceeded memory budget")
    host = status["memory_governor"]["host_telemetry"]
    if not host or not 0 < host["phys_footprint_bytes"] <= max_memory:
        raise ValueError("missing or excessive engine footprint")
    if not budget["vision_weights_bytes"]:
        raise ValueError("vision weights missing")
    return status


def run(model, prompts, binary, mtp_binary=None, budget=BUDGET):
    modes = [
        ("ar", binary, ["--no-draft"]),
        ("dflash2_all", binary, ["--verify-rows", "all"]),
        ("dflash2_auto", binary, ["--verify-rows", "auto"]),
    ]
    if mtp_binary:
        modes.append(("mtp", mtp_binary, []))

    witness = {}
    report = {}
    for mode, executable, options in modes:
        command = [
            str(executable),
            "serve-native",
            str(model),
            "4096",
            str(budget),
            "0",
            "--max-concurrent-requests",
            "1",
            "--kv-format",
            "nvfp4",
            "--state-format",
            "bf16",
            "--expert-file-cache",
            "off",
            "--ple-file-cache",
            "off",
            *options,
        ]
        with closing(MultiplexedRuntime(command)) as engine:
            if not engine.wait_ready():
                raise RuntimeError(f"{mode} did not start")
            status = checked_status(engine, budget)
            if mode == "mtp":
                if status.get("draft_mode") != "mtp" or status["verify_rows"] in (
                    "one",
                    "ar",
                ):
                    raise ValueError("the candidate did not report native MTP")
            elif mode == "ar":
                if status["verify_rows"] not in ("one", "ar"):
                    raise ValueError("the engine did not enter ar")
            elif (
                status["verify_rows"] != mode.split("_")[-1]
                or status.get("draft_mode", "dflash2") != "dflash2"
            ):
                raise ValueError(f"the engine did not enter {mode}")
            identity = status["identity"]
            target = identity["kv"]["target_model_sha256"]
            if not re.fullmatch("[0-9a-f]{64}", target):
                raise ValueError("missing target fingerprint")
            if mode != "ar":
                reference = report["ar"]["identity"]
                if mode == "mtp":
                    # The peer's build and combined draft/target manifest can differ.
                    keys = reference["cache"].keys() - {
                        "build_id",
                        "loaded_model_layout_sha256",
                    }
                    same = identity["kv"] == reference["kv"] and all(
                        identity["cache"][k] == reference["cache"][k] for k in keys
                    )
                else:
                    same = identity == reference
                if not same:
                    raise ValueError("engine identity changed since the AR witness")
            result = report[mode] = {"identity": identity, "prompts": {}}
            for salt, (name, prompt) in enumerate(prompts.items(), 1):
                ids, sample = capture(engine, mode, prompt, salt)
                after = checked_status(engine, budget)
                sample["metal_peak_bytes"] = after["memory_actual"]["peak_bytes"]
                sample["footprint_bytes"] = after["memory_governor"]["host_telemetry"][
                    "phys_footprint_bytes"
                ]
                result["prompts"][name] = sample
                if mode == "ar":
                    witness[name] = ids
                else:
                    diffs = [i for i, t in enumerate(ids) if t != witness[name][i]]
                    sample["diffs_vs_ar"] = len(diffs)
                    sample["first_diff"] = diffs[0] if diffs else None
    return report


def differences(report):
    return sum(
        sample["diffs_vs_ar"]
        for mode, result in report.items()
        if mode != "ar"
        for sample in result["prompts"].values()
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="prepared Qwen4 model with vision")
    parser.add_argument("--binary", type=Path, default=Path("build/splash"))
    parser.add_argument(
        "--mtp-binary", type=Path, help="native peer reporting draft_mode=mtp"
    )
    parser.add_argument(
        "--max-memory",
        default="8G",
        help="engine memory budget in bytes or G/M suffix (default: 8G; e.g. 10G for 100K runs)",
    )
    args = parser.parse_args()
    if (
        subprocess.check_output(
            ["sysctl", "-n", "kern.memorystatus_vm_pressure_level"]
        ).strip()
        != b"1"
    ):
        raise SystemExit("memory pressure is not normal")
    tokenizer = chat_prompts.model_tokenizer(args.model)
    prompts = {
        name: chat_prompts.render(tokenizer, text) for name, text in PROMPTS.items()
    }
    report = run(args.model, prompts, args.binary, args.mtp_binary, budget=parse_memory_bytes(args.max_memory))
    print(json.dumps(report, indent=2))
    if count := differences(report):
        raise SystemExit(f"EXACT_512 failed with {count} token differences")


if __name__ == "__main__":
    main()
