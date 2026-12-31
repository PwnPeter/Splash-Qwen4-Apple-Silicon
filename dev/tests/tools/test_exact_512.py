import json
import unittest
from unittest.mock import patch

from dev.benchmarks import exact_512 as exact
from server import protocol as wire


class Peer:
    """Synthetic native events, with the drafter selected by the command alone."""

    def __init__(self, command):
        self.command = command
        self.mode = (
            "ar"
            if "--no-draft" in command
            else "mtp"
            if command[0] == "mtp"
            else command[-1]
        )
        self.status_fields = {
            "identity": {
                "kv": {"target_model_sha256": "a" * 64},
                "cache": {"build_id": "w3", "activations": "auto"},
            },
            "ready": True,
            "memory_pressure": "normal",
            "memory_actual": {"peak_bytes": exact.BUDGET},
            "memory_governor": {
                "host_telemetry": {"phys_footprint_bytes": exact.BUDGET}
            },
            "memory_plan": {
                "budget": {"hard_budget_bytes": exact.BUDGET, "vision_weights_bytes": 1}
            },
            "verify_rows": "auto"
            if self.mode == "mtp"
            else "one"
            if self.mode == "ar"
            else self.mode,
            "draft_mode": "mtp" if self.mode == "mtp" else "dflash2",
        }
        self.drafts = 0 if self.mode == "ar" else 310
        self.ids = list(range(512))
        self.frames = []
        self.closed = False

    def wait_ready(self):
        return True

    def status(self):
        return wire.StatusJsonEvent(1, json.dumps(self.status_fields).encode())

    def submit(self, request, on_event):
        self.frames.append(request.frame)
        on_event(self, wire.TokensEvent(1, 0, (request.frame.prompt_tokens[-1],)))
        on_event(self, wire.TokensEvent(1, 1, tuple(self.ids[1:])))
        return self

    def result(self, timeout):
        return wire.DoneEvent(
            1,
            wire.FinishReason.LENGTH,
            2,
            len(self.ids),
            0,
            1000,
            1000,
            (),
            drafted_tokens=self.drafts,
            draft_cycles=int(bool(self.drafts)),
        )

    def close(self):
        self.closed = True


class Exact512(unittest.TestCase):
    def run_peers(self, change=lambda peer: None):
        peers = []

        def start(command):
            if peers:
                self.assertTrue(peers[-1].closed)
            peer = Peer(command)
            peers.append(peer)
            change(peer)
            return peer

        prompts = {name: [42, i] for i, name in enumerate(exact.PROMPTS)}
        with patch.object(exact, "MultiplexedRuntime", start):
            report = exact.run("model", prompts, "splash", "mtp")
        self.assertEqual([p.mode for p in peers], ["ar", "all", "auto", "mtp"])
        self.assertTrue(peers[-1].closed)
        for peer in peers:
            self.assertEqual(peer.frames, peers[0].frames)
            self.assertEqual(len(peer.frames), 4)
            self.assertEqual(peer.frames[0].logical_max_output_tokens, 512)
            self.assertEqual(peer.frames[0].sampling.temperature, 0)
            for flag in ("--ple-file-cache", "--expert-file-cache"):
                self.assertEqual(peer.command[peer.command.index(flag) + 1], "off")
        return report

    def test_every_candidate_uses_the_ar_witness(self):
        def change(peer):
            if peer.mode != "ar":
                peer.ids[511] += 1  # All speculative peers agree with one another.

        report = self.run_peers(change)
        for mode in ("dflash2_all", "dflash2_auto", "mtp"):
            for sample in report[mode]["prompts"].values():
                self.assertEqual(sample["diffs_vs_ar"], 1)
                self.assertEqual(sample["first_diff"], 511)

    def test_rejects_missing_or_aliased_evidence(self):
        for mode, change, error in (
            ("ar", lambda p: setattr(p, "drafts", 1), "witness speculated"),
            ("auto", lambda p: setattr(p, "drafts", 0), "never speculated"),
            ("all", lambda p: p.ids.pop(), "incomplete"),
            (
                "ar",
                lambda p: p.status_fields["memory_governor"].update(
                    host_telemetry=None
                ),
                "footprint",
            ),
            ("ar", lambda p: p.status_fields.update(verify_rows="all"), "enter ar"),
            (
                "auto",
                lambda p: p.status_fields.update(draft_mode="mtp"),
                "enter dflash2_auto",
            ),
            (
                "mtp",
                lambda p: p.status_fields.update(draft_mode="dflash2"),
                "native MTP",
            ),
            (
                "mtp",
                lambda p: p.status_fields["identity"]["kv"].update(
                    target_model_sha256="b" * 64
                ),
                "identity",
            ),
            (
                "mtp",
                lambda p: p.status_fields["identity"]["cache"].update(
                    activations="bf16"
                ),
                "identity",
            ),
            (
                "auto",
                lambda p: p.status_fields.update(memory_pressure="warning"),
                "pressure",
            ),
            (
                "auto",
                lambda p: p.status_fields["memory_actual"].update(
                    peak_bytes=exact.BUDGET + 1
                ),
                "budget",
            ),
            (
                "all",
                lambda p: p.status_fields["memory_plan"]["budget"].update(
                    vision_weights_bytes=0
                ),
                "vision",
            ),
        ):
            with (
                self.subTest(mode=mode, error=error),
                self.assertRaisesRegex(ValueError, error),
            ):
                self.run_peers(lambda peer: change(peer) if peer.mode == mode else None)

    def test_auto_alone_can_fail_the_gate(self):
        def change(peer):
            if peer.mode == "auto":
                peer.ids[256] += 1

        self.assertEqual(exact.differences(self.run_peers(change)), len(exact.PROMPTS))

    def test_exact(self):
        report = self.run_peers()
        self.assertEqual(exact.differences(report), 0)
        for result in report.values():
            for name, sample in result["prompts"].items():
                self.assertEqual(
                    sample["token_sha256"],
                    report["ar"]["prompts"][name]["token_sha256"],
                )

    def test_max_memory_override(self):
        self.assertEqual(exact.BUDGET, 8 << 30)
        self.assertEqual(exact.parse_memory_bytes("10G"), 10 << 30)
        self.assertEqual(exact.parse_memory_bytes("8GiB"), 8 << 30)
        self.assertEqual(exact.parse_memory_bytes(str(8 << 30)), 8 << 30)
        with self.assertRaises(ValueError):
            exact.parse_memory_bytes("0G")
        seen = []

        def start(command):
            peer = Peer(command)
            custom = 8 << 30
            peer.status_fields["memory_actual"]["peak_bytes"] = custom
            peer.status_fields["memory_governor"]["host_telemetry"]["phys_footprint_bytes"] = custom
            peer.status_fields["memory_plan"]["budget"]["hard_budget_bytes"] = custom
            seen.append(command)
            return peer

        prompts = {name: [42, i] for i, name in enumerate(exact.PROMPTS)}
        with patch.object(exact, "MultiplexedRuntime", start):
            exact.run("model", prompts, "splash", budget=8 << 30)
        self.assertTrue(all(cmd[4] == str(8 << 30) for cmd in seen))
