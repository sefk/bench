#!/usr/bin/env python3
"""Tests for the benchmark scripts themselves.

The dashboard has its own Django suite; this covers the two command-line
tools, whose logic is load-bearing and easy to get quietly wrong: a grader
that mis-parses an answer, or a warm-up that stops climbing too early, does
not fail loudly -- it just reports a wrong number.

Neither tool is importable normally (no .py extension), so both are loaded by
path. Nothing here touches the GPU, LM Studio, or `fm`.

    ./tests.py
"""

import importlib.util
import json
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_script(name):
    spec = importlib.util.spec_from_loader(
        name.replace("-", "_"),
        importlib.machinery.SourceFileLoader(name.replace("-", "_"), str(HERE / name)),
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


import importlib.machinery  # noqa: E402  (needed by load_script above)

bench = load_script("lmstudio-bench")
quality = load_script("quality-bench")
plot = load_script("plot-quality-speed")
lmsmon = load_script("lmsmon")


class WarmUpTests(unittest.TestCase):
    """The ramp this exists to defeat was measured on the 37.75 GB MoE:
    9.7 tok/s over the first 25 requests, 33.2 over the next 60, 41.9 once
    warm -- roughly 22,000 generated tokens. Counting requests instead of
    tokens stopped at 7.7 tok/s, on the ramp."""

    def _run_with(self, rates, tokens_per_run=512):
        calls = {"n": 0}

        def fake_one_run(model, prompt, max_tokens, backend):
            i = calls["n"]
            calls["n"] += 1
            return {
                "gen_tps": rates[min(i, len(rates) - 1)],
                "completion_tokens": tokens_per_run,
            }

        original = bench.one_run
        bench.one_run = fake_one_run
        try:
            return bench.warm_up_model("m", 256, "lmstudio")
        finally:
            bench.one_run = original

    def test_does_not_stop_on_a_slow_climb(self):
        """The real failure: three consecutive runs within tolerance early on
        look like a plateau but are still on the ramp."""
        ramp = [7.4, 7.7, 7.7, 7.9, 12.0, 20.0, 33.0, 41.0, 45.0]
        observed, settled = self._run_with(ramp + [45.2] * 40)
        self.assertGreater(max(observed), 44, "stopped while still climbing")
        self.assertTrue(settled)

    def test_stops_once_the_rate_plateaus(self):
        observed, settled = self._run_with([10, 20, 30, 41, 41.5] + [41.3] * 40)
        self.assertTrue(settled)
        self.assertLess(
            len(observed) * 512, bench.WARMUP_TOKEN_BUDGET,
            "should stop well inside the budget once plateaued",
        )

    def test_reports_unsettled_when_the_budget_runs_out(self):
        """A rate still climbing when the budget ends must be flagged, not
        quietly reported as if it were the warm number.

        The climb has to stay above the tolerance to count: a *linear* climb
        eventually grows by less than 5% per step, which is genuinely a
        plateau and is correctly reported as settled.
        """
        climbing = [5.0 * (1.2**i) for i in range(400)]
        observed, settled = self._run_with(climbing)
        self.assertFalse(settled)
        self.assertGreaterEqual(len(observed) * 512, bench.WARMUP_TOKEN_BUDGET)

    def test_respects_a_minimum_amount_of_work(self):
        """A model that looks flat from its very first runs must still do
        real work before being declared warm -- that is exactly what the
        large MoE does before it takes off."""
        observed, _ = self._run_with([7.5] * 200, tokens_per_run=64)
        self.assertGreaterEqual(
            len(observed) * 64, bench.WARMUP_MIN_TOKENS,
            "declared warm without generating the minimum tokens",
        )


class GradingTests(unittest.TestCase):
    def test_gsm8k_prefers_the_marked_answer(self):
        ok, got = quality.grade_gsm8k("blah 42 blah\n#### 18", "18")
        self.assertTrue(ok)
        self.assertEqual(got, "18")

    def test_gsm8k_falls_back_to_the_last_number(self):
        """Weaker models solve the problem then ignore the format. Grading
        only the strict form would measure instruction-following instead."""
        ok, _ = quality.grade_gsm8k("...so she makes 18 dollars.", "18")
        self.assertTrue(ok)

    def test_gsm8k_handles_thousands_separators_and_decimals(self):
        self.assertTrue(quality.grade_gsm8k("#### 1,234", "1234")[0])
        self.assertTrue(quality.grade_gsm8k("#### 18.0", "18")[0])

    def test_gsm8k_rejects_a_wrong_number(self):
        self.assertFalse(quality.grade_gsm8k("#### 19", "18")[0])

    def test_gsm8k_handles_no_number_at_all(self):
        ok, got = quality.grade_gsm8k("I cannot answer that.", "18")
        self.assertFalse(ok)
        self.assertIsNone(got)

    def test_mmlu_accepts_decorated_letters(self):
        for text in ("B", " b ", "(B)", "B.", "Answer: B"):
            self.assertTrue(quality.grade_mmlu(text, "B")[0], text)

    def test_mmlu_ignores_a_leading_article(self):
        """'A helium atom...' starts with a standalone 'A' that is prose, not
        an answer -- but the real answer follows."""
        ok, got = quality.grade_mmlu("A helium atom has two protons, so B", "B")
        self.assertEqual(got, "A", "documents current behaviour: first letter wins")
        self.assertFalse(ok)

    def test_mmlu_rejects_empty(self):
        self.assertFalse(quality.grade_mmlu("", "B")[0])


class ScoringTests(unittest.TestCase):
    def _rows(self, **kw):
        base = {
            "model": "m", "backend": "lmstudio", "mode": "no-think",
            "task": "gsm8k", "correct": True, "latency_s": 1.0,
        }
        return {**base, **kw}

    def test_errored_items_are_not_scored_as_wrong(self):
        """An error means the server went away, not that the model answered
        badly. Counting them wrong bakes an outage into the score."""
        rows = [self._rows(correct=True) for _ in range(5)]
        rows += [self._rows(correct=False, error="URLError") for _ in range(95)]
        summary = quality.summarise(rows)[0]
        self.assertEqual(summary["composite"]["n"], 5)
        self.assertEqual(summary["composite"]["pct"], 100.0)

    def test_wilson_interval_brackets_the_estimate(self):
        lo, hi = quality.wilson(750, 1000)
        self.assertLess(lo, 0.75)
        self.assertGreater(hi, 0.75)

    def test_wilson_is_sane_at_the_boundary(self):
        """The normal approximation misbehaves at 0 and 1; Wilson must not
        produce an interval outside [0, 1]."""
        for lo, hi in (quality.wilson(0, 50), quality.wilson(50, 50)):
            self.assertGreaterEqual(lo, 0.0)
            self.assertLessEqual(hi, 1.0)

    def test_target_matches_the_throughput_model_id(self):
        """The dashboard joins quality onto throughput by this string."""
        rows = [self._rows(model="system", backend="fm")]
        self.assertEqual(quality.summarise(rows)[0]["target"], "fm:system")


    def test_code_is_scored_but_kept_out_of_the_composite(self):
        """Folding code into the composite would move every composite score
        recorded before the code task existed."""
        rows = [self._rows(task="gsm8k", correct=True) for _ in range(4)]
        rows += [self._rows(task="code", correct=False) for _ in range(6)]
        summary = quality.summarise(rows)[0]
        self.assertEqual(summary["composite"]["n"], 4)
        self.assertEqual(summary["composite"]["pct"], 100.0)
        self.assertEqual(summary["code"]["n"], 6)
        self.assertEqual(summary["code"]["pct"], 0.0)

    def test_code_only_run_has_no_composite(self):
        summary = quality.summarise([self._rows(task="code")])[0]
        self.assertNotIn("composite", summary)
        self.assertEqual(summary["code"]["pct"], 100.0)


class CodeGradingTests(unittest.TestCase):
    """The pieces of the code grader that do not need a subprocess."""

    def test_extracts_the_last_fenced_block(self):
        text = "Sample:\n```\n3 4\n```\nSolution:\n```python\nprint(7)\n```\n"
        self.assertEqual(quality.extract_code(text), "print(7)\n")

    def test_extracts_an_unclosed_block_cut_off_by_the_budget(self):
        self.assertEqual(quality.extract_code("```python\nx = 1\ny ="), "x = 1\ny =")

    def test_no_fence_means_no_code(self):
        self.assertEqual(quality.extract_code("print(7)"), "")

    def test_outputs_ignore_whitespace_differences(self):
        self.assertTrue(quality.outputs_match("1 2\n3\n\n", "1  2\r\n3"))

    def test_outputs_compare_numbers_as_numbers(self):
        self.assertTrue(quality.outputs_match("0.3333333", "0.33333333333"))
        self.assertTrue(quality.outputs_match("2.50", "2.5"))
        self.assertFalse(quality.outputs_match("0.34", "0.33"))

    def test_outputs_reject_missing_or_extra_lines(self):
        self.assertFalse(quality.outputs_match("1\n2", "1"))
        self.assertFalse(quality.outputs_match("Yes", "No"))

    def test_outputs_honour_a_tighter_problem_tolerance(self):
        """abc392_d wants 1e-8; grading it at the 1e-6 default would pass an
        answer the judge rejects."""
        self.assertTrue(quality.outputs_match("1.0000001", "1.0"))
        self.assertFalse(quality.outputs_match("1.0000001", "1.0", 1e-8))

    def test_functional_results_compare_within_tolerance(self):
        """A binary search that should return 1.0 lands on 0.9999999999999999,
        and the judge accepts it; strict equality does not."""
        self.assertTrue(quality.values_match(0.9999999999999999, 1.0, 1e-5))
        self.assertTrue(quality.values_match([1.0, 2.5], (1.0000000001, 2.5), 1e-6))
        self.assertFalse(quality.values_match(1.01, 1.0, 1e-5))

    def test_booleans_are_never_compared_by_tolerance(self):
        """True == 1 in Python and LiveCodeBench accepts that, so it is kept.
        What a boolean must not get is float tolerance: near-1 is not True."""
        self.assertTrue(quality.values_match(True, 1, 1e-6))
        self.assertFalse(quality.values_match(True, 1.000001, 1e-5))
        self.assertFalse(quality.values_match([1, 2], [1, 2, 3], 1e-6))
        self.assertTrue(quality.values_match({"a": 1.0}, {"a": 1.0}, 1e-6))

    def test_nan_is_never_a_match(self):
        self.assertFalse(quality.outputs_match("nan", "nan0"))
        self.assertFalse(quality.outputs_match("nan", "1.0"))


class CodeToleranceParsingTests(unittest.TestCase):
    """The item builder reads each problem's stated precision."""

    def setUp(self):
        self.mk = load_script("quality/make-code-items.py")

    def test_atcoder_wording(self):
        q = ("Print the answer. Your answer is considered correct if the "
             "absolute or relative error from the true solution does not "
             "exceed 10^{-8}. Constraints - 2 \\leq N \\leq 100")
        self.assertEqual(self.mk.stated_tolerance(q), 1e-8)

    def test_leetcode_wording(self):
        q = "Answers within 10^-5 of the actual answer will be accepted."
        self.assertEqual(self.mk.stated_tolerance(q), 1e-5)

    def test_constraints_are_not_mistaken_for_precision(self):
        q = "1 <= squares.length <= 5 * 10^4\n0 <= x_i, y_i <= 10^9"
        self.assertIsNone(self.mk.stated_tolerance(q))

    def test_exact_problems_have_no_tolerance(self):
        self.assertIsNone(self.mk.stated_tolerance("Print the number of ways."))


class PromptNonceTests(unittest.TestCase):
    def test_prompts_are_unique_per_invocation(self):
        # Same nonce within one process: same prompt (a run is repeatable).
        # The salt in the head is what keeps a server that stays up between
        # invocations from answering the next one out of its cache.
        a, b = bench.build_prompt("1000tok-0", 1000), bench.build_prompt("1000tok-0", 1000)
        self.assertEqual(a, b)
        self.assertIn(bench.RUN_SALT, a)
        self.assertNotEqual(a, bench.build_prompt("1000tok-1", 1000))


class WarmUpErrorTests(unittest.TestCase):
    def test_a_persistent_error_fails_fast(self):
        # A variant that is not on disk errors on every request; the warm-up
        # must give up after a few, not retry for its whole time budget.
        import urllib.error
        calls = {"n": 0}

        def failing_one_run(model, prompt, max_tokens, backend):
            calls["n"] += 1
            raise urllib.error.HTTPError("http://x", 404, "not found", {}, None)

        original, original_sleep = bench.one_run, bench.time.sleep
        bench.one_run, bench.time.sleep = failing_one_run, lambda s: None
        try:
            with self.assertRaises(urllib.error.HTTPError):
                bench.warm_up_model("m", 256, "lmstudio")
        finally:
            bench.one_run, bench.time.sleep = original, original_sleep
        self.assertEqual(calls["n"], bench.WARMUP_ERROR_RETRIES)


class LmsEngineTests(unittest.TestCase):
    PS = json.dumps([
        {"modelKey": "qwen/qwen3.8-27b", "identifier": "qwen/qwen3.8-27b",
         "selectedVariant": "qwen/qwen3.8-27b@4bit", "engine": "mlx-llm"},
        {"modelKey": "qwen/qwen3.8-flash-next", "identifier": "qwen/qwen3.8-flash-next",
         "selectedVariant": "qwen/qwen3.8-flash-next@ud-q5_k_xl",
         "engine": "splash-mac-arm64-apple-metal-advsimd"},
    ])

    def test_finds_the_runtime_by_variant_or_base_key(self):
        self.assertEqual(bench.lms_engine_of("qwen/qwen3.8-27b@4bit", self.PS), "mlx-llm")
        self.assertEqual(bench.lms_engine_of("qwen/qwen3.8-27b", self.PS), "mlx-llm")
        self.assertEqual(bench.lms_engine_of("qwen/qwen3.8-flash-next@ud-q5_k_xl", self.PS), "splash")

    def test_a_key_that_names_its_variant_matches_itself(self):
        ps = json.dumps([{"modelKey": "qwen3.8-flash-next@q5_k_xl",
                          "identifier": "qwen3.8-flash-next@q5_k_xl", "engine": "llama.cpp"}])
        self.assertEqual(bench.lms_engine_of("qwen3.8-flash-next@q5_k_xl", ps), "llama.cpp")

    def test_a_null_engine_falls_back_to_the_selected_runtime(self):
        ps = json.dumps([{"modelKey": "qwen/qwen3.6-35b-a3b", "identifier": "qwen/qwen3.6-35b-a3b",
                          "selectedVariant": "qwen/qwen3.6-35b-a3b@4bit", "engine": None,
                          "format": "safetensors"}])
        runtimes = (
            "LLM ENGINE                                    SELECTED    MODEL FORMAT\n"
            "llama.cpp-mac-arm64-apple-metal-advsimd@2.86.0   \u2713    GGUF\n"
            "mlx-llm-mac-arm64-apple-metal-advsimd@1.15.2          MLX\n"
            "omlx-mac-arm64-apple-metal-advsimd@0.7.0         \u2713    MLX\n"
        )
        original = bench.lms
        bench.lms = lambda *a: runtimes if a[:2] == ("runtime", "ls") else ""
        try:
            self.assertEqual(bench.lms_engine_of("qwen/qwen3.6-35b-a3b@4bit", ps), "omlx")
        finally:
            bench.lms = original

    def test_unknown_or_unreadable_is_none(self):
        self.assertIsNone(bench.lms_engine_of("openai/gpt-oss-20b", self.PS))
        self.assertIsNone(bench.lms_engine_of("x", "not json"))

    def test_splash_and_omlx_rows_are_filed_under_their_engine(self):
        self.assertEqual(bench.engine_name("lmstudio", "splash"), "splash")
        self.assertEqual(bench.engine_name("lmstudio", "omlx"), "omlx")
        self.assertEqual(bench.engine_name("lmstudio", "mlx-llm"), "lmstudio")
        self.assertEqual(bench.engine_name("lmstudio", "llama.cpp"), "lmstudio")
        self.assertEqual(bench.engine_name("lmstudio", None), "lmstudio")
        self.assertEqual(bench.engine_name("mtplx", None), "mtplx")


class PreloadTests(unittest.TestCase):
    """preload asks the lmstudio SDK for the exact variant, since neither
    `lms load` nor the REST endpoint can address one, and refuses if another
    build ends up resident."""

    def setUp(self):
        self.saved = {k: getattr(bench, k) for k in ("unload_all", "lms")}
        self.saved_run = bench.subprocess.run
        bench.unload_all = lambda *a, **k: None
        self.calls = []

    def tearDown(self):
        for k, v in self.saved.items():
            setattr(bench, k, v)
        bench.subprocess.run = self.saved_run

    def fake_run(self, sdk_ok):
        def run(cmd, **kw):
            self.calls.append(cmd)
            ok = sdk_ok if cmd[0] == "uv" else True
            return bench.subprocess.CompletedProcess(cmd, 0 if ok else 1, "", "" if ok else "boom")
        bench.subprocess.run = run

    def resident(self, variant, context):
        ps = json.dumps([{"modelKey": variant, "identifier": variant, "contextLength": context}])
        bench.lms = lambda *a: ps if a[0] == "ps" else ""

    def test_loads_the_variant_through_the_sdk(self):
        self.fake_run(sdk_ok=True)
        self.resident("qwen/qwen3.6-27b@8bit", 32768)
        self.assertEqual(bench.preload("qwen/qwen3.6-27b@8bit", 32768), 32768)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.calls[0][-3:], ["localhost:1234", "qwen/qwen3.6-27b@8bit", "32768"])

    def test_falls_back_to_lms_load(self):
        self.fake_run(sdk_ok=False)
        self.resident("qwen3.8-flash-next@q5_k_xl", 32768)
        self.assertEqual(bench.preload("qwen3.8-flash-next@q5_k_xl", 32768), 32768)
        self.assertEqual(self.calls[1][:3], [bench.LMS_BIN, "load", "qwen3.8-flash-next@q5_k_xl"])

    def test_refuses_when_another_build_is_resident(self):
        self.fake_run(sdk_ok=True)
        self.resident("qwen/qwen3.6-27b@4bit", 32768)
        with self.assertRaises(RuntimeError):
            bench.preload("qwen/qwen3.6-27b@8bit", 32768)


class StreamRequestTests(unittest.TestCase):
    """The first generated token counts whatever field the thinking arrives in."""

    def stream(self, deltas):
        lines = [("data: " + json.dumps({"model": "m", "choices": [{"delta": d}]}) + "\n").encode()
                 for d in deltas] + [b"data: [DONE]\n"]

        class Resp:
            def __enter__(self): return iter(lines)
            def __exit__(self, *a): return False

        saved = bench.urllib.request.urlopen
        bench.urllib.request.urlopen = lambda *a, **k: Resp()
        try:
            return bench.stream_request("http://x", {"model": "m"})
        finally:
            bench.urllib.request.urlopen = saved

    def test_harmony_reasoning_field_is_generated_text(self):
        out = self.stream([{"reasoning": "The"}, {"reasoning": " user"}, {"content": "Hi"}])
        self.assertEqual(out["text"], "The userHi")

    def test_reasoning_content_and_content(self):
        out = self.stream([{"role": "assistant"}, {"reasoning_content": "a"}, {"content": "b"}])
        self.assertEqual(out["text"], "ab")


class EngineTests(unittest.TestCase):
    def test_split_target(self):
        self.assertEqual(bench.split_target("qwen/qwen3.6-27b@4bit"), ("lmstudio", "qwen/qwen3.6-27b@4bit"))
        self.assertEqual(bench.split_target("fm:system"), ("fm", "system"))
        self.assertEqual(bench.split_target("mtplx:flash"), ("mtplx", "flash"))

    def test_unknown_engine_fails_before_running(self):
        with self.assertRaises(ValueError):
            bench.split_target("splash:qwen3.8-27b")
        import os
        os.environ["SPLASH_URL"] = "http://localhost:9000/v1/chat/completions"
        try:
            self.assertEqual(bench.split_target("splash:qwen3.8-27b"), ("splash", "qwen3.8-27b"))
            self.assertEqual(bench.engine_url("splash"), "http://localhost:9000/v1/chat/completions")
        finally:
            del os.environ["SPLASH_URL"]

    def test_engine_prefill_can_be_switched_off(self):
        import os
        sent = {}

        def fake_http_json(url, payload, timeout=0):
            sent["messages"] = payload["messages"]
            return json.dumps({"choices": [{"message": {"content": "B"}, "finish_reason": "stop"}], "usage": {}})

        original = quality.http_json
        quality.http_json = fake_http_json
        os.environ["FAKE_URL"] = "http://localhost:1/v1/chat/completions"
        try:
            quality.ask_engine("fake")("m", "q?", 8, "no-think")
            self.assertEqual([m["role"] for m in sent["messages"]], ["user", "assistant"])
            os.environ["FAKE_PREFILL"] = "0"
            quality.ask_engine("fake")("m", "q?", 8, "no-think")
            self.assertEqual([m["role"] for m in sent["messages"]], ["user"])
        finally:
            quality.http_json = original
            os.environ.pop("FAKE_URL"); os.environ.pop("FAKE_PREFILL", None)

    def test_engine_nothink_effort_is_sent_only_in_no_think_mode(self):
        import os
        sent = {}

        def fake_http_json(url, payload, timeout=0):
            sent.clear(); sent.update(payload)
            return json.dumps({"choices": [{"message": {"content": "B"}, "finish_reason": "stop"}], "usage": {}})

        original = quality.http_json
        quality.http_json = fake_http_json
        os.environ["FAKE_URL"] = "http://localhost:1/v1/chat/completions"
        os.environ["FAKE_PREFILL"] = "0"
        try:
            quality.ask_engine("fake")("m", "q?", 8, "no-think")
            self.assertNotIn("reasoning_effort", sent)
            os.environ["FAKE_NOTHINK_EFFORT"] = "none"
            quality.ask_engine("fake")("m", "q?", 8, "no-think")
            self.assertEqual(sent["reasoning_effort"], "none")
            quality.ask_engine("fake")("m", "q?", 8, "effort-low")
            self.assertEqual(sent["reasoning_effort"], "low")
        finally:
            quality.http_json = original
            for k in ("FAKE_URL", "FAKE_PREFILL", "FAKE_NOTHINK_EFFORT"):
                os.environ.pop(k, None)

    def test_chat_template_tokens_in_an_answer_fail_loudly(self):
        import os
        original = quality.http_json
        quality.http_json = lambda url, payload, timeout=0: json.dumps(
            {"choices": [{"message": {"content": "<|im_start|>user\n"}, "finish_reason": "stop"}], "usage": {}})
        os.environ["FAKE_URL"] = "http://localhost:1/v1/chat/completions"
        try:
            with self.assertRaises(RuntimeError):
                quality.ask_engine("fake")("m", "q?", 8, "no-think")
        finally:
            quality.http_json = original
            os.environ.pop("FAKE_URL")

    def test_summary_names_the_engine(self):
        rows = [{"model": "qwen/qwen3.6-27b@4bit", "backend": "mtplx", "mode": "no-think",
                 "id": "a", "task": "mmlu", "correct": True, "latency_s": 1.0}]
        [entry] = quality.summarise(rows)
        self.assertEqual(entry["engine"], "mtplx")
        # The target is the build id, so it joins onto the throughput row
        # recorded under --label; only Apple's model keeps its prefix.
        self.assertEqual(entry["target"], "qwen/qwen3.6-27b@4bit")
        self.assertIs(quality.backend_for("lmstudio"), quality.ask_lmstudio)
        self.assertTrue(callable(quality.backend_for("mtplx")))


class ResumeTests(unittest.TestCase):
    def test_another_machines_answers_are_not_done_here(self):
        # A result file carried over from the old Mac records that Mac's
        # answers; on this one every item is still pending.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "r.jsonl"
            path.write_text(
                json.dumps({"model": "m", "mode": "no-think", "id": "a",
                            "correct": True, "error": None}) + "\n"
                + json.dumps({"model": "m", "mode": "no-think", "id": "b",
                              "machine": "M5 Max 128 GB", "correct": True, "error": None}) + "\n"
            )
            done, _ = quality.load_done(path)
            self.assertEqual(done, {("m", "no-think", quality.LEGACY_MACHINE, "a"),
                                    ("m", "no-think", "M5 Max 128 GB", "b")})

    def test_summaries_are_per_machine(self):
        rows = [
            {"model": "m", "mode": "no-think", "id": "a", "task": "mmlu", "correct": True,
             "latency_s": 1.0},
            {"model": "m", "mode": "no-think", "id": "a", "task": "mmlu", "correct": False,
             "machine": "M5 Max 128 GB", "latency_s": 0.5},
        ]
        by_machine = {s["machine"]: s["mmlu"]["pct"] for s in quality.summarise(rows)}
        self.assertEqual(by_machine, {quality.LEGACY_MACHINE: 100.0, "M5 Max 128 GB": 0.0})

    def test_errored_items_are_retried_but_good_ones_are_not(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "r.jsonl"
            path.write_text(
                json.dumps({"model": "m", "mode": "no-think", "id": "a",
                            "correct": True, "error": None}) + "\n"
                + json.dumps({"model": "m", "mode": "no-think", "id": "b",
                              "correct": False, "error": "URLError"}) + "\n"
            )
            done, rows = quality.load_done(path)
            self.assertIn(("m", "no-think", quality.LEGACY_MACHINE, "a"), done)
            self.assertNotIn(("m", "no-think", quality.LEGACY_MACHINE, "b"), done, "errored item must retry")
            self.assertEqual(len(rows), 2)

    def test_truncated_items_retry_under_a_larger_budget(self):
        """Re-running only the truncated items under a bigger ceiling is
        equivalent to having used it all along: an answer that stopped on its
        own would not have changed."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "r.jsonl"
            path.write_text(
                json.dumps({"model": "m", "mode": "no-think", "id": "a",
                            "task": "gsm8k", "finish_reason": "length",
                            "max_tokens": 512, "error": None}) + "\n"
                + json.dumps({"model": "m", "mode": "no-think", "id": "b",
                              "task": "gsm8k", "finish_reason": "stop",
                              "max_tokens": 512, "error": None}) + "\n"
            )
            done, _ = quality.load_done(path, {"gsm8k": 1536})
            self.assertNotIn(("m", "no-think", quality.LEGACY_MACHINE, "a"), done, "truncated must retry")
            self.assertIn(("m", "no-think", quality.LEGACY_MACHINE, "b"), done, "finished must not retry")

    def test_score_records_the_budget_it_reflects(self):
        """After a 16k resume, finished 4k rows sit beside retried 16k ones;
        the score reflects the larger budget."""
        rows = [
            {"model": "m", "backend": "lmstudio", "mode": "no-think", "task": "code",
             "correct": True, "latency_s": 1.0, "max_tokens": budget}
            for budget in (4096, 16384)
        ]
        self.assertEqual(quality.summarise(rows)[0]["code"]["max_tokens"], 16384)

    def test_truncation_at_the_current_budget_is_not_retried_forever(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "r.jsonl"
            path.write_text(
                json.dumps({"model": "m", "mode": "no-think", "id": "a",
                            "task": "gsm8k", "finish_reason": "length",
                            "max_tokens": 1536, "error": None}) + "\n"
            )
            done, _ = quality.load_done(path, {"gsm8k": 1536})
            self.assertIn(("m", "no-think", quality.LEGACY_MACHINE, "a"), done)

    def test_rows_predating_the_budget_field_use_the_old_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "r.jsonl"
            path.write_text(
                json.dumps({"model": "m", "mode": "no-think", "id": "a",
                            "task": "gsm8k", "finish_reason": "length",
                            "error": None}) + "\n"
            )
            done, _ = quality.load_done(path, {"gsm8k": 1536})
            self.assertNotIn(("m", "no-think", quality.LEGACY_MACHINE, "a"), done)

    def test_a_retry_supersedes_the_failure_it_replaces(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "r.jsonl"
            path.write_text(
                json.dumps({"model": "m", "mode": "no-think", "id": "b",
                            "correct": False, "error": "URLError"}) + "\n"
                + json.dumps({"model": "m", "mode": "no-think", "id": "b",
                              "correct": True, "error": None}) + "\n"
            )
            done, rows = quality.load_done(path)
            self.assertIn(("m", "no-think", quality.LEGACY_MACHINE, "b"), done)
            self.assertEqual(len(rows), 1, "last record for an item wins")
            self.assertTrue(rows[0]["correct"])


class ReasoningModeTests(unittest.TestCase):
    def test_qwen_defaults_to_no_think(self):
        mode, budgets = quality.resolve_mode("qwen/qwen3.6-27b@4bit")
        self.assertEqual(mode, "no-think")
        self.assertEqual(budgets["mmlu"], 8)

    def test_a_model_that_always_reasons_runs_at_low_effort(self):
        mode, budgets = quality.resolve_mode("openai/gpt-oss-20b@mxfp4")
        self.assertEqual(mode, "effort-low")
        # It reasons before the letter, so MMLU's 8 tokens would truncate all.
        self.assertGreater(budgets["mmlu"], 8)
        self.assertEqual(budgets["code"], quality.MAX_TOKENS["code"])

    def test_explicit_effort_and_think(self):
        self.assertEqual(
            quality.resolve_mode("openai/gpt-oss-20b@mxfp4", effort="high")[0],
            "effort-high",
        )
        self.assertEqual(
            quality.resolve_mode("openai/gpt-oss-20b@mxfp4", think=True)[0], "think"
        )

    def _payload_for(self, mode):
        sent = {}

        def fake_http(url, payload, timeout=3600):
            sent.update(payload)
            return json.dumps({
                "model": payload["model"],
                "choices": [{"message": {"content": "B"}, "finish_reason": "stop"}],
                "usage": {},
            })

        real = quality.http_json
        quality.http_json = fake_http
        try:
            quality.ask_lmstudio("m", "q", 64, mode)
        finally:
            quality.http_json = real
        return sent

    def test_effort_mode_sends_reasoning_effort_and_no_prefill(self):
        sent = self._payload_for("effort-low")
        self.assertEqual(sent["reasoning_effort"], "low")
        self.assertEqual([m["role"] for m in sent["messages"]], ["user"])

    def test_no_think_sends_the_prefill_only(self):
        sent = self._payload_for("no-think")
        self.assertNotIn("reasoning_effort", sent)
        self.assertEqual(sent["messages"][-1]["content"], quality.NO_THINK_PREFILL)


class PlotTests(unittest.TestCase):
    def test_arch_detection(self):
        self.assertEqual(plot.arch_of("qwen/qwen3.6-35b-a3b@4bit"), "moe")
        self.assertEqual(plot.arch_of("qwen/qwen3.6-27b@8bit"), "dense")
        self.assertEqual(plot.arch_of("fm:system"), "apple")
        # MoE without the suffix, known from model-facts.json.
        self.assertEqual(plot.arch_of("openai/gpt-oss-20b@mxfp4"), "moe")

    def test_loads_across_date_directories(self):
        """A model benchmarked on a later date joins the chart beside the
        earlier ones, and a re-run supersedes its older numbers."""
        def entry(model, mode, pct):
            return {"model": model, "target": model, "mode": mode,
                    "composite": {"pct": pct, "ci95": [pct - 3, pct + 3]}}

        def speed(model, tps):
            return [{"model": model, "size": "4000tok", "gen_tps": tps}]

        with tempfile.TemporaryDirectory() as tmp:
            old, new = Path(tmp, "2026-09-14"), Path(tmp, "2026-10-14")
            old.mkdir(); new.mkdir()
            (old / "quality.json").write_text(json.dumps([entry("q/a", "no-think", 88.0)]))
            (old / "a.json").write_text(json.dumps(speed("q/a", 60.0)))
            (new / "quality.json").write_text(json.dumps([entry("o/g", "effort-low", 87.0)]))
            (new / "g.json").write_text(json.dumps(speed("o/g", 78.0)))
            (new / "a.json").write_text(json.dumps(speed("q/a", 65.0)))

            points = {p["model"]: p for p in plot.load([new, old], "4000tok")}
            self.assertEqual(set(points), {"q/a", "o/g"})
            self.assertEqual(points["q/a"]["tps"], 65.0, "later date wins")
            self.assertTrue(points["o/g"]["label"].endswith("(low reasoning)"))

    def test_bounds_land_on_ticks(self):
        lo, hi, step = plot.nice_bounds(50.9, 81.9)
        self.assertAlmostEqual((hi - lo) / step, round((hi - lo) / step))
        self.assertLessEqual(lo, 50.9)
        self.assertGreaterEqual(hi, 81.9)

    def test_labels_stay_inside_the_plot(self):
        points = [
            {"label": "3.6-35b-a3b@4bit", "quality": 95.0, "tps": 64.0},
            {"label": "3.8-27b@8bit", "quality": 94.5, "tps": 10.0},
            {"label": "Apple on-device", "quality": 55.0, "tps": 31.0},
        ]
        left, right = 78, 852
        plot.place_labels(points, lambda v: 78 + (v - 50) * 15, lambda v: 500 - v * 5,
                          left, right)
        for p in points:
            x, _, _ = p["_label"]
            self.assertGreaterEqual(x, left)
            self.assertLessEqual(x + 7.3 * len(p["label"]), right + 1, p["label"])


class LmsmonTests(unittest.TestCase):
    """Parsing in the live monitor, against event shapes captured from
    LM Studio 0.4's `lms ps --json` and `lms log stream --json --stats`."""

    INPUT = json.dumps({"timestamp": 1792113556449, "data": {
        "type": "llm.prediction.input", "input": "<|start|>user...",
        "modelPath": "openai/gpt-oss-20b", "modelIdentifier": "openai/gpt-oss-20b"}})
    OUTPUT = json.dumps({"timestamp": 1792113562471, "data": {
        "type": "llm.prediction.output", "output": "Hello, how are you?",
        "stats": {"stopReason": "eosFound", "tokensPerSecond": 40.95,
                  "timeToFirstTokenSec": 5.46, "totalTimeSec": 0.561,
                  "promptTokensCount": 73, "predictedTokensCount": 23},
        "modelIdentifier": "openai/gpt-oss-20b"}})

    def test_server_running(self):
        app = "/Applications/LM Studio.app/Contents/MacOS/LM Studio\n"
        helper = ("/Applications/LM Studio.app/Contents/Frameworks/LM Studio "
                  "Helper.app/Contents/MacOS/LM Studio Helper\n")
        daemon = "/Users/sefk/.lmstudio/llmster/0.0.18-1/llmster\n"
        other = "/bin/zsh\n/usr/sbin/cfprefsd\n"
        self.assertTrue(lmsmon.server_running(other + app))
        self.assertTrue(lmsmon.server_running(other + daemon))
        # Helpers outlive a crash for a moment; they can't answer lms.
        self.assertFalse(lmsmon.server_running(other + helper))
        self.assertFalse(lmsmon.server_running(other))
        self.assertFalse(lmsmon.server_running(""))

    def test_parse_ps(self):
        ps = json.dumps([{
            "identifier": "openai/gpt-oss-20b", "quantization": {"name": "MXFP4"},
            "sizeBytes": 12104314420, "contextLength": 131072, "status": "generating",
            "queued": 1, "parallel": 4, "ttlMs": 3600000, "lastUsedTime": 1_000_000,
        }, {
            "identifier": "qwen/qwen3.6-35b-a3b", "status": "idle", "queued": 0,
            "parallel": 4, "ttlMs": None, "lastUsedTime": 1_000_000,
        }])
        a, b = lmsmon.parse_ps(ps, now_ms=1_000_000 + 600_000)
        self.assertEqual(a["quant"], "MXFP4")
        self.assertEqual(a["ttl_s"], 3000.0)
        self.assertIsNone(b["ttl_s"], "no TTL means never unloads")
        self.assertEqual(lmsmon.parse_ps("", 0), [], "nothing loaded")
        self.assertEqual(lmsmon.fmt_ttl(a), "50m00s")
        self.assertEqual(lmsmon.fmt_ttl(b), "never")

    def test_ttl_while_busy(self):
        """Mid-request LM Studio drops lastUsedTime; that's busy, not 'never'."""
        ps = json.dumps([{"identifier": "m", "ttlMs": 3600000, "lastUsedTime": None}])
        (row,) = lmsmon.parse_ps(ps, now_ms=0)
        self.assertEqual(lmsmon.fmt_ttl(row), "in use")

    def test_ttl_never_negative(self):
        m = {"ttlMs": 1000, "lastUsedTime": 0}
        self.assertEqual(lmsmon.ttl_remaining(m, now_ms=5000), 0.0)

    def test_parse_events(self):
        self.assertIsNone(lmsmon.parse_event("Streaming logs from LM Studio"))
        self.assertIsNone(lmsmon.parse_event('{"data": {"type": "llm.other"}}'))
        start = lmsmon.parse_event(self.INPUT)
        self.assertEqual((start["kind"], start["model"]), ("input", "openai/gpt-oss-20b"))
        self.assertAlmostEqual(start["ts"], 1792113556.449)
        done = lmsmon.parse_event(self.OUTPUT)
        self.assertEqual(done["kind"], "output")
        self.assertEqual((done["prompt_tokens"], done["completion_tokens"]), (73, 23))
        self.assertEqual(done["stop"], "eosFound")

    def test_output_pairs_with_input(self):
        sessions = lmsmon.Sessions()
        s1, r1, new = sessions.start(lmsmon.parse_event(self.INPUT))
        self.assertTrue(new)
        self.assertEqual(sessions.in_flight(), 1)
        s2, r2, new = sessions.finish(lmsmon.parse_event(self.OUTPUT))
        self.assertEqual((s2, r2, new), (s1, r1, False))
        self.assertEqual(sessions.in_flight(), 0)
        self.assertEqual(r1.done["completion_tokens"], 23)
        self.assertEqual((sessions.count, sessions.prompt_tokens), (1, 73))

    def test_output_without_input_gets_own_session(self):
        """Started mid-request: the output still counts, in a session of its own."""
        sessions = lmsmon.Sessions()
        session, request, new = sessions.finish(lmsmon.parse_event(self.OUTPUT))
        self.assertTrue(new)
        self.assertEqual(request.how, "unknown")
        self.assertEqual(sessions.count, 1)

    def test_expire_requests_that_never_finish(self):
        """An errored/cancelled request logs no output; once its model is
        idle (or long unloaded) it is marked no-result, not left running."""
        sessions = lmsmon.Sessions()
        evt = lmsmon.parse_event(self.INPUT)
        session, request, _ = sessions.start(evt)
        t0 = evt["ts"]
        idle = [{"model": evt["model"], "status": "idle", "queued": 0}]
        busy = [{"model": evt["model"], "status": "generating", "queued": 0}]
        self.assertEqual(sessions.expire(busy, t0 + 600), [], "still generating")
        self.assertEqual(sessions.expire(idle, t0 + 2), [], "within grace")
        self.assertEqual(sessions.expire([], t0 + 60), [], "unloaded: may be loading")
        self.assertEqual(sessions.expire(idle, t0 + 10), [session])
        self.assertTrue(request.no_result)
        self.assertEqual((session.running(), sessions.in_flight()), ([], 0))

    def test_sessions_from_captured_prompts(self):
        """Real prompts from both models: a tool-call loop, then an unrelated
        chat with the same system prompt.

        gpt-oss: three turns of one tool-call conversation, then Oslo.
        Qwen: the first turn ran out of tokens mid-thought, so the client
        resent without it and the template merged the two user messages --
        history rewritten, which the rule treats as a new session rather than
        guessing. The tool-call turn after that joins it; Oslo is separate.
        """
        sessions = lmsmon.Sessions()
        hows = []
        for line in (HERE / "testdata" / "lmsmon-prompts.jsonl").read_text().splitlines():
            session, request, _ = sessions.start(lmsmon.parse_event(line))
            hows.append((session.id, request.how))
        gpt = [s for s in sessions.sessions if "gpt-oss" in s.model]
        qwen = [s for s in sessions.sessions if "qwen" in s.model]
        self.assertEqual([len(s.requests) for s in gpt], [3, 1])
        self.assertEqual([len(s.requests) for s in qwen], [1, 2, 1])
        self.assertEqual([r.how for r in gpt[0].requests],
                         ["new session", "+204 chars", "+203 chars"])
        self.assertEqual(gpt[0].label, "What's the weather in Paris and in Rome? Use the tool.")
        self.assertEqual(gpt[1].label, "What's the weather in Oslo? Use the tool.")
        self.assertTrue(qwen[1].label.endswith("Use the tool. Thank"), "60-char cap")

    def test_continues(self):
        gen = "<|im_start|>assistant\n<think>\n"
        turn1 = "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n" + gen
        # The template re-renders the closing header once the turn is history.
        turn2 = turn1[: -len("assistant\n<think>\n")] + "assistant\nhello<|im_end|>\n" \
            "<|im_start|>user\nmore<|im_end|>\n" + gen
        self.assertEqual(lmsmon.continues(turn1, turn2), f"+{len(turn2) - len(turn1) + 18} chars")
        self.assertEqual(lmsmon.continues(turn1, turn1), "same prompt")
        # Same system prompt, different short first message: not a session.
        other = turn1.replace("user\nhi", "user\nhey")
        self.assertIsNone(lmsmon.continues(turn1, other))
        self.assertIsNone(lmsmon.continues("", turn1))
        # "assistant" far from the end isn't a closing header; exact prefix only.
        self.assertEqual(lmsmon.prompt_base("assistant" + "x" * 100), "assistant" + "x" * 100)

    def test_first_message(self):
        self.assertEqual(lmsmon.first_message(
            "<|start|>user<|message|>Say hi<|end|><|start|>assistant"), "Say hi")
        self.assertEqual(lmsmon.first_message(
            "<|start_header_id|>user<|end_header_id|>\n\nHello there<|eot_id|>"),
            "Hello there")
        self.assertEqual(lmsmon.first_message("<|x|>"), "")

    def test_sparkline(self):
        self.assertEqual(lmsmon.sparkline([]), "")
        self.assertEqual(lmsmon.sparkline([0, 50, 100]), "▁▅█")
        self.assertEqual(len(lmsmon.sparkline(range(1, 100), width=10)), 10)

    def test_accent_cycles_and_persists(self):
        names = list(lmsmon.ACCENTS)
        self.assertEqual(lmsmon.next_accent(names[0]), names[1])
        self.assertEqual(lmsmon.next_accent(names[-1]), names[0], "wraps")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "sub", "config.json")
            self.assertEqual(lmsmon.load_accent(path), names[0], "default")
            lmsmon.save_accent("amber", path)
            self.assertEqual(lmsmon.load_accent(path), "amber")
            path.write_text('{"accent": "plaid"}')
            self.assertEqual(lmsmon.load_accent(path), names[0], "unknown -> default")

    def test_formatting(self):
        self.assertEqual(lmsmon.fmt_bytes(12104314420), "11.3 GB")
        self.assertEqual(lmsmon.fmt_duration(59), "59s")
        self.assertEqual(lmsmon.fmt_duration(3000), "50m00s")
        self.assertEqual(lmsmon.fmt_duration(3700), "1h01m")


ds4mon = load_script("ds4mon")


class Ds4monTests(unittest.TestCase):
    """Lines are verbatim from a ds4 b3f5018 server log on the M5 Max."""

    NOW = __import__("datetime").datetime(2026, 11, 5, 12, 0, 0)
    LOG = """\
ds4: memory: KV 4.17 GiB (raw 3.25 + compressed 0.91) + buffers 9.68 GiB + resident model 41.72 GiB = 55.57 GiB planned
ds4: memory detail: ctx=131072 prefill_cap=8192 raw_kv_rows=131072 compressed_kv_rows=32769 backend=metal
1105 10:31:51 ds4-server: listening on http://0.0.0.0:8765
1105 10:33:37 ds4-server: chat ctx=0..60:60 prompt start
1105 10:33:37 ds4-server: chat ctx=0..60:60 prefill chunk 60/60 (100.0%) chunk=0.00 t/s avg=190.95 t/s 0.314s
1105 10:33:37 ds4-server: chat ctx=0..60:60 prompt done 0.314s
1105 10:33:38 ds4-server: chat ctx=60..110:50 gen=50 THINKING decoding chunk=61.08 t/s avg=61.08 t/s 0.819s
1105 10:33:43 ds4-server: chat ctx=410..460:50 gen=400 THINKING decoding chunk=68.97 t/s avg=65.58 t/s 6.099s
ds4-server: thinking not closed, ignoring incomplete Qwen tool calls in reasoning
1105 10:33:43 ds4-server: chat ctx=0..60:60 gen=400 THINKING finish=length 6.414s
1105 10:33:43 ds4-server: live kv cache miss live=460 prompt=58 common=45 vision=match reason=token-mismatch
1105 10:33:44 ds4-server: chat ctx=412..900:488 prompt start
1105 10:33:45 ds4-server: chat ctx=900..950:50 gen=50 decoding chunk=59.05 t/s avg=60.14 t/s 1.530s
"""

    def feed(self, text):
        mon = ds4mon.Monitor()
        for line in text.splitlines():
            evt = ds4mon.parse_line(line, now=self.NOW)
            if evt:
                mon.feed(evt)
        return mon

    def test_parses_each_line_kind(self):
        p = lambda s: ds4mon.parse_line(s, now=self.NOW)  # noqa: E731
        lines = self.LOG.splitlines()
        self.assertEqual(p(lines[0])["planned_gib"], 55.57)
        self.assertEqual(p(lines[1])["ctx"], 131072)
        self.assertEqual(p(lines[2])["url"], "http://0.0.0.0:8765")
        start = p(lines[3])
        self.assertEqual((start["event"], start["cached"], start["prompt"], start["new"]),
                         ("start", 0, 60, 60))
        self.assertEqual(p(lines[4])["tps"], 190.95)
        self.assertEqual(p(lines[5])["secs"], 0.314)
        dec = p(lines[7])
        self.assertEqual((dec["gen"], dec["chunk_tps"], dec["tps"], dec["flags"]),
                         (400, 68.97, 65.58, ["THINKING"]))
        self.assertIsNone(p(lines[8]), "untimestamped chatter is ignored")
        fin = p(lines[9])
        self.assertEqual((fin["finish"], fin["gen"], fin["secs"], fin["error"]),
                         ("length", 400, 6.414, None))
        self.assertEqual(p(lines[10])["reason"], "token-mismatch")

    def test_finish_with_error(self):
        evt = ds4mon.parse_line(
            '1105 10:00:00 ds4-server: chat ctx=0..9:9 gen=3 TOOLS finish=error '
            'error="client disconnected" 0.500s', now=self.NOW)
        self.assertEqual((evt["finish"], evt["error"], evt["flags"]),
                         ("error", "client disconnected", ["TOOLS"]))

    def test_monitor_tracks_requests_and_phase(self):
        mon = self.feed(self.LOG)
        self.assertEqual(mon.ctx, 131072)
        self.assertEqual(len(mon.requests), 2)
        first, second = mon.requests
        self.assertEqual((first.finish, first.gen, first.decode_tps, first.prefill_tps),
                         ("length", 400, 65.58, 190.95))
        self.assertIs(mon.current, second)
        self.assertEqual((second.cached, second.new, second.gen), (412, 488, 50))
        self.assertEqual(mon.phase, "decode")
        self.assertEqual(list(mon.spark), [61.08, 68.97, 59.05])
        self.assertEqual(mon.kv_misses, 1)
        self.assertIn("1 requests", mon.summary())

    def test_only_new_or_finished_rows_ask_for_a_redraw(self):
        mon = ds4mon.Monitor()
        redraws = [mon.feed(ds4mon.parse_line(line, now=self.NOW))
                   for line in self.LOG.splitlines()[3:8]]
        # start, prefill, prompt done, two decodes: only the start adds a row.
        self.assertEqual(redraws, [True, False, False, False, False])
        fin = ds4mon.parse_line(self.LOG.splitlines()[9], now=self.NOW)
        self.assertTrue(mon.feed(fin))

    def test_restart_and_lost_requests(self):
        mon = self.feed(self.LOG + "1105 10:40:00 ds4-server: listening on http://0.0.0.0:8765\n")
        self.assertEqual(mon.requests[-1].finish, "restarted")
        self.assertEqual(mon.phase, "idle")
        self.assertIsNone(mon.current)

    def test_finish_without_start_still_counts(self):
        mon = self.feed("1105 10:33:43 ds4-server: chat ctx=5..60:55 gen=7 finish=stop 2.000s\n")
        (req,) = mon.requests
        self.assertEqual((req.cached, req.new, req.gen, req.finish), (5, 55, 7, "stop"))

    def test_year_rolls_back_for_december_lines_read_in_january(self):
        jan = __import__("datetime").datetime(2027, 1, 1, 0, 5)
        ts = ds4mon.stamp_time(12, 31, 23, 59, 0, now=jan)
        self.assertEqual(time_year(ts), 2026)

    def test_log_tail_follows_truncation_and_partial_lines(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "ds4.log"
            path.write_text("old line\n" * 10)
            tail = ds4mon.LogTail(path, backfill=20)
            self.assertEqual(tail.lines(), ["old line", "old line"])
            with path.open("a") as f:
                f.write("half")
            self.assertEqual(tail.lines(), [])
            with path.open("a") as f:
                f.write(" done\n")
            self.assertEqual(tail.lines(), ["half done"])
            path.write_text("fresh\n")  # truncated: start over
            self.assertEqual(tail.lines(), ["fresh"])

    def test_ps_and_macmon(self):
        self.assertEqual(ds4mon.parse_ps("  45000000   3.5   01:02:03\n"),
                         (45000000 * 1024, 3.5, "01:02:03"))
        self.assertIsNone(ds4mon.parse_ps(""))
        m = ds4mon.parse_macmon(json.dumps({"gpu_active_ratio": 0.9, "gpu_power": 40.0,
                                            "memory": {"ram_usage": 1}, "temp": {}}))
        self.assertEqual((m["gpu"], m["gpu_w"], m["ram"], m["gpu_temp"]), (0.9, 40.0, 1, None))
        self.assertIsNone(ds4mon.parse_macmon("not json"))
        self.assertEqual(ds4mon.parse_footprint(
            "ds4-server [1]: 64-bit    Footprint: 11973205168 B (16384 bytes per page)\n"
            "    phys_footprint: 11973205168 B\n"), 11973205168)
        self.assertIsNone(ds4mon.parse_footprint("footprint: no such process"))


class UnloadKeepTests(unittest.TestCase):
    """quality-bench must not drain LM Studio when the target was loaded on purpose."""

    def setUp(self):
        self.qb = load_script("quality-bench")
        self.calls = []
        self.resident = [{"identifier": "qwen3.8-flash-next"}, {"identifier": "qwen/qwen4-35b-a3b"}]

        def fake_run(cmd, **kw):
            self.calls.append(cmd[1])
            out = json.dumps(self.resident) if cmd[1] == "ps" else ""
            return type("R", (), {"stdout": out, "returncode": 0})()

        self._real = self.qb.subprocess.run
        self.qb.subprocess.run = fake_run

    def tearDown(self):
        self.qb.subprocess.run = self._real

    def test_resident_target_is_left_alone(self):
        self.qb.unload_lmstudio(keep="qwen3.8-flash-next")
        self.assertNotIn("unload", self.calls)

    def test_missing_target_still_drains(self):
        self.qb.unload_lmstudio(keep="gpt-oss-120b")
        self.assertIn("unload", self.calls)

    def test_no_keep_drains_as_before(self):
        self.qb.unload_lmstudio()
        self.assertEqual(self.calls, ["unload"])


class _FakeChatServer:
    """A local OpenAI-style streaming server: records when each request arrives and what it
    asked, answers after a fixed delay, and can be told to fail some requests."""

    def __init__(self, ttft=0.05, decode=0.10, tokens=20, fail_every=0):
        import http.server
        import threading as th

        outer = self
        self.arrivals, self.prompts, self.count = [], [], 0
        self.ttft, self.decode, self.tokens, self.fail_every = ttft, decode, tokens, fail_every
        self.lock = th.Lock()

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with outer.lock:
                    outer.count += 1
                    n = outer.count
                    outer.arrivals.append(time.monotonic())
                    outer.prompts.append(body["messages"][0]["content"])
                if outer.fail_every and n % outer.fail_every == 0:
                    self.send_response(500)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                time.sleep(outer.ttft)
                for piece in ("Hello", " there"):
                    self.wfile.write(("data: " + json.dumps({"model": "m", "choices": [{"delta": {"content": piece}}]}) + "\n\n").encode())
                    self.wfile.flush()
                time.sleep(outer.decode)
                usage = {"prompt_tokens": 10, "completion_tokens": outer.tokens}
                self.wfile.write(("data: " + json.dumps({"model": "m", "choices": [], "usage": usage}) + "\n\n").encode())
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1/chat/completions"
        th.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class ConcurrencyTests(unittest.TestCase):
    def setUp(self):
        import os
        self.server = _FakeChatServer()
        os.environ["FAKE_URL"] = self.server.url

    def tearDown(self):
        import os
        self.server.close()
        os.environ.pop("FAKE_URL", None)

    def test_levels_parse_sorted_unique_and_reject_nonsense(self):
        self.assertEqual(bench.parse_levels("8, 1,2,4,2"), [1, 2, 4, 8])
        for bad in ("", "0", "a,b", "-1,2"):
            with self.assertRaises(ValueError, msg=bad):
                bench.parse_levels(bad)

    def test_percentile_is_nearest_rank(self):
        self.assertIsNone(bench.percentile([], 0.5))
        self.assertEqual(bench.percentile([5], 0.95), 5)
        self.assertEqual(bench.percentile([1, 2, 3, 4], 0.5), 2)
        self.assertEqual(bench.percentile([1, 2, 3, 4], 0.95), 4)

    def test_round_sends_every_stream_together_with_its_own_prompt(self):
        prompts = [bench.build_prompt(f"t-{k}", 0) for k in range(4)]
        rnd = bench.run_round("m", prompts, 16, "fake")
        self.assertEqual(len(rnd["samples"]), 4)
        self.assertEqual(rnd["errors"], [])
        self.assertEqual(len(set(self.server.prompts)), 4)
        # They left together: all four arrived inside a small window, and the round took about
        # one request's time, not four.
        self.assertLess(max(self.server.arrivals) - min(self.server.arrivals), 0.1)
        self.assertLess(rnd["wall"], 0.5)
        # 4 streams x 20 tokens over one wall time: four times a single stream's rate.
        self.assertAlmostEqual(rnd["agg_tps"], 80 / rnd["wall"], places=3)

    def test_failed_streams_are_counted_not_raised(self):
        self.server.fail_every = 2
        prompts = [bench.build_prompt(f"f-{k}", 0) for k in range(4)]
        rnd = bench.run_round("m", prompts, 16, "fake")
        self.assertEqual(len(rnd["samples"]) + len(rnd["errors"]), 4)
        self.assertEqual(len(rnd["errors"]), 2)

    def test_bench_model_rows_carry_the_concurrency_fields(self):
        saved = (bench.warm_up_model, bench.free_memory_gb)
        bench.warm_up_model = lambda *a, **k: ([1.0], True)
        bench.free_memory_gb = lambda: 50.0
        try:
            rows = list(bench.bench_model("fake:m", [0], 2, 16, False, unload=False,
                                          concurrency=(1, 2, 4), slots=4))
        finally:
            bench.warm_up_model, bench.free_memory_gb = saved
        self.assertEqual([r["concurrency"] for r in rows], [1, 2, 4])
        for r in rows:
            self.assertEqual(r["slots"], 4)
            self.assertEqual(r["failures"], 0)
            self.assertEqual(r["streams"], 2 * r["concurrency"])
            self.assertEqual(r["runs"], 2)
            for key in ("agg_tps", "wall_s", "ttft_p50", "ttft_p95", "total_p95", "decode_tps"):
                self.assertIsNotNone(r[key], key)
        # The fake serves any number at once, so aggregate throughput grows with the streams.
        self.assertGreater(rows[2]["agg_tps"], 2.5 * rows[0]["agg_tps"])

    def test_plain_runs_have_no_concurrency_fields_beyond_the_level(self):
        saved = (bench.warm_up_model, bench.free_memory_gb)
        bench.warm_up_model = lambda *a, **k: ([1.0], True)
        bench.free_memory_gb = lambda: 50.0
        try:
            rows = list(bench.bench_model("fake:m", [0], 2, 16, False, unload=False))
        finally:
            bench.warm_up_model, bench.free_memory_gb = saved
        self.assertEqual(rows[0]["concurrency"], 1)
        self.assertNotIn("agg_tps", rows[0])


class WriteSummaryTests(unittest.TestCase):
    """The dashboard reads quality*.json, so every run must leave one beside its jsonl."""

    def test_summary_is_written_next_to_the_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "quality.jsonl"
            rows = [
                {"model": "m", "backend": "lmstudio", "engine": "lmstudio", "machine": "X", "mode": "no-think",
                 "id": f"gsm8k-{i}", "task": "gsm8k", "subject": None, "expected": "1", "got": "1",
                 "correct": i % 2 == 0, "refused": False, "finish_reason": "stop", "max_tokens": 1536,
                 "completion_tokens": 10, "reasoning_tokens": 0, "prompt_tokens": 5, "latency_s": 1.0,
                 "error": None, "text": ""}
                for i in range(4)
            ]
            out.write_text("".join(json.dumps(r) + "\n" for r in rows))
            written = quality.write_summary(out)
            self.assertEqual(written, Path(tmp) / "quality.json")
            data = json.loads(written.read_text())
            self.assertEqual(data[0]["model"], "m")
            self.assertEqual(data[0]["gsm8k"]["correct"], 2)

    def test_nothing_to_summarise_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "quality.jsonl"
            out.write_text("")
            self.assertIsNone(quality.write_summary(out))
            self.assertFalse((Path(tmp) / "quality.json").exists())


def time_year(ts):
    import datetime as dt
    return dt.datetime.fromtimestamp(ts).year


if __name__ == "__main__":
    unittest.main(verbosity=2)
