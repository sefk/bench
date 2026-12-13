import json
import tempfile
from pathlib import Path

from django.test import SimpleTestCase, override_settings

from .loader import load_concurrency, LEGACY_MACHINE, build_meta, derive_dimensions, legacy_engine, load_quality, load_rows


class DeriveDimensionsTests(SimpleTestCase):
    def test_moe_4bit(self):
        d = derive_dimensions("qwen/qwen3.6-35b-a3b@4bit")
        self.assertEqual(d["family"], "qwen")
        self.assertEqual(d["base"], "qwen3.6-35b-a3b")
        self.assertEqual(d["version"], "3.6")
        self.assertEqual(d["arch"], "moe")
        self.assertEqual(d["params"], "35b")
        self.assertEqual(d["active"], "3b")
        self.assertEqual(d["quant"], "4bit")
        self.assertEqual(d["runtime"], "mlx")
        self.assertEqual(d["variant"], "qwen3.6-35b-a3b@4bit")

    def test_dense_8bit(self):
        d = derive_dimensions("qwen/qwen3.6-27b@8bit")
        self.assertEqual(d["family"], "qwen")
        self.assertEqual(d["base"], "qwen3.6-27b")
        self.assertEqual(d["version"], "3.6")
        self.assertEqual(d["arch"], "dense")
        self.assertEqual(d["params"], "27b")
        self.assertEqual(d["active"], "27b")
        self.assertEqual(d["quant"], "8bit")
        self.assertEqual(d["runtime"], "mlx")

    def test_dense_gguf(self):
        d = derive_dimensions("qwen/qwen3.8-27b@q4_k_m")
        self.assertEqual(d["version"], "3.8")
        self.assertEqual(d["arch"], "dense")
        self.assertEqual(d["params"], "27b")
        self.assertEqual(d["quant"], "q4_k_m")
        self.assertEqual(d["runtime"], "gguf")

    def test_precision_spans_runtimes(self):
        """4bit (MLX) and q4_k_m (GGUF) are the same precision, not the same
        build. The dashboard must be able to say both things."""
        mlx = derive_dimensions("qwen/qwen3.8-27b@4bit")
        gguf = derive_dimensions("qwen/qwen3.8-27b@q4_k_m")
        self.assertEqual(mlx["precision"], gguf["precision"], "both are 4-bit")
        self.assertNotEqual(mlx["runtime"], gguf["runtime"])
        self.assertNotEqual(mlx["variant"], gguf["variant"])
        self.assertEqual(
            derive_dimensions("qwen/qwen3.6-27b@8bit")["precision"], "8-bit"
        )

    def test_apple_foundation_model(self):
        d = derive_dimensions("fm:system")
        self.assertEqual(d["family"], "apple")
        self.assertEqual(d["runtime"], "afm")
        self.assertEqual(d["variant"], "apple-foundation-model")
        # Apple publishes no parameter count or weight format; the loader must
        # not invent one.
        self.assertEqual(d["params"], "undisclosed")
        self.assertEqual(d["precision"], "undisclosed")

    def test_gpt_oss_facts_override_the_name(self):
        """gpt-oss-20b is MoE with no `-a3b` suffix; its card says 21B total,
        3.6B active. Name parsing alone would call it a dense 20B."""
        d = derive_dimensions("openai/gpt-oss-20b@mxfp4")
        self.assertEqual(d["family"], "openai")
        self.assertEqual(d["arch"], "moe")
        self.assertEqual(d["params"], "21b")
        self.assertEqual(d["active"], "3.6b")
        self.assertEqual(d["version"], "n/a")
        self.assertEqual(d["quant"], "mxfp4")
        self.assertEqual(d["precision"], "4-bit")
        self.assertEqual(d["runtime"], "mlx")
        self.assertEqual(d["variant"], "gpt-oss-20b@mxfp4")

    def test_mtplx_dynamic_4bit(self):
        dims = derive_dimensions("qwen/qwen3.8-flash-next@4bit-dyn")
        self.assertEqual(dims["precision"], "4-bit")
        self.assertEqual(dims["runtime"], "mlx")
        self.assertEqual(dims["quant"], "4bit-dyn")

    def test_ds4_packs(self):
        self.assertEqual(derive_dimensions("qwen/qwen3.8-flash-next@iq2_xxs")["precision"], "2-bit")
        self.assertEqual(derive_dimensions("qwen/qwen3.8-flash-next@iq2_xxs")["runtime"], "gguf")
        self.assertEqual(derive_dimensions("qwen/qwen3.8-flash-next@q4_k")["precision"], "4-bit")
        self.assertEqual(derive_dimensions("qwen/qwen3.8-flash-next@q4_k")["runtime"], "gguf")

    def test_no_quant(self):
        d = derive_dimensions("foo/bar")
        self.assertEqual(d["family"], "foo")
        self.assertEqual(d["base"], "bar")
        self.assertEqual(d["version"], "unknown")
        self.assertEqual(d["arch"], "dense")
        self.assertEqual(d["params"], "unknown")
        self.assertEqual(d["active"], "unknown")
        self.assertEqual(d["quant"], "unknown")
        self.assertEqual(d["runtime"], "unknown")
        self.assertEqual(d["precision"], "unknown")
        self.assertEqual(d["variant"], "bar")


class LoaderTests(SimpleTestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.results_dir = Path(self.tmpdir.name)
        date_dir = self.results_dir / "2026-08-03"
        date_dir.mkdir(parents=True)
        rows = [
            {
                "model": "qwen/qwen3.6-27b@4bit",
                "size": "1000tok",
                "sized": True,
                "prompt_tokens": 837,
                "completion_tokens": 255,
                "gen_tps": 18.4,
                "ttft": 9.79,
                "prefill_tps": 87.1,
                "runs": 3,
                "ttft_spread": 0.05,
                "watts": 43.9,
                "energy_wh": 0.5,
                "incremental_wh": 0.4,
                "tokens_per_wh": 1000.0,
            }
        ]
        (date_dir / "qwen3.6-27b-4bit.json").write_text(json.dumps(rows))

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_load_rows(self):
        rows = load_rows(self.results_dir, force=True)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["date"], "2026-08-03")
        self.assertEqual(row["variant"], "qwen3.6-27b@4bit")
        self.assertEqual(row["arch"], "dense")

    def test_reload_on_new_file(self):
        rows = load_rows(self.results_dir, force=True)
        self.assertEqual(len(rows), 1)

        date_dir2 = self.results_dir / "2026-08-14"
        date_dir2.mkdir()
        (date_dir2 / "other.json").write_text(
            json.dumps(
                [
                    {
                        "model": "qwen/qwen3.8-27b@q4_k_m",
                        "size": "short",
                        "sized": False,
                        "prompt_tokens": 72,
                        "completion_tokens": 98,
                        "gen_tps": 11.5,
                        "ttft": 1.4,
                        "prefill_tps": 49.7,
                        "runs": 3,
                        "ttft_spread": 0.12,
                        "watts": None,
                        "energy_wh": None,
                        "incremental_wh": None,
                        "tokens_per_wh": None,
                    }
                ]
            )
        )
        # No force: the mtime-check cache invalidation should pick this up.
        rows = load_rows(self.results_dir)
        self.assertEqual(len(rows), 2)
        dates = {row["date"] for row in rows}
        self.assertEqual(dates, {"2026-08-03", "2026-08-14"})

    def test_build_meta(self):
        rows = load_rows(self.results_dir, force=True)
        meta = build_meta(rows)
        self.assertIn("version", meta)
        self.assertIn("3.6", meta["version"])
        self.assertEqual(meta["machine"], [LEGACY_MACHINE])
        self.assertEqual(meta["engine"], ["lmstudio"])
        self.assertEqual(meta["temp"], ["0"])
        self.assertTrue(any(m["key"] == "gen_tps" for m in meta["measures"]))

    def test_temperature_is_a_string_dimension(self):
        date_dir = self.results_dir / "2026-11-04"
        date_dir.mkdir()
        (date_dir / "warm.json").write_text(json.dumps([
            {"model": "qwen/qwen3.6-27b@4bit", "size": "1000tok", "sized": True,
             "gen_tps": 40.0, "temperature": 0.6},
        ]))
        temps = sorted({row["temp"] for row in load_rows(self.results_dir, force=True)})
        self.assertEqual(temps, ["0", "0.6"])

    def test_concurrency_rows_stay_out_of_the_single_stream_rows(self):
        date_dir = self.results_dir / "2026-12-12"
        date_dir.mkdir()
        (date_dir / "conc.json").write_text(json.dumps([
            {"model": "qwen/qwen3.6-27b@4bit", "size": "1000tok", "sized": True,
             "gen_tps": 40.0, "concurrency": 1},
            {"model": "qwen/qwen3.6-27b@4bit", "size": "1000tok", "sized": True,
             "gen_tps": 9.0, "concurrency": 8, "agg_tps": 70.0},
            {"model": "qwen/qwen3.6-27b@4bit", "size": "4000tok", "sized": True,
             "gen_tps": 38.0},
        ]))
        rows = [r for r in load_rows(self.results_dir, force=True) if r["date"] == "2026-12-12"]
        self.assertEqual(sorted(r["gen_tps"] for r in rows), [38.0, 40.0])

    def test_concurrency_sweeps_are_their_own_rows(self):
        from .loader import load_concurrency
        date_dir = self.results_dir / "2026-12-13"
        date_dir.mkdir()
        sweep = [
            {"model": "unsloth/qwen4-35b-a3b@ud-q4_k_m", "engine": "splash", "size": "4000tok", "sized": True,
             "gen_tps": 300.0, "decode_tps": 300.0, "concurrency": c, "slots": 4, "agg_tps": 270.0 * c ** 0.7,
             "ttft_p50": 0.4, "ttft_p95": 0.4 * c, "wall_s": 2.0, "failures": 0}
            for c in (1, 2, 4)
        ]
        (date_dir / "concurrency-x.json").write_text(json.dumps(sweep))
        rows = load_concurrency(self.results_dir)
        self.assertEqual([r["concurrency"] for r in rows], [1, 2, 4])
        self.assertEqual(rows[0]["engine"], "splash")
        self.assertEqual(rows[0]["variant"], "qwen4-35b-a3b@ud-q4_k_m")
        # none of them, the one-stream row included, is a single-stream speed row
        self.assertEqual([r for r in load_rows(self.results_dir, force=True) if r["date"] == "2026-12-13"], [])

    def test_mail_quality_newest_file_and_not_a_speed_row(self):
        from .loader import load_mail_quality
        self.assertEqual(load_mail_quality(self.results_dir), {})
        for date, headline in (("2026-12-01", "old"), ("2026-12-13", "new")):
            d = self.results_dir / date
            d.mkdir(exist_ok=True)
            (d / "mailindex-quality.json").write_text(json.dumps({"kind": "mailindex-quality", "headline": headline}))
        data = load_mail_quality(self.results_dir)
        self.assertEqual((data["headline"], data["date"]), ("new", "2026-12-13"))
        self.assertEqual([r for r in load_rows(self.results_dir, force=True) if r["date"] == "2026-12-13"], [])

    def test_legacy_engine(self):
        self.assertEqual(legacy_engine({"model": "qwen/qwen3.6-27b@4bit"}), "lmstudio")
        self.assertEqual(legacy_engine({"model": "fm:system"}), "fm")
        self.assertEqual(legacy_engine({"model": "system", "backend": "fm"}), "fm")
        self.assertEqual(legacy_engine({"model": "x", "backend": "fm", "engine": "mtplx"}), "mtplx")

    def test_rows_without_a_machine_are_the_old_mac(self):
        # Rows written before results spanned machines have no `machine`
        # field; a recorded one is kept as is.
        date_dir = self.results_dir / "2026-11-04"
        date_dir.mkdir()
        (date_dir / "new.json").write_text(json.dumps([
            {"model": "qwen/qwen3.6-27b@4bit", "size": "1000tok", "sized": True,
             "gen_tps": 40.0, "machine": "M5 Max 128 GB"},
        ]))
        machines = {row["date"]: row["machine"] for row in load_rows(self.results_dir, force=True)}
        self.assertEqual(machines, {"2026-08-03": LEGACY_MACHINE, "2026-11-04": "M5 Max 128 GB"})


class QualityJoinTests(SimpleTestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.results_dir = Path(self.tmpdir.name)
        date_dir = self.results_dir / "2026-09-14"
        date_dir.mkdir(parents=True)
        (date_dir / "qwen3.6-27b-4bit.json").write_text(
            json.dumps(
                [
                    {
                        "model": "qwen/qwen3.6-27b@4bit",
                        "size": "1000tok",
                        "sized": True,
                        "gen_tps": 18.4,
                        "ttft": 9.79,
                        "total_s": 23.5,
                        "prefill_tps": 87.1,
                        "runs": 3,
                        "ttft_spread": 0.05,
                    }
                ]
            )
        )
        (date_dir / "fm-system.json").write_text(
            json.dumps(
                [
                    {
                        "model": "fm:system",
                        "size": "1000tok",
                        "sized": True,
                        "gen_tps": 30.0,
                        "ttft": 0.9,
                        "total_s": 9.4,
                        "prefill_tps": 900.0,
                        "runs": 3,
                        "ttft_spread": 0.04,
                    }
                ]
            )
        )
        (date_dir / "quality.json").write_text(
            json.dumps(
                [
                    {
                        "model": "qwen/qwen3.6-27b@4bit",
                        "backend": "lmstudio",
                        "target": "qwen/qwen3.6-27b@4bit",
                        "mode": "no-think",
                        "gsm8k": {"pct": 80.0},
                        "mmlu": {"pct": 70.0},
                        "composite": {"pct": 73.3, "ci95": [70.0, 76.4], "n": 750},
                    },
                    {
                        "model": "system",
                        "backend": "fm",
                        "target": "fm:system",
                        "mode": "no-think",
                        "gsm8k": {"pct": 60.0},
                        "mmlu": {"pct": 50.0},
                        "composite": {"pct": 53.3, "ci95": [49.8, 56.9], "n": 750},
                    },
                    {
                        # A reasoning-mode run of the same model must not
                        # overwrite the comparable no-think score.
                        "model": "qwen/qwen3.6-27b@4bit",
                        "backend": "lmstudio",
                        "target": "qwen/qwen3.6-27b@4bit",
                        "mode": "think",
                        "composite": {"pct": 99.0, "ci95": [98.0, 99.5], "n": 750},
                    },
                ]
            )
        )

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_quality_summary_is_not_loaded_as_a_row(self):
        rows = load_rows(self.results_dir, force=True)
        self.assertEqual(len(rows), 2, "quality.json must not become rows")

    def test_quality_joins_per_machine(self):
        # The same build scored on another machine is that machine's score:
        # it joins onto that machine's rows and nobody else's.
        date_dir = self.results_dir / "2026-11-04"
        date_dir.mkdir()
        (date_dir / "qwen3.6-27b-4bit.json").write_text(json.dumps([
            {"model": "qwen/qwen3.6-27b@4bit", "size": "1000tok", "sized": True,
             "gen_tps": 40.0, "machine": "M5 Max 128 GB"},
        ]))
        (date_dir / "quality.json").write_text(json.dumps([
            {"model": "qwen/qwen3.6-27b@4bit", "backend": "lmstudio",
             "target": "qwen/qwen3.6-27b@4bit", "mode": "no-think",
             "machine": "M5 Max 128 GB",
             "composite": {"pct": 74.0, "ci95": [70.7, 77.1], "n": 750}},
        ]))
        by_machine = {r["machine"]: r for r in load_rows(self.results_dir, force=True)
                      if r["model"] == "qwen/qwen3.6-27b@4bit"}
        self.assertAlmostEqual(by_machine[LEGACY_MACHINE]["quality_pct"], 73.3)
        self.assertAlmostEqual(by_machine["M5 Max 128 GB"]["quality_pct"], 74.0)

    def test_quality_joins_per_engine(self):
        # The same build under another engine is its own series with its own
        # score; a score for one engine never lands on the other's rows.
        date_dir = self.results_dir / "2026-11-05"
        date_dir.mkdir()
        (date_dir / "qwen3.6-27b-4bit-mtplx.json").write_text(json.dumps([
            {"model": "qwen/qwen3.6-27b@4bit", "size": "1000tok", "sized": True,
             "gen_tps": 60.0, "engine": "mtplx", "backend": "mtplx"},
        ]))
        (date_dir / "quality.json").write_text(json.dumps([
            {"model": "qwen/qwen3.6-27b@4bit", "backend": "mtplx", "engine": "mtplx",
             "target": "qwen/qwen3.6-27b@4bit", "mode": "no-think",
             "composite": {"pct": 73.0, "ci95": [69.7, 76.1], "n": 750}},
        ]))
        by_engine = {r["engine"]: r for r in load_rows(self.results_dir, force=True)
                     if r["model"] == "qwen/qwen3.6-27b@4bit"}
        self.assertAlmostEqual(by_engine["lmstudio"]["quality_pct"], 73.3)
        self.assertAlmostEqual(by_engine["mtplx"]["quality_pct"], 73.0)

    def test_quality_joins_onto_throughput_rows(self):
        rows = {r["model"]: r for r in load_rows(self.results_dir, force=True)}
        self.assertAlmostEqual(rows["qwen/qwen3.6-27b@4bit"]["quality_pct"], 73.3)
        self.assertAlmostEqual(rows["qwen/qwen3.6-27b@4bit"]["quality_gsm8k"], 80.0)
        self.assertAlmostEqual(rows["fm:system"]["quality_pct"], 53.3)
        self.assertAlmostEqual(rows["fm:system"]["quality_mmlu"], 50.0)

    def test_think_mode_scores_are_excluded(self):
        scores = load_quality(self.results_dir)[("qwen/qwen3.6-27b@4bit", LEGACY_MACHINE, "lmstudio")]
        self.assertAlmostEqual(scores["quality_pct"], 73.3)
        self.assertEqual(scores["quality_mode"], "no-think")

    def _write_quality(self, name, entries):
        (self.results_dir / "2026-09-14" / name).write_text(json.dumps(entries))

    def test_effort_low_is_joined_and_says_so(self):
        """gpt-oss cannot stop reasoning; its low-effort score is shown, with
        its mode, rather than dropped."""
        self._write_quality("quality-gptoss.json", [{
            "model": "openai/gpt-oss-20b@mxfp4", "backend": "lmstudio",
            "target": "openai/gpt-oss-20b@mxfp4", "mode": "effort-low",
            "composite": {"pct": 80.0, "ci95": [77.0, 82.7], "n": 750},
        }])
        scores = load_quality(self.results_dir)[("openai/gpt-oss-20b@mxfp4", LEGACY_MACHINE, "lmstudio")]
        self.assertAlmostEqual(scores["quality_pct"], 80.0)
        self.assertEqual(scores["quality_mode"], "effort-low")

    def test_no_think_beats_effort_low_without_mixing(self):
        """A model scored in both modes shows its no-think scores only -- not a
        no-think composite beside an effort-low code score."""
        self._write_quality("quality-code.json", [{
            "model": "qwen/qwen3.6-27b@4bit", "backend": "lmstudio",
            "target": "qwen/qwen3.6-27b@4bit", "mode": "effort-low",
            "code": {"pct": 90.0, "ci95": [85.0, 93.0], "n": 175},
        }])
        scores = load_quality(self.results_dir)[("qwen/qwen3.6-27b@4bit", LEGACY_MACHINE, "lmstudio")]
        self.assertEqual(scores["quality_mode"], "no-think")
        self.assertAlmostEqual(scores["quality_pct"], 73.3)
        self.assertNotIn("quality_code", scores)

    def test_code_scores_merge_without_blanking_the_composite(self):
        """quality-code.json carries only the code task; joining it must add
        quality_code, not wipe the GSM8K/MMLU scores from quality.json."""
        (self.results_dir / "2026-09-14" / "quality-code.json").write_text(
            json.dumps(
                [
                    {
                        "model": "qwen/qwen3.6-27b@4bit",
                        "backend": "lmstudio",
                        "target": "qwen/qwen3.6-27b@4bit",
                        "mode": "no-think",
                        "code": {"pct": 40.0, "ci95": [33.0, 47.4], "n": 175},
                    }
                ]
            )
        )
        scores = load_quality(self.results_dir)[("qwen/qwen3.6-27b@4bit", LEGACY_MACHINE, "lmstudio")]
        self.assertAlmostEqual(scores["quality_code"], 40.0)
        self.assertAlmostEqual(scores["quality_code_ci_low"], 33.0)
        self.assertAlmostEqual(scores["quality_pct"], 73.3)
        self.assertAlmostEqual(scores["quality_gsm8k"], 80.0)

    def test_a_larger_code_budget_is_its_own_measure(self):
        """A 16k run must sit beside the 4k score, not overwrite it."""
        date_dir = self.results_dir / "2026-09-14"
        for name, budget, pct in (("quality-code.json", 4096, 36.0),
                                  ("quality-code-16k.json", 16384, 52.0)):
            (date_dir / name).write_text(json.dumps([{
                "model": "qwen/qwen3.6-27b@4bit", "backend": "lmstudio",
                "target": "qwen/qwen3.6-27b@4bit", "mode": "no-think",
                "code": {"pct": pct, "ci95": [pct - 7, pct + 7], "n": 175,
                         "max_tokens": budget},
            }]))
        scores = load_quality(self.results_dir)[("qwen/qwen3.6-27b@4bit", LEGACY_MACHINE, "lmstudio")]
        self.assertAlmostEqual(scores["quality_code"], 36.0)
        self.assertAlmostEqual(scores["quality_code_16k"], 52.0)
        self.assertAlmostEqual(scores["quality_code_16k_ci_low"], 45.0)

    def test_a_partial_budget_run_is_flagged(self):
        """While a 16k run is still regenerating truncated answers its score
        is a lower bound; the dashboard needs to know that."""
        (self.results_dir / "2026-09-14" / "quality-code-16k.json").write_text(
            json.dumps([{
                "model": "qwen/qwen3.6-27b@4bit", "backend": "lmstudio",
                "target": "qwen/qwen3.6-27b@4bit", "mode": "no-think",
                "code": {"pct": 53.1, "ci95": [45.6, 60.4], "n": 175,
                         "max_tokens": 16384, "pending": 31},
            }]))
        scores = load_quality(self.results_dir)[("qwen/qwen3.6-27b@4bit", LEGACY_MACHINE, "lmstudio")]
        self.assertEqual(scores["quality_code_16k_pending"], 31)

    def test_scatter_measures_available(self):
        meta = build_meta(load_rows(self.results_dir, force=True))
        keys = {m["key"] for m in meta["measures"]}
        self.assertIn("quality_pct", keys)
        self.assertIn("total_s", keys)


@override_settings()
class ViewTests(SimpleTestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.results_dir = Path(self.tmpdir.name)
        date_dir = self.results_dir / "2026-08-03"
        date_dir.mkdir(parents=True)
        (date_dir / "sample.json").write_text(
            json.dumps(
                [
                    {
                        "model": "qwen/qwen3.6-27b@4bit",
                        "size": "1000tok",
                        "sized": True,
                        "prompt_tokens": 837,
                        "completion_tokens": 255,
                        "gen_tps": 18.4,
                        "ttft": 9.79,
                        "prefill_tps": 87.1,
                        "runs": 3,
                        "ttft_spread": 0.05,
                        "watts": None,
                        "energy_wh": None,
                        "incremental_wh": None,
                        "tokens_per_wh": None,
                    }
                ]
            )
        )
        self.override = override_settings(RESULTS_DIR=self.results_dir)
        self.override.enable()

    def tearDown(self):
        self.override.disable()
        self.tmpdir.cleanup()

    def test_index_ok(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)

    def test_api_rows_ok(self):
        response = self.client.get("/api/rows/")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(len(data["rows"]), 1)

    def test_api_new_mac_is_sourced_and_unmeasured(self):
        data = self.client.get("/api/new-mac/").json()
        self.assertEqual(set(data["machines"]), {"max128", "ultra96", "ultra256"})
        for cand in data["candidates"]:
            for machine, sp in cand["speed"].items():
                self.assertIn(sp["kind"], {"measured", "estimate"}, cand["id"])
                self.assertTrue(sp["source"].startswith("https://"), cand["id"])
            self.assertEqual(set(cand["fit"]), {"max128", "ultra96", "ultra256", "today"}, cand["id"])
        for score in data["published_scores"]["scores"].values():
            self.assertNotIn("ci95", score)
        for model in data["claude"]["models"]:
            self.assertIn("decode", model)

    def test_new_mac_missing_file_is_empty(self):
        from .loader import load_new_mac
        self.assertEqual(load_new_mac(self.results_dir / "nope.json"), {})

    # The catalog is hand-written, so the checks are on its shape: every
    # matrix cell names a model and an engine that exist, every pick and
    # experiment reference resolves, and every engine alias is unique.
    def test_api_options_is_consistent(self):
        data = self.client.get("/api/options/").json()
        self.assertNotIn("_about", data)
        engines = {e["id"] for e in data["engines"]}
        models = {m["id"] for m in data["models"]}
        harnesses = {h["id"] for h in data["harnesses"]}
        experiments = {x["id"] for x in data["experiments"]}
        problems = {p["id"] for p in data["current"]["problems"]}
        use_cases = {u["id"] for u in data["use_cases"]}
        statuses = {"current", "measured", "tried", "untested", "ruled-out", "shelved"}

        for key, cell in data["matrix"].items():
            model, engine = key.split("|")
            self.assertIn(model, models, key)
            self.assertIn(engine, engines, key)
            self.assertIn(cell["status"], statuses | {"no"}, key)
        for group in ("engines", "models", "harnesses"):
            for item in data[group]:
                self.assertIn(item["status"], statuses, item["id"])
        aliases = [a for e in data["engines"] for a in e.get("aliases", [])]
        self.assertEqual(len(aliases), len(set(aliases)))
        self.assertFalse(set(aliases) & engines)
        for uc in data["use_cases"]:
            if uc["pick"]:
                self.assertIn(uc["pick"]["engine"], engines, uc["id"])
                self.assertIn(uc["pick"]["harness"], harnesses, uc["id"])
                self.assertTrue(any(uc["pick"]["model"] in m["ids"] for m in data["models"]), uc["id"])
        for problem in data["current"]["problems"]:
            for x in problem["experiments"]:
                self.assertIn(x, experiments, problem["id"])
        for x in data["experiments"]:
            self.assertIn(x["status"], {"proposed", "queued", "running", "done"}, x["id"])
            for ref in x["addresses"]:
                self.assertIn(ref, problems | use_cases, x["id"])
        self.assertIn(data["current"]["engine"], engines)
        self.assertTrue(any(data["current"]["model"] in m["ids"] for m in data["models"]))

    # The Conclusions tab is hand-written prose plus references into the measured rows, so
    # check its shape: every pick and comparison names a variant and engine, and every
    # finding links to a tab that exists.
    def test_conclusions_have_the_shape_the_tab_renders(self):
        data = self.client.get("/api/options/").json()
        c = data["conclusions"]
        for key in ("headline", "machine", "updated", "picks", "compare", "findings", "caveats", "open"):
            self.assertTrue(c.get(key), key)
        for pick in c["picks"]:
            for key in ("role", "name", "variant", "engine", "engine_name", "used_by", "why"):
                self.assertTrue(pick.get(key), (pick.get("role"), key))
        for cmp in c["compare"]:
            for key in ("label", "variant", "engine"):
                self.assertTrue(cmp.get(key), key)
        tabs = {"config", "quality", "speed", "concurrency", "mail", "table", "archive"}
        for f in c["findings"]:
            self.assertIn(f["tab"], tabs, f["title"])
            self.assertTrue(f["tab_label"] and f["body"], f["title"])

    def test_api_concurrency_serves_the_sweep_rows(self):
        data = self.client.get("/api/concurrency/").json()
        self.assertIn("rows", data)
        for row in data["rows"]:
            for key in ("variant", "engine", "size", "concurrency", "agg_tps", "decode_tps", "ttft_p95", "failures"):
                self.assertIn(key, row)

    def test_api_mail_quality_serves_the_comparison(self):
        self.assertEqual(self.client.get("/api/mail-quality/").json(), {})
        real = Path(__file__).resolve().parents[2] / "results" / "2026-12-13" / "mailindex-quality.json"
        (self.results_dir / "2026-08-03" / "mailindex-quality.json").write_text(real.read_text())
        data = self.client.get("/api/mail-quality/").json()
        self.assertTrue(data["headline"] and data["recommendation"])
        for part in ("digest", "ocr"):
            self.assertEqual(len(data[part]["models"]), 2)
            for m in data[part]["models"]:
                self.assertIn("median_s", m)
                self.assertIn("engine", m)

    def test_options_missing_file_is_empty(self):
        from .loader import load_options
        self.assertEqual(load_options(self.results_dir / "nope.json"), {})

    def test_api_meta_ok(self):
        response = self.client.get("/api/meta/")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("version", data)
        self.assertIn("measures", data)
