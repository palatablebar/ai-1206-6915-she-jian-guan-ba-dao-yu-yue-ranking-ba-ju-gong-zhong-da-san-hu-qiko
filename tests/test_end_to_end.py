"""End-to-end integration tests for archery_range_rank pipeline, HTTP API, and CLI."""

import json
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

from archery_range_rank.cli import main as cli_main
from archery_range_rank.http_server import ArcheryHttpServer
from archery_range_rank.ranker_flow import ArcheryRankingPipeline


class TestEndToEndArcheryPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "e2e.sqlite3"
        self.export_path = Path(self.tmp_dir.name) / "e2e_journal.json"
        self.pipeline = ArcheryRankingPipeline(db_path=self.db_path)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_clean_demo_pipeline_diversifies_and_excludes_maintenance_lanes(self) -> None:
        # 11:00Z - 12:00Z overlaps L-18-B1 [11:00, 12:00) and L-50-D2 [04:00Z, 06:00Z) does not
        res = self.pipeline.rank_request(
            {
                "request_id": "REQ-E2E-1",
                "archer_id": "ARCH-101",
                "bow_type": "反曲弓",
                "target_distance_m": "18m",
                "draw_weight_lbs": 36,
                "preferred_slot_start": "2026-12-06T11:00:00Z",
                "preferred_slot_end": "2026-12-06T12:00:00Z",
                "top_k": 6,
            }
        )
        blocked_ids = {b["lane_id"] for b in res["maintenance_rerank"]["blocked_lanes"]}
        avail_ids = [a["lane_id"] for a in res["maintenance_rerank"]["available_lanes"]]
        self.assertIn("L-18-B1", blocked_ids)
        self.assertNotIn("L-18-B1", avail_ids)
        self.assertTrue(res["diversification"]["quota_report"]["conserved"])
        self.assertTrue(self.pipeline.journal_service.verify_chain().valid)

    def test_degraded_pipeline_handles_ood_and_zero_variance_gracefully(self) -> None:
        out = self.pipeline.run_degraded()
        results = out["dirty_request_results"]
        self.assertEqual(len(results), 3)
        ood_res = results[1]
        self.assertTrue(ood_res["ranking"]["is_ood"])
        self.assertEqual(ood_res["ranking"]["rejection_reason"], "OOD_UNSUPPORTED_BOW_SPEC")
        self.assertEqual(ood_res["maintenance_rerank"]["available_lanes"], [])
        self.assertIn("ZERO_VARIANCE_FEATURE:lux_level", out["constant_telemetry_profile"]["diagnostics"])
        self.assertTrue(out["journal_chain"]["valid"])

    def test_policy_change_broadcast_invalidates_downstream_caches(self) -> None:
        req = {
            "request_id": "REQ-PROP-1",
            "archer_id": "ARCH-PROP",
            "bow_type": "recurve",
            "target_distance_m": 18,
            "preferred_slot_start": "2026-12-06T10:00:00Z",
            "preferred_slot_end": "2026-12-06T11:00:00Z",
            "top_k": 5,
        }
        first = self.pipeline.rank_request(req, use_cache=True)
        self.assertEqual(first["policy_version"], 1)
        self.assertGreaterEqual(self.pipeline.ranker_service.cache_size(), 1)
        self.assertGreaterEqual(self.pipeline.rerank_service.cache_size(), 1)
        self.assertGreaterEqual(self.pipeline.journal_service.cache_size(), 1)

        new_policy = dict(self.pipeline.policy_vault.get_active_edition().payload)
        new_policy["temperature"] = 2.1
        new_policy["peak_hour_boost"] = 0.35
        v2, receipt = self.pipeline.publish_policy(new_policy, expected_version=1, note="adjust T")

        self.assertEqual(v2.version, 2)
        self.assertEqual(
            receipt.invalidated_modules,
            ("lane_match_ranker", "target_maint_rerank", "archery_rank_journal"),
        )
        self.assertEqual(self.pipeline.ranker_service.cache_size(), 0)
        self.assertEqual(self.pipeline.rerank_service.cache_size(), 0)
        self.assertEqual(self.pipeline.journal_service.cache_size(), 0)

        second = self.pipeline.rank_request(req, use_cache=True)
        self.assertFalse(second["ranking"]["cache_hit"])
        self.assertEqual(second["config_hash"], v2.config_hash)

    def test_batch_invariance_end_to_end(self) -> None:
        reqs = [
            {
                "request_id": "REQ-B1",
                "archer_id": "A1",
                "bow_type": "recurve",
                "target_distance_m": 18,
                "preferred_slot_start": "2026-12-06T10:00:00Z",
                "preferred_slot_end": "2026-12-06T11:00:00Z",
            },
            {
                "request_id": "REQ-B2",
                "archer_id": "A2",
                "bow_type": "compound",
                "target_distance_m": 50,
                "preferred_slot_start": "2026-12-06T10:00:00Z",
                "preferred_slot_end": "2026-12-06T11:00:00Z",
            },
        ]
        unpadded = self.pipeline.rank_batch_invariant(reqs, pad_to_slots=0)
        padded = self.pipeline.rank_batch_invariant(reqs, pad_to_slots=16)
        for u, p in zip(unpadded, padded):
            self.assertAlmostEqual(u["free_energy"], p["free_energy"], places=8)
            self.assertEqual(u["scores"], p["scores"])

    def test_http_server_routes_and_optimistic_lock_conflict(self) -> None:
        server = ArcheryHttpServer(("127.0.0.1", 0), self.pipeline, default_export_path=str(self.export_path))
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                health = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(health["status"], "ok")
                self.assertEqual(health["wal_mode"].lower(), "wal")

            rank_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/rank/lanes",
                data=json.dumps({"bow_type": "复合弓", "target_distance_m": 50, "top_k": 5}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(rank_req, timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                ranked = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(ranked["sanitized_request"]["bow_type"], "compound")

            stale_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/policy/publish",
                data=json.dumps(
                    {
                        "expected_version": 99,
                        "payload": self.pipeline.policy_vault.get_active_edition().payload,
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as http_err:
                urllib.request.urlopen(stale_req, timeout=3)
            self.assertEqual(http_err.exception.code, 409)
        finally:
            server.shutdown()
            server.server_close()

    def test_cli_demo_and_degraded_commands_succeed(self) -> None:
        rc_demo = cli_main(["--db-path", str(self.db_path), "demo", "--export-path", str(self.export_path)])
        rc_deg = cli_main(["--db-path", str(self.db_path), "degraded"])
        self.assertEqual(rc_demo, 0)
        self.assertEqual(rc_deg, 0)
        self.assertTrue(self.export_path.is_file())


if __name__ == "__main__":
    unittest.main()
