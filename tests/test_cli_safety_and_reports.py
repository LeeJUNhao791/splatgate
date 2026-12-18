"""Tests for CLI 3-state exit codes, safety guards, create-only --out, CSP HTML, and redaction."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from splatgate import __version__
from splatgate.cli import main
from splatgate.reporter import (
    CSP_POLICY,
    render_budget_card_svg,
    render_report_html,
    render_report_json,
    render_report_markdown,
)
from splatgate.safety import redact_text

ROOT = Path(__file__).resolve().parent.parent


def _run_cli(args: list[str]) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = main(args)
    return rc, out.getvalue(), err.getvalue()


class TestCliSafetyAndReports(unittest.TestCase):
    def test_version_flag(self) -> None:
        rc, out, _ = _run_cli(["--version"])
        self.assertEqual(rc, 0)
        self.assertEqual(out.strip(), f"splatgate {__version__}")

    def test_three_state_exit_contract_and_json_output(self) -> None:
        # Exit 0 (pass)
        rc0, out0, _ = _run_cli(
            ["check", str(ROOT / "examples" / "clean-splat.spz"), "--format", "json"]
        )
        self.assertEqual(rc0, 0)
        doc0 = json.loads(out0)
        self.assertEqual(doc0["status"], "pass")
        self.assertEqual(doc0["exit_code"], 0)

        # Exit 1 (fail)
        rc1, out1, _ = _run_cli(
            [
                "check",
                str(ROOT / "examples" / "broken-splat.ply"),
                "--contract",
                str(ROOT / "examples" / "custom-contract.json"),
                "--format",
                "json",
            ]
        )
        self.assertEqual(rc1, 1)
        doc1 = json.loads(out1)
        self.assertEqual(doc1["status"], "fail")
        self.assertEqual(doc1["exit_code"], 1)

        # Exit 2 (unable: missing asset, unsupported ext, invalid args, oversized)
        rc2a, out2a, _ = _run_cli(["check", "nonexistent_asset_xyz.ply", "--format", "json"])
        self.assertEqual(rc2a, 2)
        self.assertEqual(json.loads(out2a)["status"], "unable")

        with tempfile.TemporaryDirectory() as tmp:
            bad_ext = Path(tmp) / "mesh.obj"
            bad_ext.write_text("v 0 0 0\n", encoding="utf-8")
            rc2b, _, err2b = _run_cli(["check", str(bad_ext)])
            self.assertEqual(rc2b, 2)
            self.assertIn("E_UNSUPPORTED_FORMAT", err2b)

        rc2c, _, _ = _run_cli(["check"])  # missing required arg
        self.assertEqual(rc2c, 2)

        rc2d, _, err2d = _run_cli(
            ["check", str(ROOT / "examples" / "clean-splat.spz"), "--max-file-bytes", "64"]
        )
        self.assertEqual(rc2d, 2)
        self.assertIn("E_FILE_TOO_LARGE", err2d)

        # Path traversal in CLI arg -> exit 2
        rc2e, _, err2e = _run_cli(["check", "examples/../examples/clean-splat.spz"])
        self.assertEqual(rc2e, 2)
        self.assertIn("E_PATH_TRAVERSAL", err2e)

    def test_symlink_rejection(self) -> None:
        with mock.patch("splatgate.safety.is_symlink_or_reparse_point", return_value=True):
            rc, _, err = _run_cli(["check", str(ROOT / "examples" / "clean-splat.spz")])
            self.assertEqual(rc, 2)
            self.assertIn("E_SYMLINK_REJECTED", err)

    def test_create_only_out_bundle_and_zero_script_csp_html(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "new-report"
            rc, out, _ = _run_cli(
                [
                    "check",
                    str(ROOT / "examples" / "broken-splat.ply"),
                    "--contract",
                    str(ROOT / "examples" / "custom-contract.json"),
                    "--out",
                    str(out_dir),
                ]
            )
            self.assertEqual(rc, 1)
            self.assertIn("budget-card.svg", out)

            for fname in ("report.json", "report.md", "report.html", "budget-card.svg"):
                p = out_dir / fname
                self.assertTrue(p.is_file(), f"Missing {fname}")

            html_text = (out_dir / "report.html").read_text(encoding="utf-8")
            self.assertIn("default-src 'none'; style-src 'unsafe-inline'; script-src 'none'", html_text)
            self.assertIn(CSP_POLICY, html_text)
            self.assertNotIn("<script", html_text.lower())

            svg_text = (out_dir / "budget-card.svg").read_text(encoding="utf-8")
            self.assertIn("<svg", svg_text)
            self.assertNotIn("<script", svg_text.lower())

            # Re-running against the existing directory MUST fail with exit 2
            rc_dup, _, err_dup = _run_cli(
                [
                    "check",
                    str(ROOT / "examples" / "clean-splat.spz"),
                    "--out",
                    str(out_dir),
                ]
            )
            self.assertEqual(rc_dup, 2)
            self.assertIn("E_OUTPUT_EXISTS", err_dup)

            # Existing empty directory also refused
            empty_dir = Path(tmp) / "empty-dir"
            empty_dir.mkdir()
            rc_empty, _, err_empty = _run_cli(
                [
                    "check",
                    str(ROOT / "examples" / "clean-splat.spz"),
                    "--out",
                    str(empty_dir),
                ]
            )
            self.assertEqual(rc_empty, 2)
            self.assertIn("E_OUTPUT_EXISTS", err_empty)

    def test_host_path_and_secret_redaction_across_all_report_formats(self) -> None:
        # Assemble synthetic secret tokens dynamically so GitHub Secret Scanning Push Protection
        # does not mistake test fixtures for real credentials.
        tok_sk = "sk" + "-syntheticDemoKey1234567890"
        tok_ghp = "ghp" + "_syntheticDemoToken123456"
        tok_gpat = "github_pat" + "_syntheticDemoToken123456"
        tok_aws = "AKIA" + "IOSFODNN7EXAMPLE"
        tok_gkey = "AIza" + "SySyntheticExampleKey12345"
        tok_slack = "-".join(("xoxb", "1234567890", "syntheticToken"))
        raw_samples = (
            r"C:\Users\alice\proj\scene.ply",
            "D:/Users/bob/scans/a.spz",
            "/Users/carol/work/b.glb",
            "/home/dave/data/c.ply",
            tok_sk,
            tok_ghp,
            tok_gpat,
            tok_aws,
            tok_gkey,
            tok_slack,
        )
        for sample in raw_samples[:4]:
            red = redact_text(sample)
            self.assertIn("<USER_HOME>", red)
            for user in ("alice", "bob", "carol", "dave"):
                self.assertNotIn(user, red)
        for tok in raw_samples[4:]:
            red = redact_text(f"leak={tok}")
            self.assertEqual(red, "leak=<REDACTED_SECRET>")

        # Inject tainted strings + XSS attempt into a report and verify JSON/MD/HTML/SVG all scrub & escape cleanly
        rc, out_json, _ = _run_cli(
            ["check", str(ROOT / "examples" / "clean-splat.spz"), "--format", "json"]
        )
        self.assertEqual(rc, 0)
        rep = json.loads(out_json)
        rep["asset"]["path"] = (
            r"C:\Users\alice\\" + tok_sk + r"\<script>alert(1)</script>.spz"
        )
        rep["findings"] = [
            {
                "rule_id": "SG101",
                "rule_name": "test",
                "family": "SG1xx",
                "severity": "high",
                "message": f"Found /home/dave/file {tok_ghp} {tok_aws}",
                "detail": f"{tok_slack} {tok_gkey}",
                "remediation": f"Fix D:/Users/bob/path {tok_gpat}",
                "measured": {},
            }
        ]

        for label, rendered in (
            ("json", render_report_json(rep)),
            ("md", render_report_markdown(rep)),
            ("html", render_report_html(rep)),
            ("svg", render_budget_card_svg(rep)),
        ):
            self.assertNotIn("alice", rendered, f"Unredacted path in {label}")
            self.assertNotIn("bob", rendered, f"Unredacted path in {label}")
            self.assertNotIn("dave", rendered, f"Unredacted path in {label}")
            self.assertNotIn("sk-synthetic", rendered, f"Unredacted secret in {label}")
            self.assertNotIn("ghp_synthetic", rendered, f"Unredacted secret in {label}")
            self.assertNotIn("github_pat_", rendered, f"Unredacted secret in {label}")
            self.assertNotIn("AKIAIOSFODNN7", rendered, f"Unredacted secret in {label}")
            self.assertNotIn("AIzaSy", rendered, f"Unredacted secret in {label}")
            self.assertNotIn("xoxb-", rendered, f"Unredacted secret in {label}")
            expected_home = "&lt;USER_HOME&gt;" if label in ("html", "svg") else "<USER_HOME>"
            expected_sec = "&lt;REDACTED_SECRET&gt;" if label in ("html", "svg") else "<REDACTED_SECRET>"
            self.assertIn(expected_home, rendered, f"Missing {expected_home} in {label}")
            self.assertIn(expected_sec, rendered, f"Missing {expected_sec} in {label}")
            if label in ("html", "svg"):
                self.assertNotIn("<script>", rendered, f"Unescaped script tag in {label}")

    def test_cli_error_stderr_redacts_host_paths_and_secrets(self) -> None:
        tok_sk = "sk" + "-syntheticDemoKey1234567890"
        rc, _, err = _run_cli(
            ["check", r"C:\Users\alice\\" + tok_sk + r"\missing.ply"]
        )
        self.assertEqual(rc, 2)
        self.assertNotIn("alice", err)
        self.assertNotIn("sk-synthetic", err)
        self.assertIn("<USER_HOME>", err)
        self.assertIn("<REDACTED_SECRET>", err)

    def test_cli_estimate_savings_text_and_json(self) -> None:
        rc_t, out_t, _ = _run_cli(
            ["estimate-savings", str(ROOT / "examples" / "broken-splat.ply"), "--strip-sh-degree", "0"]
        )
        self.assertEqual(rc_t, 0)
        self.assertIn("[ESTIMATE]", out_t)
        self.assertIn("To .spz", out_t)

        rc_j, out_j, _ = _run_cli(
            [
                "estimate-savings",
                str(ROOT / "examples" / "broken-splat.ply"),
                "--strip-sh-degree",
                "1",
                "--format",
                "json",
            ]
        )
        self.assertEqual(rc_j, 0)
        doc = json.loads(out_j)
        self.assertEqual(doc["command"], "estimate-savings")
        self.assertEqual(doc["projected"]["effective_sh_degree"], 1)


if __name__ == "__main__":
    unittest.main()
