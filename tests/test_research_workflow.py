"""Tests for the review/research workflow changes.

Covers the acceptance checks from the master-worker protocol that can be
exercised without a real model:

  1. Missing dependency: a dangling [[link]] is flagged to the reviewer and
     the planner before acceptance; resolved links reach the reviewer.
  2. Truncated planner output: a forced decision cannot submit a proof.
  6. Incorrect summary: the final discussion is reviewed against the cited
     repo items, and a NEEDS CORRECTION verdict triggers a revision.
     (Whether a real model *catches* a some -> every change needs a live run;
     here we check that the evidence reaches the reviewer and the verdict is
     acted on.)

plus the three-judgment review parser, operational-failure routing and the
research-mode submission gate.

Run with:  python -m unittest tests/test_research_workflow.py
"""

import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from openprover import prompts  # noqa: E402
from openprover.prover import Prover, Repo  # noqa: E402


# ── fakes ────────────────────────────────────────────────────────────

class FakeTUI:
    supports_streaming = False

    def __init__(self):
        self.step_entries = [{}]

    def __getattr__(self, name):
        return lambda *a, **k: None


class FakeLLM:
    """Returns queued responses and records every prompt it was sent."""

    model = "fake"
    context_length = 200_000
    answer_reserve = 4096

    def __init__(self, responses=()):
        self.responses = list(responses)
        self.prompts: list[str] = []
        self.labels: list[str] = []

    def call(self, prompt, system_prompt, label="", **_kw):
        self.prompts.append(prompt)
        self.labels.append(label)
        text = self.responses.pop(0) if self.responses else ""
        return {"result": text, "thinking": "", "cost": 0.0,
                "duration_ms": 1, "raw": {}, "finish_reason": "stop"}

    def clear_soft_interrupt(self):
        pass


class FakeBudget:
    def add_output_tokens(self, n):
        pass

    def status_str(self):
        return ""

    def summary_str(self):
        return "n/a"


def make_prover(tmp: Path, *, research=False, worker_responses=(),
                planner_responses=(), verifier=True) -> Prover:
    p = Prover.__new__(Prover)
    p.work_dir = tmp
    p.repo = Repo(tmp / "repo")
    p.tui = FakeTUI()
    p.worker_llm = FakeLLM(worker_responses)
    p.planner_llm = FakeLLM(planner_responses)
    p.budget = FakeBudget()
    p.research = research
    p.verifier = verifier
    p.mode = "prove"
    p.step_num = 1
    p._step_idx = 0
    p.lean_worker_tools = False
    p.theorem_text = "Every X is Y."
    p.whiteboard = "## Claims\n- [[claims/avg]] reviewed"
    p.proof_text = ""
    p._current_action_outputs = [{"action": "", "summary": "", "output": ""}]
    p._backoff_delay = p._rate_limit_backoff = p._transient_backoff = 4
    p._check_error_policy = lambda e: "fail"
    return p


REVIEW_ACCEPTED = (
    "EXACT CLAIM ESTABLISHED: ...\n"
    "LOCAL VALIDITY: VALID\n"
    "DEPENDENCY STATUS: ACCOUNTED_FOR\n"
    "ASSIGNMENT OUTCOME: ACHIEVED\n"
)
REVIEW_PARTIAL = (
    "LOCAL VALIDITY: VALID\n"
    "DEPENDENCY STATUS: ACCOUNTED_FOR\n"
    "ASSIGNMENT OUTCOME: PARTIAL\n"
)


# ── review parser ────────────────────────────────────────────────────

class TestReviewParser(unittest.TestCase):
    def test_accepted(self):
        r = prompts.parse_review(REVIEW_ACCEPTED)
        self.assertTrue(r.accepted)
        self.assertTrue(prompts.extract_verdict(REVIEW_ACCEPTED).startswith("VERDICT: ACCEPTED"))

    def test_markdown_and_long_names(self):
        text = ("**LOCAL VALIDITY:** VALID_RELATIVE_TO_LISTED_ASSUMPTIONS\n"
                "**DEPENDENCY STATUS:** EXPLICIT_OPEN_ASSUMPTIONS\n"
                "**ASSIGNMENT OUTCOME:** PARTIAL\n")
        r = prompts.parse_review(text)
        self.assertEqual((r.validity, r.dependencies, r.outcome),
                         ("VALID", "OPEN_ASSUMPTIONS", "PARTIAL"))
        self.assertEqual(r.status, "CONDITIONAL")

    def test_status_precedence(self):
        R = prompts.Review
        self.assertEqual(R("GAP_OR_ERROR", "MISSING_MATERIAL", "ACHIEVED").status, "GAP")
        self.assertEqual(R("UNDETERMINED", "MISSING_MATERIAL", "PARTIAL").status, "MISSING MATERIAL")
        self.assertEqual(R("VALID", "ACCOUNTED_FOR", "PARTIAL").status, "PARTIAL")
        self.assertEqual(R("VALID", "ACCOUNTED_FOR", "NOT_ACHIEVED").status, "NOT ACHIEVED")
        self.assertFalse(R("VALID", "OPEN_ASSUMPTIONS", "ACHIEVED").accepted)

    def test_not_achieved_is_not_achieved(self):
        r = prompts.parse_review("LOCAL VALIDITY: VALID\nDEPENDENCY STATUS: ACCOUNTED_FOR\n"
                                 "ASSIGNMENT OUTCOME: NOT ACHIEVED\n")
        self.assertEqual(r.outcome, "NOT_ACHIEVED")

    def test_last_occurrence_wins(self):
        text = REVIEW_PARTIAL + "\nOn reflection:\n" + REVIEW_ACCEPTED
        self.assertTrue(prompts.parse_review(text).accepted)

    def test_incomplete_review_and_legacy(self):
        self.assertIsNone(prompts.parse_review("LOCAL VALIDITY: VALID\n"))
        self.assertEqual(prompts.extract_verdict("blah\nVERDICT: CORRECT"), "VERDICT: CORRECT")
        self.assertEqual(prompts.extract_verdict("no verdict here"), "")


# ── check 1: reviewer receives the worker's materials ───────────────

class TestReviewerContext(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def test_reviewer_gets_same_materials_and_missing_flagged(self):
        p = make_prover(self.tmp, worker_responses=[
            "Proof using [[lemmas/b]] ...",   # worker
            REVIEW_ACCEPTED,                  # reviewer
        ])
        p.repo.write_item("lemmas/a", "LEMMA-A-TEXT")
        p.repo.write_item("lemmas/b", "LEMMA-B-TEXT")
        task = {"description": "Use [[lemmas/a]] and [[lemmas/missing]]."}
        wresp = p._run_worker(task, "worker_1_0", self.tmp / "w.md")

        self.assertEqual(wresp["missing_refs"], ["lemmas/missing"])
        self.assertIn("LEMMA-A-TEXT", p.worker_llm.prompts[0])
        notes = Prover._operational_notes(wresp)
        self.assertIn("MISSING MATERIAL", notes)
        self.assertIn("[[lemmas/missing]]", notes)

        vresps = p._run_verifiers([task], [wresp], self.tmp)
        self.assertIn(0, vresps)
        review_prompt = p.worker_llm.prompts[1]
        self.assertIn("LEMMA-A-TEXT", review_prompt)   # same as worker got
        self.assertIn("LEMMA-B-TEXT", review_prompt)   # cited by the worker
        self.assertIn("[[lemmas/missing]]", review_prompt)
        self.assertIn("MISSING_MATERIAL", review_prompt)


# ── operational failures are not sent for review ────────────────────

class TestOperationalFailures(unittest.TestCase):
    def test_errored_worker_skipped(self):
        p = make_prover(Path(tempfile.mkdtemp()))
        wresp = {"result": "Worker error: OpenRouter stopped sending data for 60s",
                 "error": "OpenRouter stopped sending data for 60s"}
        self.assertEqual(p._run_verifiers([{"description": "t"}], [wresp], p.work_dir), {})
        self.assertEqual(p.worker_llm.prompts, [])
        self.assertIn("OPERATIONAL FAILURE", Prover._operational_notes(wresp))

    def test_incomplete_worker_flagged_to_reviewer(self):
        p = make_prover(Path(tempfile.mkdtemp()), worker_responses=[REVIEW_PARTIAL])
        wresp = {"result": "half a proof", "error": "",
                 "incomplete": "it hit the output-token limit"}
        p._run_verifiers([{"description": "t"}], [wresp], p.work_dir)
        self.assertIn("Operational Note", p.worker_llm.prompts[0])
        self.assertIn("INCOMPLETE OUTPUT", Prover._operational_notes(wresp))


# ── check 2: truncated planner output cannot submit ─────────────────

class TestTruncatedPlanner(unittest.TestCase):
    def test_submit_refused_after_truncation(self):
        tmp = Path(tempfile.mkdtemp())
        p = make_prover(tmp)
        p.repo.write_item("proofs/main", "A proof.")
        p._planner_truncated = True
        step_dir = tmp / "steps" / "step_001"
        step_dir.mkdir(parents=True)
        result = p._execute_plans(
            [{"action": "submit_proof", "proof_slug": "proofs/main"}], step_dir, None)
        self.assertEqual(result, "continue")
        self.assertFalse((tmp / "PROOF.md").exists())
        self.assertIn("refused", p._current_action_outputs[-1]["output"])

    def test_submit_allowed_when_not_truncated(self):
        tmp = Path(tempfile.mkdtemp())
        p = make_prover(tmp)
        p.repo.write_item("proofs/main", "A proof.")
        p._planner_truncated = False
        step_dir = tmp / "steps" / "step_001"
        step_dir.mkdir(parents=True)
        result = p._execute_plans(
            [{"action": "submit_proof", "proof_slug": "proofs/main"}], step_dir, None)
        self.assertEqual(result, "stop")
        self.assertTrue((tmp / "PROOF.md").exists())


# ── research-mode submission gate ───────────────────────────────────

class TestResearchSubmitGate(unittest.TestCase):
    def _submit(self, review_text):
        tmp = Path(tempfile.mkdtemp())
        p = make_prover(tmp, research=True, worker_responses=[review_text])
        p.repo.write_item("proofs/main", "Proof citing [[lemmas/a]].")
        p.repo.write_item("lemmas/a", "LEMMA-A-TEXT")
        step_dir = tmp / "steps" / "step_001"
        step_dir.mkdir(parents=True)
        result = p._handle_submit_proof({"proof_slug": "proofs/main"}, step_dir)
        return p, tmp, result

    def test_partial_review_blocks_submission(self):
        p, tmp, result = self._submit(REVIEW_PARTIAL)
        self.assertEqual(result, "continue")
        self.assertFalse((tmp / "PROOF.md").exists())
        self.assertIn("LEMMA-A-TEXT", p.worker_llm.prompts[0])
        self.assertIn("Every X is Y.", p.worker_llm.prompts[0])

    def test_accepted_review_allows_submission(self):
        p, tmp, result = self._submit(REVIEW_ACCEPTED)
        self.assertEqual(result, "stop")
        self.assertTrue((tmp / "PROOF.md").exists())


# ── check 6: final discussion is reviewed against the records ───────

class TestDiscussionReview(unittest.TestCase):
    DRAFT = "We showed that every pair has many common neighbours [[claims/avg]]."

    def _run(self, review_text, revision="Corrected: some pair [[claims/avg]]."):
        tmp = Path(tempfile.mkdtemp())
        p = make_prover(tmp, research=True,
                        worker_responses=[review_text],
                        planner_responses=[self.DRAFT, revision])
        p.repo.write_item("claims/avg",
                          "CLAIM: the AVERAGE common-neighbour count is large, "
                          "hence SOME pair has many common neighbours.")
        p._write_discussion()
        return p, tmp

    def test_reviewer_sees_cited_claim_and_revision_applied(self):
        p, tmp = self._run("The claim is about some pair, not every pair.\n"
                           "DISCUSSION VERDICT: NEEDS CORRECTION")
        review_prompt = p.worker_llm.prompts[0]
        self.assertIn("AVERAGE common-neighbour count", review_prompt)
        self.assertIn(self.DRAFT, review_prompt)
        # The synthesis writer got exact claim text, not just summaries.
        self.assertIn("AVERAGE common-neighbour count", p.planner_llm.prompts[0])
        final = (tmp / "DISCUSSION.md").read_text()
        self.assertIn("Corrected: some pair", final)
        self.assertIn("not re-reviewed", final)
        self.assertEqual((tmp / "DISCUSSION_DRAFT.md").read_text(), self.DRAFT)
        self.assertTrue((tmp / "DISCUSSION_REVIEW.md").exists())

    def test_accepted_discussion_marked_reviewed(self):
        p, tmp = self._run("none found\nDISCUSSION VERDICT: ACCEPTED")
        final = (tmp / "DISCUSSION.md").read_text()
        self.assertIn("Reviewed against the cited repo items", final)
        self.assertIn(self.DRAFT, final)
        self.assertEqual(len(p.planner_llm.prompts), 1)  # no revision call

    def test_no_verdict_marked_unreviewed(self):
        _, tmp = self._run("I could not decide.")
        self.assertIn("Unreviewed", (tmp / "DISCUSSION.md").read_text())

    def test_no_verifier_skips_review(self):
        tmp = Path(tempfile.mkdtemp())
        p = make_prover(tmp, verifier=False, planner_responses=[self.DRAFT])
        p._write_discussion()
        self.assertEqual((tmp / "DISCUSSION.md").read_text(), self.DRAFT)
        self.assertEqual(p.worker_llm.prompts, [])


# ── prompts: research flag only changes research runs ───────────────

class TestResearchPrompts(unittest.TestCase):
    def test_research_planner_prompt(self):
        b = prompts.planner_system_prompt(research=True)
        self.assertNotIn("Never do mathematical reasoning", b)
        self.assertNotIn("Every competition problem has a solution", b)
        self.assertIn("EXACT OBJECTIVE", b)
        self.assertIn("at most two targeted repairs", b)

    def test_default_planner_prompt_keeps_competition_style(self):
        a = prompts.planner_system_prompt()
        self.assertIn("Never do mathematical reasoning", a)
        self.assertIn("Every competition problem has a solution", a)
        self.assertNotIn("EXACT OBJECTIVE", a)

    def test_research_worker_prompt(self):
        w = prompts.worker_system_prompt(research=True)
        self.assertIn("OPEN ASSUMPTIONS", w)
        self.assertIn("Do not label your own output correct", w)


if __name__ == "__main__":
    unittest.main()
