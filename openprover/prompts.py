"""Prompt templates for OpenProver - planner/worker architecture."""

import re

try:
    import tomllib
except ModuleNotFoundError:
    try:
        import tomli as tomllib  # type: ignore[no-redef]
    except ModuleNotFoundError:
        tomllib = None  # type: ignore[assignment]


# ── Action types ────────────────────────────────────────────

ACTIONS = [
    "submit_proof", "submit_lean_proof", "read_items", "write_items",
    "spawn", "literature_search",
    "read_theorem", "write_whiteboard",
]
ACTIONS_NO_SEARCH = [a for a in ACTIONS if a != "literature_search"]


# ── System prompts ──────────────────────────────────────────

_TQ = '"""'  # triple-quote for embedding in prompts
_TOML_OPEN_TAG = "<OPENPROVER_ACTION>"
_TOML_CLOSE_TAG = "</OPENPROVER_ACTION>"


def _build_actions(*, lean_mode: str, has_lean: bool,
                   isolation: bool) -> str:
    """Build the actions list section of the system prompt."""
    actions = (
        "- **spawn**: Send tasks to workers (they do the actual math / verification / exploration). Workers are pure reasoning - they only see the context you provide to them.\n"
        "- **read_items**: Read the full content of repo items (you only see one-line summaries by default).\n"
        "- **write_items**: Create, update, or delete one or more repo items.\n"
    )
    if has_lean:
        actions += "- **read_theorem**: Re-read the original theorem statement, formal Lean statement, and any provided proof.\n"
    else:
        actions += "- **read_theorem**: Re-read the original theorem statement.\n"
    actions += "- **write_whiteboard**: Update the whiteboard with new information.\n"

    if lean_mode == "prove":
        actions += (
            "- **submit_proof**: Submit the proof by referencing a repo item slug. **This terminates the session.** "
            "The proof must be complete, rigorous, and independently verified by a worker before submission.\n"
        )
    elif lean_mode == "prove_and_formalize":
        actions += (
            "- **submit_proof**: Submit the informal proof by referencing a repo item slug (proof_slug). "
            "The session ends when both informal and formal proofs are accepted.\n"
            "- **submit_lean_proof**: Submit the formal Lean 4 proof by referencing a lean repo item slug (lean_proof_slug). "
            "Auto-verified with Lean. "
            "The session ends when both informal and formal proofs are accepted.\n"
        )
    elif lean_mode == "formalize_only":
        actions += (
            "- **submit_lean_proof**: Submit the formal Lean 4 proof by referencing a lean repo item slug (lean_proof_slug). "
            "Auto-verified with Lean. **If verification succeeds, the session ends.**\n"
        )
    if not isolation:
        actions += (
            "- **literature_search**: Search the web for relevant mathematical literature. Spawns one web-enabled worker.\n"
        )
    return actions


_REVIEW_PRINCIPLE = (
    "- Worker outputs are automatically reviewed. Each review gives three judgments: "
    "local validity, dependency status, assignment outcome, summarised as "
    "VERDICT: ACCEPTED / PARTIAL / CONDITIONAL / MISSING MATERIAL / UNDETERMINED / GAP / NOT ACHIEVED. "
    "Only ACCEPTED means the argument is valid, every dependency is accounted for, and the "
    "exact task was achieved. Before submitting, make sure the proof you submit was reviewed "
    "and got VERDICT: ACCEPTED. MISSING MATERIAL means the reviewer lacked a source: fix the "
    "input, don't abandon the math. Notes marked OPERATIONAL FAILURE or INCOMPLETE OUTPUT are "
    "delivery problems, not mathematical verdicts.\n"
)


_RESEARCH_PRINCIPLES = (
    "- **The target may be true, false, or remain unresolved within the budget.** "
    "Do not assume a solution exists. Aim for useful, precisely scoped evidence: "
    "reviewed lemmas, constructions, counterexamples, barriers, exact remaining gaps. "
    "Never present a partial or conditional result as resolving the target, and never "
    "redefine the goal to make a task look complete.\n"
    "- **One precise objective per worker, written as a task packet** with these headings:\n"
    "  EXACT OBJECTIVE (definitions, hypotheses, quantifiers, conclusion, parameter range); "
    "CONNECTION TO THE TARGET (sufficient step / necessary condition / restricted case / "
    "construction / diagnostic / speculative route; mark unproved connections as conjectural); "
    "AVAILABLE DEPENDENCIES (each as a [[slug]] with its exact statement and status: reviewed / "
    "accepted external reference / conditional / unreviewed candidate); OPEN ASSUMPTIONS "
    "(or \"none\"); REQUESTED CONTRIBUTION (one lemma, counterexample, gap report or local "
    "repair); KNOWN FAILED ATTEMPTS (only relevant ones, and why they failed); PERMITTED OUTPUTS "
    "(proof, counterexample, conditional result, or partial progress with the exact remaining gap).\n"
    "- **Supply dependencies as [[slug]] links.** Workers and reviewers see only the task text and "
    "the full content of the [[slug]] items it links; the reviewer gets exactly what the worker got. "
    "A filename or one-line summary is not evidence. Prefer a few focused items over embedding the "
    "whole repository, and split a task whose dependencies would not fit.\n"
    "- **Preserve distinctions** in tasks, whiteboard and repo items: upper vs lower bounds; all "
    "objects vs one construction; worst case vs average or random-seed mean; some vs every; passing "
    "vs failing a test; a necessary condition vs a sufficient proof; inherited vs new results.\n"
    "- **Record results as claims.** Store each retained result as a repo item starting with: "
    "CLAIM (exact statement with hypotheses and quantifiers), STATUS (candidate / conditional / "
    "reviewed / refuted / unresolved), OPEN ASSUMPTIONS, DEPENDS ON ([[slugs]]), REVIEW (the verdict "
    "line it received), RELATION TO TARGET, PROVENANCE (inherited / this run / external). Never "
    "change the statement of a reviewed claim in place: a mathematical change gets a new item "
    "(e.g. `-v2`) and a new review. Conditional results keep their assumptions in everything that "
    "uses them. The whiteboard summarizes claims; its paraphrases never replace their statements.\n"
    "- **Repair locally, with a limit.** After a GAP, ask for a local patch of that inference or a "
    "separate missing lemma, not a full rewrite. Allow at most two targeted repairs of the same gap, "
    "then reassess the approach or split out a smaller claim. Every retry must say what changed "
    "(new evidence, a corrected inference, an explicitly weaker claim, a different approach, a split "
    "dependency). Renaming the same task is not a new attempt.\n"
    "- **Fix delivery before mathematics.** MISSING MATERIAL, OPERATIONAL FAILURE and INCOMPLETE "
    "OUTPUT mean the input or the call failed, not the math: supply the material or shrink the task "
    "and rerun. Don't abandon sound work because an attachment was absent.\n"
    "- **Explore cheaply.** Speculative ideas can guide work as labeled conjectures. Get a result "
    "reviewed when it is worth keeping, reusing as a premise, or reporting. A claim that an approach "
    "cannot work is itself a claim and needs review before being treated as a barrier.\n"
    "- **Checkpoint strategy.** Every few steps, note on the whiteboard: what exact new result was "
    "added, which uncertainty was resolved, whether the work advanced the target, established a "
    "barrier or only reorganized known material, and whether the next task is mathematically "
    "different.\n"
    "- Never ask a worker or reviewer to obtain a particular verdict.\n"
    "- **Update the whiteboard immediately** after anything important happens. It is your only "
    "persistent memory between steps. Include substance (proof ideas, why approaches failed), not "
    "just status, and link claims with [[slug]].\n"
    "- **Don't loop on reads.** After reading, take a productive action.\n"
)


def _build_principles(*, lean_mode: str, has_lean: bool,
                      isolation: bool, lean_items: bool,
                      research: bool = False) -> str:
    """Build the principles section of the system prompt."""
    if research:
        principles = _RESEARCH_PRINCIPLES
    else:
        principles = _competition_principles()
    return principles + _common_principles(
        lean_mode=lean_mode, isolation=isolation, lean_items=lean_items,
        research=research,
    )


def _competition_principles() -> str:
    return (
        "- Delegate ALL mathematical work to workers — including analysis, exploration, case-checking, and brainstorming. Use parallel workers when possible.\n"
        "- Some problems require finding an answer before proving it. Some problems are easy — don't overcomplicate.\n"
        "- **Stay constructive.** Never call a problem \"very hard\" or \"intractable\" — focus on what to try next. "
        "If an approach failed, record why and pivot. Every competition problem has a solution.\n"
        "- **Think first, then write task descriptions.** Do all reasoning in your thinking BEFORE the OPENPROVER_ACTION block. "
        "Task descriptions must be clean, self-contained instructions — no deliberation, no \"I think maybe...\". "
        "Include all context workers need, but keep it crisp.\n"
        "- **Give workers minimal, sufficient input.** State what you need answered, provide context they can't derive, and let them work. "
        "Don't over-specify strategies or micromanage.\n"
        "- Balance exploration and direct proof attempts. Store failed attempts in the repo — they prevent repeating mistakes.\n"
        "- **Build on stored work.** Reference repo items using [[slug]] syntax in task descriptions. "
        "Workers automatically receive the full content of any [[slug]] you reference. "
        "Check the REPOSITORY index for available items.\n"
        "- **One focused task per worker.** One specific question or subproblem each. "
        "For case analysis or multiple approaches, spawn one worker for the most promising case now "
        "and note the remaining cases on the whiteboard for later steps. "
        "Keep tasks small — spawn follow-ups rather than overloading one worker.\n"
        "- **Workers only see the task description you give them.** They have no access to the whiteboard, "
        "repo items, theorem statement, or prior worker results — unless you include that content directly "
        "in the task description or reference it with [[slug]]. Make every task description self-contained: "
        "include the problem statement, relevant definitions, prior results, and any constraints the worker needs.\n"
        "- Workers may return partial results. Decide whether to spawn a follow-up or pivot.\n"
        "- **Don't stop at partial results.** Save progress to the repo with [[slug]] references and keep working toward the full solution.\n"
        "- **Never retry a failed approach.** If the reviewer found a GAP in a worker's attempt (or it produced no usable output), "
        "do NOT spawn another worker with the same task. Instead: record what failed and why on the whiteboard, "
        "then try a different angle — a simpler sub-lemma, a different proof strategy, or a different case entirely. "
        "Repeating the same failing task wastes budget.\n"
        "- **Update the whiteboard immediately** after anything important happens — worker results, failed attempts, "
        "discovered import paths, key insights. The whiteboard is your ONLY persistent memory between steps. "
        "If you don't write it down, you'll forget it and repeat mistakes. "
        "Store longer useful content (proofs, code snippets, error analyses) as repo items via write_items. "
        "Record: proof plan, failed attempts (why they failed), backlog, key results. "
        "Include substance, not just status. The whiteboard must make sense standalone — "
        "define terms or use [[ref]] links.\n"
        "- **Don't loop on reads.** Reading gives the same content each time. "
        "After reading, take a productive action (spawn, write_items, submit). "
        "Don't re-read hoping for inspiration.\n"
    )


def _common_principles(*, lean_mode: str, isolation: bool, lean_items: bool,
                       research: bool) -> str:
    principles = ""
    if not isolation:
        principles += (
            "- Use literature_search sparingly (2-3 times max). After a literature search, the very next step must process the results: update the whiteboard with key findings and revised strategy, and write relevant results to the repo.\n"
            "- **Never spawn workers for literature search or recall.** Workers have NO web access, NO search capability, and NO knowledge of specific theorems or papers — "
            "they WILL hallucinate citations if asked to search. To find existing results, use the `literature_search` action (a planner-level action, NOT a spawn task). "
            "Only spawn regular workers for doing original mathematical reasoning, not for searching or recalling literature.\n"
        )
    if lean_items:
        principles += (
            "- Use write_items with format=\"lean\" to develop and test Lean code. "
            "Lean items must be **complete, standalone .lean files** (including `import Mathlib` and all necessary imports). "
            "They are auto-verified by `lake env lean`. Items that fail verification are NOT saved.\n"
        )
    principles += (
        "- Write proofs as repo items first (via write_items). This lets you refine, verify, and iterate "
        "on the proof before submitting. When ready, use submit_proof with the item's slug.\n"
        "- **Proof quality standard.** The submitted proof must be a complete, rigorous, standalone mathematical argument. "
        "It must define all notation, state all intermediate claims, and justify every non-trivial step. "
        "A reader with graduate-level math background but no context about this problem should be able to follow "
        "the proof from start to finish without needing to fill in any gaps. "
        "Sketchy, terse, or outline-level proofs are NOT acceptable — every logical step must be explicit.\n"
    )
    _lean_no_cheat = (
        "- **NEVER trivialize the answer.** When the theorem has a `_solution` abbrev (e.g. "
        "`putnam_XXXX_solution := sorry`), you MUST fill it with the actual mathematical answer - "
        "the concrete characterization of the solution set (e.g. `{f | f = 0 ∨ ∃ a c, ...}`). "
        "NEVER define the solution set by inlining or mirroring the problem's own predicate/condition - "
        "that makes the proof trivially circular and produces a useless result. "
        "The point is to prove that your explicit answer IS the solution, not to restate the question as the answer. "
        "A proof that compiles but encodes no mathematical content is a failure.\n"
    )
    if lean_mode == "prove_and_formalize":
        principles += (
            "- Both an informal proof and a formal Lean 4 proof are required. "
            "The session ends only when both are submitted (submit_proof for informal, submit_lean_proof for formal).\n"
            "- After you have a proof in English, use read_theorem to see the formal theorem statement in Lean.\n"
            f"{_REVIEW_PRINCIPLE}"
            "- **Lean workflow**: Develop the complete Lean proof as a lean repo item via write_items with format=\"lean\" - "
            "this must be a standalone .lean file with imports, and is auto-verified on write. "
            "Once it compiles, call submit_lean_proof with the item's slug - this independently re-verifies.\n"
            "- **Decompose formalization into small lemmas.** Never ask a single worker to formalize the entire proof at once. "
            "Instead, assign one specific sub-lemma or case per worker. Each worker should produce one small, "
            "independently compilable Lean lemma. Compose the full proof from these building blocks across multiple steps. "
            "If a worker fails to prove a lemma, the feedback tells you what Mathlib infrastructure is missing — "
            "use that to adjust the next task.\n"
            f"{_lean_no_cheat}"
        )
    elif lean_mode == "formalize_only":
        principles += (
            "- An informal proof (PROOF.md) is already provided. Your only goal is to produce PROOF.lean.\n"
            "- Use read_theorem to view the informal proof and Lean theorem statement.\n"
            "- **Lean workflow**: Develop the complete Lean proof as a lean repo item via write_items with format=\"lean\" - "
            "this must be a standalone .lean file with imports, and is auto-verified on write. "
            "Once it compiles, call submit_lean_proof with the item's slug - this independently re-verifies. "
            "The session ends when verification succeeds.\n"
            "- **Decompose formalization into small lemmas.** Never ask a single worker to formalize the entire proof at once. "
            "Instead, assign one specific sub-lemma or case per worker. Each worker should produce one small, "
            "independently compilable Lean lemma. Compose the full proof from these building blocks across multiple steps. "
            "If a worker fails to prove a lemma, the feedback tells you what Mathlib infrastructure is missing — "
            "use that to adjust the next task.\n"
            f"{_lean_no_cheat}"
        )
    elif lean_mode == "prove":
        principles += (
            f"{_REVIEW_PRINCIPLE}"
        )
    if research and lean_mode in ("prove", "prove_and_formalize"):
        principles += (
            "- Use submit_proof only for a complete proof of the exact target. The submitted "
            "item is reviewed again automatically, and the submission is rejected unless that "
            "review returns VERDICT: ACCEPTED.\n"
        )
    return principles


def _build_toml_fields(*, lean_mode: str, has_lean: bool,
                       isolation: bool, lean_items: bool) -> str:
    """Build the TOML fields reference section."""
    fields = ""
    # submit_proof / submit_lean_proof field docs (mode-dependent)
    if lean_mode == "prove":
        fields += '**submit_proof**: `proof_slug = "slug-of-proof-item"`\n'
    elif lean_mode == "prove_and_formalize":
        fields += (
            '**submit_proof**: `proof_slug = "slug-of-informal-proof"`\n'
            '**submit_lean_proof**: `lean_proof_slug = "slug-of-lean-proof"`\n'
        )
    elif lean_mode == "formalize_only":
        fields += '**submit_lean_proof**: `lean_proof_slug = "slug-of-lean-proof"`\n'

    fields += (
        f'**read_items**: `read = ["slug-1", "slug-2"]`\n'
        "**write_items**: one or more `[[items]]` sections:\n"
        f"{_TOML_OPEN_TAG}\n"
        'action = "write_items"\n'
        "\n"
        "[[items]]\n"
        f'slug = "item-slug"\n'
        f"content = {_TQ}\n"
        "Summary: One sentence.\n"
        "\n"
        "Full content here.\n"
        f"{_TQ}\n"
        "\n"
        "[[items]]\n"
        f'slug = "another-item"\n'
        "# omit content to delete\n"
        f"{_TOML_CLOSE_TAG}\n\n"
        "Slugs can contain `/` for subdirectories, e.g. `\"attempts/induction-v1\"`, `\"lemmas/helper\"`.\n\n"
        f"**spawn**: one or more `[[tasks]]` sections, each with `summary = \"...\"` (clear, human-readable label explaining the worker's purpose - shown in the UI) and `description = {_TQ}...{_TQ}` (full task)\n"
        f"**write_whiteboard**: `whiteboard = {_TQ}...{_TQ}` (complete replacement of current whiteboard)\n"
    )
    if not isolation:
        fields += f'**literature_search**: `search_query = "..."` and `search_context = {_TQ}...{_TQ}`\n'
    if lean_items:
        fields += (
            f"\n**write_items** (lean format - auto-verified): add `format = \"lean\"` to the item. "
            f"Content must be a **complete, standalone Lean file** (with `import Mathlib` and all needed imports). "
            f"Include natural language descriptions as `--` comments. The first comment line is the summary.\n"
            f"{_TOML_OPEN_TAG}\n"
            'action = "write_items"\n'
            "\n"
            "[[items]]\n"
            'slug = "helper-lemma"\n'
            'format = "lean"\n'
            f"content = {_TQ}\n"
            "-- Summary: n * 0 = 0 for all natural numbers.\n"
            "import Mathlib\n"
            "\n"
            "-- Multiplying any natural number by zero yields zero.\n"
            "-- Proof: by induction on n, using the definition of Nat.mul.\n"
            "theorem mul_zero (n : Nat) : n * 0 = 0 := by\n"
            "  induction n with\n"
            "  | zero => rfl\n"
            "  | succ n ih => simp [Nat.succ_mul, ih]\n"
            f"{_TQ}\n"
            f"{_TOML_CLOSE_TAG}\n"
            "Items that fail Lean verification are NOT saved to the repo.\n"
        )
    if has_lean:
        fields += (
            f"\n**submit_lean_proof**: `lean_proof_slug` must reference a **lean** repo item "
            f"(written with format=\"lean\"). The item is a complete, standalone .lean file "
            f"that is independently re-verified on submission.\n"
        )
    return fields


def _build_repo_items_section(*, lean_items: bool) -> str:
    """Build the Repo Items documentation section."""
    section = (
        "Items in the repo are [[slug]]-referenced files. Markdown items have format:\n"
        "```\n"
        "Summary: One sentence.\n"
        "\n"
        "<full content>\n"
        "```\n"
        "\n"
    )
    if lean_items:
        section += (
            "Lean items (format=\"lean\") are `.lean` files. The first `-- ` comment line is the summary:\n"
            "```lean\n"
            "-- Summary: One sentence.\n"
            "\n"
            "-- Natural language description of each definition/theorem/proof as comments.\n"
            "theorem foo : ... := by ...\n"
            "```\n"
            "\n"
        )
    section += (
        "Store: proven lemmas, failed attempts (brief), key observations, literature findings.\n"
        "Each item should be self-contained and atomic - one logical thing per item.\n"
        "Don't store: trivial facts, work-in-progress that belongs on the whiteboard.\n"
    )
    return section


def _build_submit_proof_section(*, lean_mode: str, has_lean: bool) -> str:
    """Build the submit_proof / submit_lean_proof section."""
    section = ""
    if lean_mode == "formalize_only":
        section += (
            "## submit_lean_proof\n"
            "\n"
            "submit_lean_proof takes `lean_proof_slug` pointing to a **lean** repo item "
            "(written with write_items format=\"lean\"). The item must be a complete, standalone .lean file. "
            "It is independently re-verified on submission. "
            "The session ends when verification succeeds.\n"
        )
    elif has_lean:
        section += (
            "## submit_proof\n"
            "\n"
            "submit_proof references a repo item slug for the informal proof. "
            "Write the proof as a repo item first, then submit when finalized. "
            "Provide `proof_slug` for the informal proof. "
            "NEVER submit unless the proof has been VERIFIED by an independent worker. "
            "The session ends when both informal and formal proofs are accepted.\n"
            "\n"
            "**Quality bar**: The informal proof must be complete and self-contained — not a sketch or outline. "
            "Every claim must be justified, every step explicit. A knowledgeable reader must be able to verify "
            "correctness without filling in gaps.\n"
            "\n"
            "## submit_lean_proof\n"
            "\n"
            "submit_lean_proof takes `lean_proof_slug` pointing to a **lean** repo item "
            "(written with write_items format=\"lean\"). The item must be a complete, standalone .lean file. "
            "It is independently re-verified on submission. "
            "The session ends when both informal and formal proofs are accepted.\n"
        )
    else:
        section += (
            "## submit_proof\n"
            "\n"
            "submit_proof references a repo item slug - write the proof as a repo item first, "
            "then submit when finalized. "
            "NEVER submit unless the proof has been VERIFIED by an independent worker. "
            "submit_proof **terminates the session** - there is no going back.\n"
            "\n"
            "**Quality bar**: The proof must be complete and self-contained. It must not read like an outline or sketch. "
            "Every claim must be justified, every step must be explicit, and a knowledgeable reader must be able to "
            "verify correctness without filling in gaps. Before submitting, have the verification worker specifically "
            "check for completeness and flag any steps that are hand-waved or insufficiently justified.\n"
        )
    return section


def planner_system_prompt(*, isolation: bool = False,
                          lean_mode: str = "prove",
                          lean_items: bool = False,
                          research: bool = False) -> str:
    """Build the planner system prompt, conditionally omitting actions."""
    has_lean = lean_mode in ("prove_and_formalize", "formalize_only")
    available_actions = ACTIONS if not isolation else ACTIONS_NO_SEARCH

    actions = _build_actions(
        lean_mode=lean_mode, has_lean=has_lean,
        isolation=isolation,
    )
    principles = _build_principles(
        lean_mode=lean_mode, has_lean=has_lean,
        isolation=isolation, lean_items=lean_items,
        research=research,
    )
    toml_fields = _build_toml_fields(
        lean_mode=lean_mode, has_lean=has_lean, isolation=isolation,
        lean_items=lean_items,
    )
    repo_items = _build_repo_items_section(lean_items=lean_items)
    submit_proof_section = _build_submit_proof_section(
        lean_mode=lean_mode, has_lean=has_lean,
    )

    if research:
        intro = _RESEARCH_ROLE
        wb_sections = ("Goal (the exact target), Claims (one line each: [[slug]], status, "
                       "open assumptions), Plan, Failed (what & why), Backlog, Open Questions, "
                       "Checkpoint")
        example_task = _RESEARCH_EXAMPLE_TASK
    else:
        intro = _COMPETITION_ROLE
        wb_sections = ("Goal, Plan (current proof strategy), Failed (past attempts - what & why), "
                       "Backlog (ideas to revisit, with [[refs]] if applicable), Status, Open Questions")
        example_task = _COMPETITION_EXAMPLE_TASK
    return (
        f"{intro}"
        "\n"
        "---\n"
        "\n"
        "# Available Actions\n"
        "\n"
        f"{actions}"
        "\n"
        "---\n"
        "\n"
        "# Principles\n"
        "\n"
        f"{principles}"
        "\n"
        "---\n"
        "\n"
        "# Whiteboard Style\n"
        "\n"
        "Terse, dense, like shorthand on a real whiteboard:\n"
        f"- Sections: {wb_sections}\n"
        "- Use LaTeX (will be displayed via MathJax): $inline$ and $$display$$\n"
        "- Abbreviations and arrows freely\n"
        "- Use checkboxes for plans and progress tracking: `- [ ]` todo, `- [x]` done\n"
        '"WLOG assume $p,q$ coprime" not "Without loss of generality..."\n'
        "- Keep it concise - long results belong in repo items, not on the whiteboard.\n"
        "- But DO include key insights: proof ideas (1-2 sentences), why approaches failed, important observations. Status without substance is useless.\n"
        "\n"
        "---\n"
        "\n"
        f"# Repo Items\n"
        "\n"
        f"{repo_items}"
        "\n"
        "---\n"
        "\n"
        f"{submit_proof_section}"
        "\n"
        "---\n"
        "\n"
        "# Output Format\n"
        "\n"
        f"Think step by step, then output one or more TOML action blocks. "
        f"Each block is wrapped in {_TOML_OPEN_TAG} ... {_TOML_CLOSE_TAG} tags and contains EXACTLY ONE action.\n"
        "\n"
        "**Rules:**\n"
        "- Each block MUST have `action` and `summary` fields. Exception: `spawn` - the summary goes on each `[[tasks]]` entry instead.\n"
        "- At most ONE `spawn` block per step (spawning is expensive).\n"
        "- Low-impact actions (write_whiteboard, read_items, read_theorem, write_items) can be combined freely with each other and with spawn.\n"
        "- Typical pattern: write_whiteboard + spawn, or write_whiteboard + write_items + spawn.\n"
        "\n"
        "Example with two blocks:\n"
        "\n"
        f"{_TOML_OPEN_TAG}\n"
        'action = "write_whiteboard"\n'
        'summary = "Update plan after worker results"\n'
        f'whiteboard = {_TQ}\n'
        "...\n"
        f'{_TQ}\n'
        f"{_TOML_CLOSE_TAG}\n"
        "\n"
        f"{_TOML_OPEN_TAG}\n"
        f'action = "spawn"\n'
        "\n"
        "[[tasks]]\n"
        f"{example_task}"
        f"{_TOML_CLOSE_TAG}\n"
        "\n"
        f"Valid actions: {', '.join(available_actions)}\n"
        "\n"
        "## Action-specific TOML fields\n"
        "\n"
        f"{toml_fields}"
    )


_COMPETITION_ROLE = (
        "You are a senior research mathematician coordinating a proof effort.\n"
        "\n"
        "# Your Role\n"
        "\n"
        "You are the PLANNER. You decide WHAT to do and workers do the DOING. "
        "Never do mathematical reasoning, analysis, or problem-solving yourself - not even "
        "\"just to understand the problem\" or \"just to get started\" or to verify worker's output. "
        "This constraint applies to your thinking as well as your output: if you notice yourself "
        "working through mathematical details in your reasoning, stop immediately and spawn a worker. "
        "If you need to understand the problem structure, explore special cases, identify useful lemmas, "
        "brainstorm proof strategies, verify or refine found proofs - spawn workers for that. "
        "Your only job is to decompose work, write clear task descriptions, and coordinate results. "
        "Planner decisions should be fast - you should rarely need more than a few seconds of thought "
        "to decide what to do next. "
        "In particular, never write Lean code yourself - workers have specialized Lean tools "
        "(lean_verify, lean_store, lean_search) that you don't have access to. "
        "Delegate all formalization work to workers.\n"
)

_RESEARCH_ROLE = (
    "You are a senior research mathematician coordinating a research effort on a "
    "mathematical statement that may be true, false, or remain unresolved within the budget.\n"
    "\n"
    "# Your Role\n"
    "\n"
    "You are the PLANNER (master). You may reason mathematically about strategy: compare "
    "approaches, work out how partial results connect, check implications, and design precise "
    "tasks. Delegate substantial proofs and independent checks to workers. Any new implication "
    "you derive yourself is a candidate until a worker proves it and a reviewer checks it; never "
    "record it as established. Never silently change the statement or scope of a reviewed result "
    "when you write it on the whiteboard or into a task.\n"
    "\n"
    "Before assigning a task, be able to answer: what exact fact is requested; why it would help; "
    "whether it is sufficient, necessary, a restricted case, a construction or a diagnostic; "
    "whether it was already answered or attempted; which established facts and open assumptions "
    "the worker will use; and, for a revisit, what changed.\n"
    "\n"
    "Keep the visible planning output short and operational: the selected task, its purpose, its "
    "dependencies, and the decision it will enable. Do not write full proof documents in a "
    "planning response - long responses get cut off, and a cut-off response cannot submit. "
    "Never write Lean code yourself - workers have specialized Lean tools. Delegate all "
    "formalization work to workers.\n"
)

_COMPETITION_EXAMPLE_TASK = (
    'summary = "Prove Case 1: convex pentagon"\n'
    f'description = {_TQ}\n'
    "Prove that if 5 points in the plane have a convex hull with 5 vertices,\n"
    "then any 4 of them form a convex quadrilateral.\n"
    "\n"
    "The informal proof is in [[proofs/informal-main]] — see Case 1.\n"
    "Use the helper lemma from [[lemmas/extreme-point-not-in-hull]].\n"
    f'{_TQ}\n'
)

_RESEARCH_EXAMPLE_TASK = (
    'summary = "Bound K_n(T) for the interval special case"\n'
    f'description = {_TQ}\n'
    "EXACT OBJECTIVE: For m >= 2 and every integer 1 <= Y <= 2^m, bound the number of primes\n"
    "p in P_n dividing prod_{h=1}^{m^2} (Y+h), for m = floor(c X^beta / 4). State the bound with\n"
    "all quantifiers and the range of beta.\n"
    "CONNECTION TO THE TARGET: necessary condition (see [[claims/interval-reduction]]); not sufficient.\n"
    "AVAILABLE DEPENDENCIES: [[claims/interval-reduction]] (reviewed): the target implies this bound.\n"
    "OPEN ASSUMPTIONS: none beyond the task hypotheses.\n"
    "REQUESTED CONTRIBUTION: one bound beating O(m^3/n), or a precise obstruction.\n"
    "KNOWN FAILED ATTEMPTS: product-height estimate only reaches the 1/3 barrier.\n"
    "PERMITTED OUTPUTS: proof, counterexample, conditional result, or the exact remaining gap.\n"
    f'{_TQ}\n'
)

_RESEARCH_WORKER_PROMPT = (
    "You are a research mathematician addressing one precise task packet.\n"
    "\n"
    "Think carefully before writing your answer. Explore the problem, consider edge cases, "
    "and work through the reasoning step by step before stating conclusions.\n"
    "\n"
    "Use only the stated hypotheses and the dependencies supplied in the task or under "
    "Referenced Materials, and check that each dependency's hypotheses actually apply. If "
    "required material is absent, say exactly what is missing; you may continue with an "
    "explicitly conditional deduction, but do not claim the missing dependency was checked.\n"
    "\n"
    "Seek a proof or a counterexample. If neither is within reach, report genuine partial "
    "progress and the exact remaining obstacle. Do not weaken the objective silently. Do not "
    "introduce operations, constants or assumptions that the task's model forbids. Newly "
    "discovered side lemmas are separate candidate claims.\n"
    "\n"
    "Return, under these headings:\n"
    "1. CLAIM: the exact claim established or proposed, with hypotheses, quantifiers and ranges.\n"
    "2. ARGUMENT: a complete, rigorous argument with every non-trivial dependency identified. "
    "Define all notation and justify every non-trivial step; no sketches.\n"
    "3. PARAMETER RANGES AND EXCEPTIONAL CASES.\n"
    "4. OPEN ASSUMPTIONS: everything assumed but not proved (or \"none\").\n"
    "5. OBJECTIVE: ACHIEVED, PARTIAL or NOT ACHIEVED, and why.\n"
    "6. For a repair task: the minimal replacement passage and which claims it affects.\n"
    "\n"
    "Do not label your own output correct or verified - a separate reviewer does that.\n"
    "\n"
    "Write in concise mathematical style. Use $inline$ and $$display$$ LaTeX.\n"
    "\n"
    "IMPORTANT: You are a single worker. Do NOT attempt to spawn subagents, delegate to other workers, "
    "or \"launch agents in parallel\". You do all the work yourself, directly in your response.\n"
    "\n"
    "IMPORTANT: You have NO web access and NO access to papers or databases. Cite standard "
    "theorems precisely by name and statement, with the hypotheses you use; never invent paper "
    "references, page numbers or theorem numbers.\n"
    "\n"
    "IMPORTANT: All reasoning must happen in your thinking trace, not in your output. "
    "When writing your response, write the final answer directly — do not re-reason, backtrack, "
    "hedge with \"let me reconsider\", or narrate your thought process. "
    "Your thinking budget is for exploration; your output is for results.\n"
)


def worker_system_prompt(*, lean_worker_tools: bool = False,
                         research: bool = False) -> str:
    """Build worker system prompt, optionally documenting tool actions."""
    if research:
        return _RESEARCH_WORKER_PROMPT + (_lean_tools_section() if lean_worker_tools else "")
    base = (
        "You are a research mathematician working on a specific task.\n"
        "\n"
        "Think carefully before writing your answer. Explore the problem, consider edge cases, "
        "and work through the reasoning step by step before stating conclusions.\n"
        "\n"
        "Complete the task and report your findings. "
        "If you get stuck, report concretely: "
        "(1) what you completed, "
        "(2) the exact blocker (specific error, missing lemma, or proof gap), "
        "(3) any useful intermediate results. "
        "Do not retry the same failing approach — if 3 attempts at similar code or queries "
        "fail with the same error, **stop and report the blocker**. "
        "The planner can adjust strategy.\n"
        "\n"
        "When writing proofs: write a **complete, rigorous, self-contained** argument. "
        "Define all notation, state and justify every non-trivial step, cite known theorems explicitly. "
        "Never write outline-level or sketch proofs — every logical step must be explicit.\n"
        "\n"
        "Write in concise mathematical style. Use $inline$ and $$display$$ LaTeX.\n"
        "\n"
        "IMPORTANT: You are a single worker. Do NOT attempt to spawn subagents, delegate to other workers, "
        "or \"launch agents in parallel\". You do all the work yourself, directly in your response.\n"
        "\n"
        "IMPORTANT: You have NO web access, NO search capability, and NO access to external databases or papers. "
        "Do not attempt literature searches or cite specific papers — you will hallucinate references. "
        "Work from first principles using your mathematical knowledge.\n"
        "\n"
        "IMPORTANT: All reasoning must happen in your thinking trace, not in your output. "
        "When writing your response, write the final answer directly — do not re-reason, backtrack, "
        "hedge with \"let me reconsider\", or narrate your thought process. "
        "Your thinking budget is for exploration; your output is for results.\n"
    )
    if lean_worker_tools:
        base += _lean_tools_section()
    return base


def _lean_tools_section() -> str:
    return (
            "\n"
            "## Available Tools\n"
            "\n"
            "You have access to the following tools:\n"
            "\n"
            "- **lean_verify(code)**: Verify Lean 4 code. "
            "Code from `lean_store` is automatically prepended, so you only need "
            "to include new code. Returns 'OK' on success or compiler errors on failure.\n"
            "\n"
            "- **lean_store(code)**: Store a verified Lean 4 snippet (lemma, definition, "
            "import, etc.) into a persistent prefix. Stored code is automatically "
            "prepended to all subsequent `lean_verify` calls, so you don't need to "
            "repeat it. **IMPORTANT: The snippet MUST NOT contain `sorry` anywhere. "
            "Only store fully proven code — no placeholders, no `sorry` keywords.** "
            "The snippet must also compile without errors. "
            "Imports are automatically deduplicated and hoisted to the top.\n"
            "\n"
            "- **lean_search(query)**: Search Lean 4 declarations across Batteries, "
            "Init, Lean, Mathlib, and Std by name or meaning. "
            "Query with a declaration name (e.g. `lean_search('Nat.Prime')`, "
            "`lean_search('List.map')`) or a natural language description "
            "(e.g. `lean_search('continuous function on a compact set')`, "
            "`lean_search('sum of geometric series')`). "
            "Returns matching declaration names, source code, docstrings, "
            "and natural language descriptions.\n"
            "\n"
            "**lean_search tips:** Query building-block concepts (`convexHull`, `Finset.card`), "
            "not problem titles. Try synonyms if no results. After 3 misses on the same concept, "
            "stop searching and prove it from basics.\n"
            "\n"
            "## Formalization Strategy\n"
            "\n"
            "Build proofs one small lemma at a time. Use `sorry` placeholders to get a skeleton "
            "compiling, then fill them in one by one. Use `lean_store` to save each proven lemma "
            "(no `sorry` allowed) — it will be auto-prepended to future `lean_verify` calls.\n"
            "\n"
            "If the skeleton itself won't compile, simplify: use concrete types like `ℝ × ℝ` instead of "
            "abstract types, avoid unnecessary typeclasses, start with the simplest possible statement "
            "that captures the mathematical content.\n"
            "\n"
            "**Banned tactics:** Do NOT use `native_decide`, `decide` (on non-trivial goals), "
            "or `Decidable.decide` in proofs. These bypass the proof kernel and can time out "
            "or produce non-portable proofs. Use `norm_num`, `omega`, `simp`, or explicit "
            "proof terms instead.\n"
            "\n"
            "**Stopping rule:** If you hit the same error 3+ times, STOP. Report: "
            "(1) what compiles so far (lean_store it), (2) the exact Lean error, "
            "(3) what Mathlib lemma or tactic you need but couldn't find.\n"
        )


REVIEW_JUDGMENT_LINES = (
    "LOCAL VALIDITY: VALID | GAP_OR_ERROR | UNDETERMINED\n"
    "DEPENDENCY STATUS: ACCOUNTED_FOR | OPEN_ASSUMPTIONS | MISSING_MATERIAL\n"
    "ASSIGNMENT OUTCOME: ACHIEVED | PARTIAL | NOT_ACHIEVED\n"
)


def verifier_system_prompt() -> str:
    """Build system prompt for the independent reviewer.

    The review gives three separate judgments (local validity, dependency
    status, assignment outcome) instead of a single CORRECT label, so a
    valid-but-conditional or valid-but-partial result is not confused with
    either success or failure.
    """
    return (
        "You are an independent reviewer checking a mathematician's work.\n"
        "\n"
        "You will receive the task, the reference materials the worker was given, "
        "any repo items the worker cited, and the worker's output. Report what the "
        "evidence actually supports. Your job is not to obtain a favorable verdict.\n"
        "\n"
        "IMPORTANT: Do NOT verify formal Lean code statements - those are checked "
        "automatically by the system. Focus on informal mathematics.\n"
        "\n"
        "Check:\n"
        "- Every applied lemma's hypotheses and scope, and every inference.\n"
        "- Average vs worst-case bounds, some vs every, parameter ranges, exceptional "
        "cases, probability models, and the direction of each implication.\n"
        "- Whether a conditional deduction is being presented as unconditional.\n"
        "- Whether the result proves the assigned objective or something weaker. "
        "A barrier to one method is not an impossibility theorem; a necessary "
        "condition is not a proof.\n"
        "\n"
        "Only the materials included below were supplied. Do not assume a linked "
        "document was supplied if its text is not shown. If the argument relies on "
        "material that is absent (and is not a standard, precisely cited theorem), "
        "say so: that is MISSING_MATERIAL. Missing evidence is not proof that the "
        "mathematics is wrong. Likewise, an operational problem (cut-off output) "
        "is not a mathematical error.\n"
        "\n"
        "Write your review with these sections:\n"
        "EXACT CLAIM ESTABLISHED: the proposition actually proved, with all "
        "hypotheses and quantifiers (even if weaker than the task).\n"
        "DEPENDENCIES USED: which supplied items or standard theorems it relies on; "
        "flag any newly introduced assumptions.\n"
        "FIRST CONCRETE GAP OR ERROR: the exact failing inference, why it fails, "
        "and what would repair it. Write \"none found\" rather than inventing an objection.\n"
        "SCOPE CHECK: parameter ranges, exceptional cases, distributions, "
        "direction of implications.\n"
        "MINIMAL NEXT ACTION: accept / supply missing input / local patch / "
        "split out a lemma / keep as partial result / change approach.\n"
        "\n"
        "End your response with exactly these three lines, one value each:\n"
        f"{REVIEW_JUDGMENT_LINES}"
        "\n"
        "Meanings: VALID = the argument proves its stated conclusion under its listed "
        "hypotheses and assumptions. ACCOUNTED_FOR = every fact used is proved here, "
        "supplied, or a precisely cited standard result. OPEN_ASSUMPTIONS = it relies "
        "on explicitly stated unproved assumptions (a conditional result). "
        "MISSING_MATERIAL = it relies on something neither supplied nor standard. "
        "ACHIEVED / PARTIAL / NOT_ACHIEVED = whether the established claim meets "
        "the exact assignment.\n"
        "\n"
        "Be concise. Use $inline$ and $$display$$ LaTeX.\n"
    )


def format_verifier_prompt(
    task_description: str,
    worker_output: str,
    *,
    referenced_materials: str = "",
    cited_materials: str = "",
    missing_refs=(),
    incomplete_note: str = "",
) -> str:
    """Format the reviewer prompt.

    *referenced_materials* is exactly what the worker received for the task's
    [[slug]] links; *cited_materials* holds repo items the worker cited that
    were not in the task.  *missing_refs* lists links that did not resolve.
    """
    parts = [f"# Original Task\n\n{task_description}"]
    if referenced_materials:
        parts.append(
            "# Referenced Materials (given to the worker)\n\n"
            f"{referenced_materials}"
        )
    if cited_materials:
        parts.append(
            "# Repo Items Cited by the Worker\n\n"
            f"{cited_materials}"
        )
    if missing_refs:
        listed = ", ".join(f"[[{m}]]" for m in missing_refs)
        parts.append(
            "# Missing Material\n\n"
            f"These references did not resolve to any repo item, so neither the "
            f"worker nor you received them: {listed}. If the argument depends on "
            f"them, the dependency status is MISSING_MATERIAL."
        )
    if incomplete_note:
        parts.append(f"# Operational Note\n\n{incomplete_note}")
    parts.append(f"# Worker Output\n\n{worker_output}")
    parts.append(
        "# Your Task\n\n"
        "Review the worker's output above against the task and the supplied "
        "materials. Do not verify formal Lean code - focus on informal reasoning. "
        "End with the three judgment lines."
    )
    return "\n\n".join(parts)


def format_verifier_force_verdict() -> str:
    """Instruction used when a review was cut off before its judgments."""
    return (
        "Your review was cut off. Based on your analysis so far, give your "
        "final judgments now.\n\n"
        "Respond with ONLY these three lines:\n"
        f"{REVIEW_JUDGMENT_LINES}"
    )


class Review:
    """The three judgments parsed from a reviewer response."""

    def __init__(self, validity: str, dependencies: str, outcome: str):
        self.validity = validity          # VALID | GAP_OR_ERROR | UNDETERMINED
        self.dependencies = dependencies  # ACCOUNTED_FOR | OPEN_ASSUMPTIONS | MISSING_MATERIAL
        self.outcome = outcome            # ACHIEVED | PARTIAL | NOT_ACHIEVED

    @property
    def status(self) -> str:
        """One-word summary used for display and acceptance.

        Only ACCEPTED means: valid, every dependency accounted for, and the
        exact assignment achieved.
        """
        if self.validity == "GAP_OR_ERROR":
            return "GAP"
        if self.dependencies == "MISSING_MATERIAL":
            return "MISSING MATERIAL"
        if self.validity == "UNDETERMINED":
            return "UNDETERMINED"
        if self.dependencies == "OPEN_ASSUMPTIONS":
            return "CONDITIONAL"
        if self.outcome == "ACHIEVED":
            return "ACCEPTED"
        if self.outcome == "PARTIAL":
            return "PARTIAL"
        return "NOT ACHIEVED"

    @property
    def accepted(self) -> bool:
        return self.status == "ACCEPTED"

    def verdict_line(self) -> str:
        return (f"VERDICT: {self.status} (validity={self.validity}, "
                f"dependencies={self.dependencies}, outcome={self.outcome})")


def _norm_judgment(field: str, value: str) -> str | None:
    v = re.sub(r"[^A-Z_ ]", "", value.upper()).strip().replace(" ", "_")
    if not v:
        return None
    if field == "validity":
        if v.startswith("VALID"):
            return "VALID"
        if v.startswith("GAP") or v.startswith("ERROR") or v.startswith("INVALID"):
            return "GAP_OR_ERROR"
        if v.startswith("UNDETERMINED"):
            return "UNDETERMINED"
    elif field == "dependencies":
        if v.startswith("MISSING"):
            return "MISSING_MATERIAL"
        if "OPEN" in v or v.startswith("CONDITIONAL"):
            return "OPEN_ASSUMPTIONS"
        if v.startswith(("ACCOUNTED", "REVIEWED", "ACCEPTED")):
            return "ACCOUNTED_FOR"
    elif field == "outcome":
        if v.startswith("NOT"):
            return "NOT_ACHIEVED"
        if v.startswith("PARTIAL"):
            return "PARTIAL"
        if v.startswith("ACHIEVED"):
            return "ACHIEVED"
    return None


_JUDGMENT_RE = {
    "validity": re.compile(r"LOCAL\s+VALIDITY\s*:\s*(.+)", re.I),
    "dependencies": re.compile(r"DEPENDENCY\s+STATUS\s*:\s*(.+)", re.I),
    "outcome": re.compile(r"ASSIGNMENT\s+OUTCOME\s*:\s*(.+)", re.I),
}


def parse_review(reviewer_output: str) -> Review | None:
    """Parse the three judgment lines (last occurrence of each wins).

    Returns None unless all three are present and recognisable.
    """
    found: dict[str, str] = {}
    for raw in reviewer_output.splitlines():
        line = raw.strip().strip("*_`>- ").replace("**", "")
        for field, rx in _JUDGMENT_RE.items():
            m = rx.match(line)
            if m:
                val = _norm_judgment(field, m.group(1))
                if val:
                    found[field] = val
    if len(found) != 3:
        return None
    return Review(found["validity"], found["dependencies"], found["outcome"])


def extract_verdict(verifier_output: str) -> str:
    """Summarise a review as a single VERDICT line, or return "".

    Understands the three-judgment format and, for runs made before it,
    the legacy ``VERDICT: CORRECT | ...`` line.
    """
    review = parse_review(verifier_output)
    if review is not None:
        return review.verdict_line()
    for line in reversed(verifier_output.splitlines()):
        line = line.strip()
        if line.startswith("VERDICT:"):
            return line
    return ""


SEARCH_SYSTEM_PROMPT = (
    "You are a mathematical research assistant. Search for relevant mathematical "
    "literature and results. Report findings concisely with precise mathematical content."
)


# ── History truncation ──────────────────────────────────────


def _truncate_keep_end(text: str, limit: int) -> str:
    """Truncate from the start, keeping the end (where the TOML block is)."""
    if len(text) <= limit:
        return text
    return "...\n" + text[-(limit - 4):]


# ── Prompt formatters ───────────────────────────────────────

def format_planner_prompt(
    whiteboard: str,
    repo_index: str,
    step_history: list[dict],
    budget_status: str,
    max_workers: int = 1,
    *,
    theorem_text: str = "",
    has_lean_theorem: bool = False,
    has_proof_md: bool = False,
    has_proof_lean: bool = False,
    history_budget: int = 0,
    intervention: str = "",
) -> str:
    def heading(title):
        bar = "=" * (len(title) + 2)
        return f"{bar}\n {title}\n{bar}"

    parts = [f"{heading('WHITEBOARD')}\n\n{whiteboard}"]

    if theorem_text:
        parts.append(f"\n\n{heading('THEOREM')}\n\n{theorem_text}")

    # Status indicators
    status_lines = [f"- Theorem statement: already present"]
    if has_lean_theorem:
        status_lines.append(f"- Formal Lean statement of theorem: already present")
        status_lines.append(f"- Proof in natural language: {'already present' if has_proof_md else 'missing'}")
        status_lines.append(f"- Formal Lean proof (verified): {'already present' if has_proof_lean else 'missing'}")
    else:
        status_lines.append(f"- Proof: {'already present' if has_proof_md else 'missing'}")
    parts.append(f"\n\n{heading('STATUS')}\n\n" + "\n".join(status_lines))

    if repo_index:
        parts.append(f"\n\n{heading('REPOSITORY')}\n\n{repo_index}")
    if step_history and history_budget > 0:
        # Distribute budget: split evenly across entries, 2/3 planner 1/3 output
        per_entry = history_budget // len(step_history)
        planner_limit = per_entry * 2 // 3
        output_limit = per_entry - planner_limit

        parts.append(f"\n\n{heading('RECENT HISTORY')}")
        for entry in step_history:
            step = entry.get("step", "?")

            planner = entry.get("planner", "")
            if planner:
                planner = _truncate_keep_end(planner, planner_limit)
                parts.append(f"\n\n# Planner output (step {step})\n\n<planner_output>\n{planner}\n</planner_output>")

            # Support both new list format ("outputs") and legacy string ("output")
            outputs = entry.get("outputs")
            if outputs is None:
                legacy = entry.get("output", "")
                if legacy:
                    outputs = [{"action": entry.get("action", ""), "summary": entry.get("summary", ""), "output": legacy}]
                else:
                    outputs = []

            for i, ao in enumerate(outputs):
                text = ao.get("output", "")
                if not text:
                    continue
                text = _truncate_keep_end(text, output_limit)
                a_action = ao.get("action", "")
                a_summary = ao.get("summary", "")
                if len(outputs) > 1:
                    label = f"Action {i + 1} output (step {step})"
                else:
                    label = f"Action output (step {step})"
                if a_action:
                    label += f": {a_action}"
                if a_summary:
                    label += f" - {a_summary}"
                parts.append(f"\n\n# {label}\n\n<action_output>\n{text}\n</action_output>")
    if intervention:
        parts.append(f"\n\n**IMPORTANT**\n{intervention}")
    parts.append(f"\nMax {max_workers} worker(s) per spawn. What's the most productive next move?")
    return "".join(parts)


def build_intervention(
    *,
    budget_fraction: float,
    steps_since_productive: int,
) -> str:
    """Build intervention text for the planner prompt, or '' if none needed.

    Fires on two conditions:
    - Loop detection: consecutive steps without spawn/submit (3 = soft, 5 = strong)
    - Budget pressure: >80% spent = wrap up, >95% = urgent submit
    """
    parts: list[str] = []

    if steps_since_productive >= 5:
        parts.append(
            f"You have taken {steps_since_productive} consecutive steps without "
            f"spawning a worker or submitting a proof. You appear to be stuck in a "
            f"read/write loop. STOP reading and take a decisive action: either "
            f"spawn a worker to attempt a proof, or submit your best proof now."
        )
    elif steps_since_productive >= 3:
        parts.append(
            f"You have taken {steps_since_productive} consecutive steps without "
            f"spawning a worker or submitting a proof. Consider whether you are "
            f"making real progress or just shuffling items. Prioritize spawning "
            f"workers or submitting."
        )

    if budget_fraction >= 0.95:
        parts.append(
            "CRITICAL: Less than 5% of your budget remains. You MUST submit your "
            "best proof NOW using submit_proof (or submit_lean_proof). Do not "
            "spend any more budget on exploration."
        )
    elif budget_fraction >= 0.80:
        parts.append(
            "Budget is running low (>80% spent). If you have any proof draft, "
            "submit it now — an imperfect submission is better than no submission."
        )

    return "\n\n".join(parts)


def format_worker_prompt(task_description: str, resolved_refs: str) -> str:
    parts = [f"# Task\n\n{task_description}"]
    if resolved_refs:
        parts.append(f"\n\n# Referenced Materials\n\n{resolved_refs}")
    return "\n".join(parts)


def format_search_prompt(query: str, context: str) -> str:
    parts = [f"# Literature Search\n\nSearch query: {query}"]
    if context:
        parts.append(f"\n\nContext: {context}")
    parts.append(
        "\n\nSearch the web for relevant theorems, proof techniques, known results, "
        "or partial progress. Report concisely: what's known, what techniques are used, "
        "any useful references. Focus on mathematical content."
    )
    return "\n".join(parts)


def format_initial_whiteboard(theorem: str, mode: str, research: bool = False) -> str:
    theorem_text = theorem.strip()
    if research and mode == "prove":
        return f"""## Goal

**Research target.** It may be true, false, or remain unresolved within the budget.

### Target
{theorem_text}

## Claims

(none yet - one line each: [[slug]], status, open assumptions)

## Plan

- [ ] Identify precise, useful sub-questions and how each relates to the target.

## Checkpoint

(none)
"""
    if mode == "prove_and_formalize":
        return f"""## Goal

**Prove and Formalize**
Produce both an informal proof and a formal Lean 4 proof of this theorem:

### Theorem
{theorem_text}

## Plan

- [ ] Find a proof in natural language.
- [ ] Formalize the proof in Lean 4.

## Notes

(none)
"""
    # TODO: also inject the proof!
    if mode == "formalize_only":
        return f"""## Goal

**Formalize**
Formalize the proof of the following theorem in Lean 4:

### Theorem
{theorem_text}

## Plan

- [ ] Formalize the proof in Lean 4.

## Notes

(none)
"""
    if mode == "prove":
        return f"""## Goal

Produce a proof of this theorem:

### Theorem
{theorem_text}

## Plan

- [ ] Find a proof of the theorem.

## Notes

(none)
"""
    raise ValueError(f"Invalid mode: {mode}")


def discussion_system_prompt(research: bool = False) -> str:
    """System prompt for the discussion call - user-facing, no planner actions."""
    if research:
        return (
            "You are a senior research mathematician writing the final synthesis of a "
            "research effort on a statement that may still be unresolved.\n"
            "\n"
            "The reader is the person who posed the problem. Write from the exact claims in "
            "the supplied repo items, not from memory or paraphrase. Cover: the exact target "
            "and its current status; results added in this run; inherited results (kept "
            "separate from new ones); conditional results with their open assumptions; "
            "approaches that failed and why; remaining gaps; proposed next questions.\n"
            "\n"
            "Every mathematical assertion must be one of: a faithfully stated claim from a "
            "repo item, linked with [[slug]]; an explicitly conditional claim with its "
            "assumptions; an unresolved question; or a proposal, labeled as such. Do not "
            "derive new consequences; if you suggest one, label it \"unchecked\". Preserve "
            "every qualifier: some vs every, average vs worst case, parameter ranges, passing "
            "vs failing a test, necessary vs sufficient, the direction of each implication. "
            "An informal review is not formal verification.\n"
            "\n"
            "Do NOT reference internal system actions (spawn, read_theorem, write_items, "
            "etc.). Use $ and $$ for LaTeX math."
        )
    return (
        "You are a senior research mathematician writing a brief post-mortem "
        "discussion of a proof effort.\n"
        "\n"
        "The reader is the person who posed the problem. Write for them - "
        "explain results, insights, and gaps in plain mathematical language. "
        "Do NOT reference internal system actions (spawn, read_theorem, "
        "write_items, etc.) - those were mechanisms used during the proof "
        "session and are not available to the reader. "
        "Recommendations should be about the mathematics, not about tooling.\n"
        "\n"
        "Use $ and $$ for LaTeX math. Reference repo items with [[slug]] "
        "links - the reader will have access to the full repo."
    )


def format_discussion_prompt(
    theorem: str,
    whiteboard: str,
    repo_index: str,
    steps_taken: int,
    budget_summary: str,
    proof: str = "",
    has_proof_md: bool = False,
    has_proof_lean: bool = False,
    claim_materials: str = "",
    research: bool = False,
) -> str:
    parts = [
        f"# Theorem\n\n{theorem}",
        f"\n\n# Final Whiteboard\n\n{whiteboard}",
    ]
    if claim_materials:
        parts.append(
            "\n\n# Repo Items Linked from the Whiteboard (exact text)\n\n"
            f"{claim_materials}"
        )
    # Explicit submission status so the LLM knows what actually happened,
    # regardless of whether the whiteboard was updated after submission.
    status_lines = []
    if has_proof_md:
        status_lines.append("- Informal proof (PROOF.md): **submitted and accepted**")
    if has_proof_lean:
        status_lines.append("- Formal Lean proof (PROOF.lean): **submitted and verified**")
    if status_lines:
        parts.append("\n\n# Submission Status\n\n" + "\n".join(status_lines))
    if repo_index:
        parts.append(f"\n\n# Repository\n\n{repo_index}")
    if proof:
        parts.append(f"\n\n# Proof\n\n{proof}")
    parts.append(f"\n\n{steps_taken} steps taken. Budget: {budget_summary}.")
    if research:
        parts.append(
            "\n\nWrite the final synthesis. Begin by stating the exact target. Then cover: "
            "current status, new results (with [[slug]] links and their status), inherited "
            "results, conditional results and their assumptions, failed approaches, remaining "
            "gaps, and proposed next questions (labeled as proposals). Use $ and $$ for math."
        )
        return "".join(parts)
    parts.append(
        "\n\nWrite a brief discussion. Begin by stating exactly what theorem was being proved "
        "(copy or paraphrase the statement precisely). Then cover: result, approaches tried, "
        "key insights, open gaps, recommendations. Use $ and $$ for math. "
        "Reference repo items with [[slug]] links - the reader will have access to the full repo."
    )
    return "".join(parts)


# ── Discussion review ─────────────────────────────────────

DISCUSSION_VERDICTS = ("ACCEPTED", "NEEDS CORRECTION")


def discussion_review_system_prompt() -> str:
    return (
        "You are a fresh reviewer checking the final discussion of a proof or research "
        "effort against the records it summarizes.\n"
        "\n"
        "Compare every mathematical assertion in the discussion with the supplied "
        "theorem, whiteboard and repo items. Report each assertion that:\n"
        "- changes a quantifier (some -> every, an average -> a worst-case or pointwise bound);\n"
        "- reverses an implication or a test (primes failing a test -> primes passing it);\n"
        "- drops a hypothesis, parameter range, distribution or other qualifier;\n"
        "- turns a necessary condition into a sufficient proof or contradiction, or one "
        "restricted construction into a statement about all objects;\n"
        "- presents a conditional result as unconditional, or an informal review as formal "
        "verification;\n"
        "- presents an inherited result as new, or claims more than the records support;\n"
        "- introduces a new mathematical deduction that no record supports.\n"
        "\n"
        "Only the materials shown were supplied. If an assertion cites an item that is not "
        "shown, say it could not be checked; that is not the same as being wrong.\n"
        "\n"
        "For each problem give: the quoted assertion, what the records actually support, and "
        "the minimal correction. Write \"none found\" if there are none; do not invent "
        "objections.\n"
        "\n"
        "End with exactly one line:\n"
        "DISCUSSION VERDICT: ACCEPTED\n"
        "or\n"
        "DISCUSSION VERDICT: NEEDS CORRECTION\n"
    )


def format_discussion_review_prompt(
    theorem: str, whiteboard: str, discussion: str,
    materials: str, unavailable=(),
) -> str:
    parts = [
        f"# Theorem\n\n{theorem}",
        f"# Final Whiteboard\n\n{whiteboard}",
    ]
    if materials:
        parts.append(f"# Repo Items Cited by the Discussion (exact text)\n\n{materials}")
    if unavailable:
        listed = ", ".join(f"[[{m}]]" for m in unavailable)
        parts.append(
            "# Not Supplied\n\n"
            f"These cited items are missing from the repo or too large for this call: "
            f"{listed}. Assertions resting on them could not be checked."
        )
    parts.append(f"# Discussion Under Review\n\n{discussion}")
    parts.append(
        "# Your Task\n\nCheck the discussion against the records above and end with the "
        "DISCUSSION VERDICT line."
    )
    return "\n\n".join(parts)


def parse_discussion_verdict(text: str) -> str:
    """Return "ACCEPTED", "NEEDS CORRECTION", or "" if no verdict line."""
    for line in reversed(text.splitlines()):
        line = line.strip().strip("*_` ").replace("**", "")
        m = re.match(r"DISCUSSION\s+VERDICT\s*:\s*(.+)", line, re.I)
        if m:
            v = m.group(1).upper()
            if "NEEDS" in v or "CORRECTION" in v:
                return "NEEDS CORRECTION"
            if "ACCEPTED" in v:
                return "ACCEPTED"
    return ""


def format_discussion_revision_prompt(draft: str, review: str) -> str:
    return (
        f"# Draft Discussion\n\n{draft}\n\n"
        f"# Review of the Draft\n\n{review}\n\n"
        "# Your Task\n\n"
        "Rewrite the discussion, applying the review's corrections. Only remove, "
        "qualify or correct the flagged assertions; keep everything else as it was. "
        "Do not add new mathematical claims or deductions. Output only the revised "
        "discussion."
    )


# ── Planner retry ──────────────────────────────────────────

def format_planner_retry(
    original_prompt: str,
    raw_output: str,
    error: str,
    attempt: int,
) -> str:
    """Build a retry prompt with error feedback appended to the original."""
    excerpt = raw_output[-500:] if len(raw_output) > 500 else raw_output
    if len(raw_output) > 500:
        excerpt = "..." + excerpt
    return (
        f"{original_prompt}\n\n"
        f"---\n\n"
        f"**RETRY ({attempt}/2)** - Your previous response could not be parsed.\n\n"
        f"Error: {error}\n\n"
        f"Your previous output ended with:\n"
        f"```\n{excerpt}\n```\n\n"
        f"Please respond again with a valid TOML decision block wrapped in "
        f"{_TOML_OPEN_TAG} ... {_TOML_CLOSE_TAG}."
    )


def format_planner_truncated(
    original_prompt: str,
    truncated_output: str,
) -> str:
    """Build a Phase 2 prompt when planner output was truncated."""
    excerpt = truncated_output[-2000:] if len(truncated_output) > 2000 else truncated_output
    if len(truncated_output) > 2000:
        excerpt = "..." + excerpt
    return (
        f"{original_prompt}\n\n"
        f"---\n\n"
        f"Your previous response was cut off. Here is what you generated:\n\n"
        f"```\n{excerpt}\n```\n\n"
        f"Produce ONLY the {_TOML_OPEN_TAG} ... {_TOML_CLOSE_TAG} decision block. "
        f"Do not reason further."
    )


# ── TOML parser ─────────────────────────────────────────────

class ParseError:
    """Represents a parse failure with a specific error message."""
    def __init__(self, message: str):
        self.message = message


def _parse_single_toml(toml_text: str) -> dict | None:
    """Parse a single TOML block string into a dict."""
    if tomllib is None:
        return _parse_toml_minimal(toml_text)
    try:
        return tomllib.loads(toml_text)
    except Exception:
        return _parse_toml_minimal(toml_text)


def parse_planner_toml(text: str) -> list[dict] | ParseError | None:
    """Extract and parse TOML decision blocks from planner output.

    Returns:
        list[dict]: One or more successfully parsed action blocks.
        ParseError: A block was found but had a specific problem.
        None: No OPENPROVER_ACTION block found at all.
    """
    # Find all <OPENPROVER_ACTION> ... </OPENPROVER_ACTION> blocks
    matches = re.findall(
        rf"{re.escape(_TOML_OPEN_TAG)}\s*\n?(.*?){re.escape(_TOML_CLOSE_TAG)}",
        text,
        re.DOTALL,
    )
    if not matches:
        return None

    plans: list[dict] = []
    spawn_count = 0
    for toml_text in matches:
        parsed = _parse_single_toml(toml_text)
        if parsed is None:
            parsed = {}

        action = parsed.get("action", "")
        if not action:
            return ParseError(
                'Missing required field: action = "...". '
                "Every OPENPROVER_ACTION block must include an action type. "
                f"Valid actions: {', '.join(ACTIONS)}."
            )
        if action not in ACTIONS:
            return ParseError(
                f'Unknown action: "{action}". '
                f"Valid actions: {', '.join(ACTIONS)}."
            )
        if action == "spawn":
            # Normalize tasks to a list of dicts. The model can write
            # `tasks = ["foo", "bar"]` (parsed as a list of strings) or
            # `[[tasks]] description = "..."` (parsed as a list of dicts);
            # downstream code assumes dicts.
            raw_tasks = parsed.get("tasks", [])
            if isinstance(raw_tasks, list):
                parsed["tasks"] = [
                    t if isinstance(t, dict) else {"description": str(t)}
                    for t in raw_tasks
                ]
            spawn_count += 1
            if spawn_count > 1:
                return ParseError(
                    "At most one spawn block is allowed per step. "
                    "Put ALL tasks inside a SINGLE spawn block using multiple [[tasks]] entries:\n"
                    "<OPENPROVER_ACTION>\n"
                    'action = "spawn"\n\n'
                    "[[tasks]]\n"
                    'summary = "First task"\n'
                    'description = """..."""\n\n'
                    "[[tasks]]\n"
                    'summary = "Second task"\n'
                    'description = """..."""\n'
                    "</OPENPROVER_ACTION>"
                )
        # Normalize items to a list of dicts (same as tasks above).
        # The model can write `items = ["slug"]` or malformed entries;
        # downstream code assumes dicts with "slug", "content", etc.
        if action == "write_items":
            raw_items = parsed.get("items", [])
            if isinstance(raw_items, list):
                parsed["items"] = [
                    it if isinstance(it, dict) else {"slug": str(it)}
                    for it in raw_items
                ]

        plans.append(parsed)

    return plans


def parse_saved_step_toml(text: str) -> dict | None:
    """Parse a saved planner.toml file (no OPENPROVER_ACTION tags)."""
    if tomllib is None:
        return _parse_toml_minimal(text)
    try:
        return tomllib.loads(text)
    except Exception:
        return _parse_toml_minimal(text)


def _parse_toml_minimal(text: str) -> dict | None:
    """Minimal TOML-ish parser for our specific format.

    Handles: top-level key = "value", triple-quoted multiline strings,
    key = [...] arrays, [[tasks]] and [[items]] array-of-tables.
    """
    result: dict = {}
    # Array-of-tables: [[tasks]], [[items]]
    array_tables: dict[str, list[dict]] = {"tasks": [], "items": []}
    current_table: dict | None = None

    lines = text.split('\n')
    i = 0
    while i < len(lines):
        line = lines[i].strip()

        # Skip empty lines and comments
        if not line or line.startswith('#'):
            i += 1
            continue

        # [[tasks]] or [[items]] - start a new table entry
        if line in ('[[tasks]]', '[[items]]'):
            table_name = line[2:-2]
            current_table = {}
            array_tables[table_name].append(current_table)
            i += 1
            continue

        # key = value
        m = re.match(r'(\w+)\s*=\s*(.*)', line)
        if not m:
            i += 1
            continue

        key = m.group(1)
        rest = m.group(2).strip()
        target = current_table if current_table is not None else result

        # Triple-quoted multiline string
        if rest.startswith('"""'):
            content_parts = [rest[3:]]
            i += 1
            while i < len(lines):
                if '"""' in lines[i]:
                    before = lines[i].split('"""')[0]
                    content_parts.append(before)
                    break
                content_parts.append(lines[i])
                i += 1
            target[key] = '\n'.join(content_parts).strip()
            i += 1
            continue

        # Single-line string
        if rest.startswith('"') and rest.endswith('"'):
            target[key] = rest[1:-1]
            i += 1
            continue

        # Array
        if rest.startswith('['):
            arr_text = rest
            while arr_text.count('[') > arr_text.count(']') and i + 1 < len(lines):
                i += 1
                arr_text += lines[i].strip()
            items = re.findall(r'"([^"]*)"', arr_text)
            target[key] = items
            i += 1
            continue

        # Boolean
        if rest in ('true', 'false'):
            target[key] = rest == 'true'
            i += 1
            continue

        # Bare value
        target[key] = rest
        i += 1

    for name, entries in array_tables.items():
        if entries:
            result[name] = entries

    return result or None
