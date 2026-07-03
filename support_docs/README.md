# TASK_TEMPLATE — how to use this with Cursor

Copy this whole folder fresh for each task you claim. Rename the copy to the task
name, drop the prepared `public/` (and `private/`) data into it, and open the
folder in Cursor. The rules load automatically.

## What's here

    .cursor/rules/        Auto-loaded Cursor rules (do not need to @-mention)
      00-project-overview.mdc      always on  — what the project + deliverable are
      01-golden-solution-rules.mdc always on  — hard rules / known rejection causes
      02-train-py-constraints.mdc  train.py   — entry-point + runtime + leakage rules
      03-llm-conduct.mdc           always on  — keeps Cursor in assistant mode
      04-writing-style.mdc         always on  — prose must not read AI-generated
      05-modeling-process.mdc      always on  — how to build the pipeline (process)
    QUICKSTART.md                  Setup + per-task loop + full claim-to-submit workflow
    PLAYBOOK.md                    Universal EDA checklist + per-modality pipeline/bar/techniques
    TASK_NOTES.md                  Fill in per task BEFORE modeling
    eda_probe.py                   Dumps the data inventory to files (run first)
    baseline_ceiling_probe.py      Baseline, ceiling proxy, and spread (run before building)
    SELF_REVIEW_PROMPTS.md         Run the reviewer's own prompts on yourself first
    atd-autoQC.md                  Project's attention-to-detail judge (run last)
    PRE_SUBMISSION_CHECKLIST.md    Run every item before uploading
    DEPENDENCY_REFERENCE.md        Anchors, pins, and the verify-with-pip-check rule
    submission/                    train.py writes submission.csv here

## How the rules load
- `.cursor/rules/*.mdc` with `alwaysApply: true` are included in Cursor's context
  on every request in this folder — no action needed from you.
- `02-train-py-constraints.mdc` is globbed to `train.py`, so it activates when
  that file is in play.
- The reference docs are NOT auto-loaded. Pull them into a chat when you want them
  with `@PLAYBOOK.md`, `@PRE_SUBMISSION_CHECKLIST.md`, `@DEPENDENCY_REFERENCE.md`,
  etc.

## Recommended per-task loop
1. Copy the template, rename, add the prepared data.
2. Open in Cursor. Fill in `TASK_NOTES.md` first — ask Cursor to interview you
   from it rather than letting it guess.
3. Build `train.py` with Cursor as assistant. It will ask before modeling
   (strict mode). You make the calls.
4. Before upload: `@PRE_SUBMISSION_CHECKLIST.md` and go through every item.
   Then run the atd-autoQC prompt over `train.py` + `README.md`.

## Keeping the rules current
These files encode the project's rules as of your screenshots and the instruction
PDF. The harness pins and workflow are explicitly described as moving targets
(e.g. the #12359 dependency migration, the shift into Studio). When leadership
posts an update in Slack, edit the relevant `.mdc` / reference file so Cursor
never works from a stale rule. Treat #mle_announcements as the source of truth
over these files where they disagree.

## Reminder on ownership
Strict mode is deliberate. The project off-boards for LLM slop and for "the LLM
suggested it" as a defense. These files make Cursor a sharp assistant, not a
driver. Every decision is still yours to make and defend.
