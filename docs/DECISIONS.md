# Decision log

Each entry: context → decision → consequence. Newest last.

**D-001 (2026-12-17) Target and scope.** Goal: the fastest single-GPU inference engine for fal's Multiple
Angles LoRA on one NVIDIA RTX PRO 6000 Blackwell (96 GB, sm_120), at output quality that matches the
reference diffusers pipeline. Every headline number is measured on that GPU; other GPUs are only used
for quick correctness checks and are labelled as such.

**D-002 (2026-12-17) Repository layout** (`engine/`, `modal_apps/`, `bench/`,
`results/*.json`, generated README tables, `CHANGELOG.md` per build).
All GPU work runs on Modal.

**D-003 (2026-12-17) Quality gate before speed claims.** A speed row counts only if its images pass the
quality gate against the reference pipeline at the reference settings (same prompts, seeds, input
images): LPIPS / DINO similarity to the reference output and the camera-pose prompt adherence check in
`bench/`. Faster-but-different variants (few-step distillation, 4-bit weights) are reported as separate
rows with their quality numbers next to them, never mixed into the exact-settings headline.
