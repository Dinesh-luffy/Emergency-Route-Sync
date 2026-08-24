# VZCrash research-only evaluation (DO NOT MERGE INTO PRODUCTION)

## What this directory is for

VZCrash (Bianconcini et al., "VZCrash: A Large-Scale IMU Dataset of Ego-Vehicle
Crashes," IEEE ITSC 2026, https://huggingface.co/datasets/vzc-research-chapter/VZCrash)
is licensed **CC BY-NC 4.0 — non-commercial use only**. Emergency Route Sync is a
commercial product (fleet hardware sale + subscription, see the paper's
Deployment Strategy section), so anything trained on VZCrash cannot ship in the
product without the authors' explicit written commercial-use permission.

This directory exists to keep that boundary real, not just documented. Any model,
checkpoint, feature statistics, or derived artifact that touched VZCrash data
lives **only** here — used to generate supplementary evaluation numbers for the
IEEE INDICON paper (legitimate non-commercial academic research use) — and is
never copied, merged, or referenced by `models/crash_detector/` or anything that
feeds the production build.

## Rules

1. **Nothing in `models/crash_detector/saved_model/` may be trained on, fine-tuned
   on, or statistically derived from VZCrash.** That model is the one that ships.
2. **Nothing in this directory is imported by, or imports from, the production
   pipeline** (`app/`, `simulation/`, anything served by the FastAPI backend).
3. Raw VZCrash files (once access is granted) should be downloaded into
   `research/vzcrash_eval/data/` (gitignored — do not commit the raw dataset).
4. Any script here that trains a model should say so in a header comment:
   "Research-only. Trained on VZCrash (CC BY-NC 4.0). Not for production use."
5. The paper must state explicitly (already drafted this way) that VZCrash
   results are supplementary research evaluation, and the deployed system is
   trained on separately-licensed data.
6. If you ever want to use VZCrash (or anything derived from it) in the actual
   product, that requires a written commercial license from the VZCrash authors
   first — see the outreach email sent to Tommaso Bianconcini (Verizon Connect).
   Don't assume "we asked" means "we can" until there's a yes in writing.

## What does NOT need to live here

The synthetic crash-data augmentation pipeline for the **product** track is
explicitly VZCrash-independent (grounded in public crash-test/biomechanics
literature and the project's own already-licensed real crash exemplars) — see
`SYNTHETIC_CRASH_DATA_GENERATION.md` at the repo root. That work belongs in
`models/crash_detector/` like everything else, not here.
