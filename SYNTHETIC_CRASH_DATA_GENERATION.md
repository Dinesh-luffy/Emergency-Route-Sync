# Synthetic Crash & Road-Hazard Data — Generation Specification v2

**Status:** Authoritative spec. Build to this document.
**Audience:** the engineer generating the synthetic dataset.
**Consumer:** Emergency Route Sync — Crash Detection Classifier (Model 1).

---

## 0. Read this before writing any code

### 0.1 What this data actually does

Model 1 drives **Path A** of Emergency Route Sync: a sensor-verified crash
triggers an **immediate, ungated emergency broadcast** — no human confirmation,
no arbitration delay. That means:

- **A false negative is a missed crash.** Someone in a real wreck gets no
  corridor, no alert, no automatic dispatch.
- **A false positive is a phantom emergency.** Traffic clears for nothing,
  trust in the system erodes, and repeat offenders get their device
  circuit-broken out of Path A entirely.

This is not a benchmark exercise. This dataset trains a model that will ship
inside a **commercial product installed in real vehicles**. Build it like the
output matters, because it does.

### 0.2 The commercial constraint — read carefully

This dataset is intended for **commercial use** in a product sold to fleet
operators. That imposes two hard rules:

**Rule 1 — Absolute prohibition on VZCrash derivation.**
VZCrash (Verizon Connect's 31k-crash IMU dataset) is licensed **CC BY-NC 4.0,
non-commercial only**. You must not:
- download, open, or inspect VZCrash while building this generator
- train any generative model (GAN/VAE/diffusion) on VZCrash samples
- fit distributions, extract statistics, or tune parameters against VZCrash
- "just look at a few examples to get a feel for realistic values"

Passing VZCrash-derived content through a generator does **not** launder the
license — derived output inherits the restriction. If our synthetic data's
realism traced back to VZCrash samples, the shipped product would be built on
data we have no commercial right to use. That is a real legal exposure, not a
formality.

**What you may use instead:** public crash-test and biomechanics literature
(§8 references), first-principles vehicle physics, and — pending license
confirmation — the project's own real crash exemplars (§0.3).

**Rule 2 — Provenance must be documented, not assumed.**
For a commercial safety product you must be able to demonstrate, later and
under scrutiny, where every training sample came from. §6 specifies the
provenance artifacts you must ship alongside the data. This is not
bureaucracy — it is the thing that lets this dataset be used commercially at
all.

### 0.3 Licensing status of the real reference data

The project holds `road_accident_imu_dataset_8000.csv` (Kaggle, ~3 distinct
crash events). **Its license has not yet been confirmed** for commercial use.

- Using it as a *visual/statistical sanity reference* while building the
  generator: fine.
- Using it as *training data for the shipped model*: **blocked until the
  project owner confirms its Kaggle license permits commercial use.** Ask
  before assuming.

Design the generator so it does not structurally depend on that file. It
should be parameterized from the literature values in §5, with the real
exemplars used only to sanity-check that your outputs land in a plausible
range.

---

## 1. Scope — you are generating two classes, and the second one matters more

### Class A — Synthetic crash events (positives, `label=1`)

Realistic IMU signatures of vehicle collisions across type and severity.

### Class B — Indian road hazards (hard negatives, `label=0`)

**This is the highest-value part of this dataset and the reason it exists.**

Emergency Route Sync's single most-documented technical risk is the *pothole
problem*: Indian roads produce high-magnitude vertical and lateral shocks —
potholes, speed breakers, rumble strips, unpaved sections — that closely
resemble crash signatures in IMU data. A crash detector trained only on
"crash vs. calm highway driving" will fire constantly on Indian roads, every
false positive erodes user trust, and the product becomes something drivers
switch off.

Existing negative data (UAH-DriveSet) is **Spanish motorway and secondary road
driving**. It contains essentially none of this. No public dataset covers it.
So we synthesize it.

**Class B is not filler. Generate it with the same rigor as Class A.** A model
that detects crashes perfectly but cannot tell a pothole from a collision is
not shippable.

---

## 2. Output format — exact specification

### 2.1 Directory layout

```
synthetic_crash_dataset/
├── PROVENANCE.md              # §6.1 — how this data was made, mandatory
├── manifest.csv               # §6.2 — one row per scenario file, mandatory
├── generator_config.json      # §6.3 — exact params + seed, mandatory
├── crash/                     # Class A
│   ├── crash_0001_frontal_moderate_braking.csv
│   ├── crash_0002_side_severe_nobraking.csv
│   └── ...
└── hazard/                    # Class B
    ├── hazard_0001_pothole_deep_60kmh.csv
    ├── hazard_0002_speedbreaker_sharp_25kmh.csv
    └── ...
```

One CSV = one continuous scenario. **Do not pre-cut into windows** — the
training pipeline does its own windowing (100 samples, 50% stride) and needs
continuous context around each event.

### 2.2 Columns — exact names, case-sensitive

```
acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z, speed, gps_lat, gps_lon, label
```

| Column | Meaning | Units | Notes |
|---|---|---|---|
| `acc_x` | Longitudinal (forward +) | **m/s²** | multiply g-values by 9.81 |
| `acc_y` | Lateral (right +) | **m/s²** | |
| `acc_z` | Vertical (up +) | **m/s²** | see §2.4 gravity |
| `gyro_x` | Roll rate | **rad/s** | multiply deg/s by π/180 |
| `gyro_y` | Pitch rate | **rad/s** | |
| `gyro_z` | Yaw rate | **rad/s** | |
| `speed` | Vehicle speed | **m/s** | not km/h |
| `gps_lat`, `gps_lon` | Position | decimal degrees | plausible slow drift along a route; not used by the model, don't over-invest |
| `label` | Per-row ground truth | `0` or `1` | §2.5 |

Float64. No nulls, no NaN, no infinities — anywhere, ever.

### 2.3 Sampling rate: exactly 50 Hz

Every row is 20 ms after the previous. Generate **natively** at 50 Hz.

Do not generate at another rate and resample — resampling leaves spectral
artifacts that a classifier can detect as "this file is synthetic," which is
precisely the failure mode §7.2 exists to catch.

*Why this is called out so hard:* the project already shipped a bug where
UAH data at 10 Hz was windowed as if it were 50 Hz, making its windows span
10 real seconds against the crash data's 2 seconds — a confound the model
could exploit instead of learning crash kinematics. Do not recreate that class
of bug.

### 2.4 Gravity convention — VERIFY BEFORE GENERATING

**Confirmed:** UAH-DriveSet (the existing negative class) is
**gravity-compensated** — mean acceleration magnitude is **0.43 m/s²**, not
9.81. Gravity has been removed.

**Unconfirmed:** whether the Kaggle crash dataset (positive class) includes
gravity. If it does, its windows sit at ~9.8 m/s² magnitude while every UAH
window sits at ~0.4 — a perfectly separating feature with nothing to do with
crashes, which would let a model score ~100% by detecting *which file a sample
came from*.

**Before generating anything, get the project owner to confirm which convention
the pipeline standardizes on.** Then match it exactly.

Default assumption unless told otherwise: **gravity-compensated (linear
acceleration, gravity removed)**, matching UAH. Under that convention:
- vehicle at rest → all three accel axes ≈ 0 ± noise
- steady cruise → ≈ 0 ± noise, small road-input variation
- braking at 0.5 g → `acc_x` ≈ −4.9 m/s²

If the project standardizes on gravity-included instead, add a constant
+9.81 m/s² to `acc_z` throughout (level attitude) and re-derive every
magnitude figure in §5 accordingly.

**Whichever is chosen, both classes must use the same convention.** A
convention mismatch between positives and negatives is a silent,
metric-inflating catastrophe.

### 2.5 Labeling semantics

- `label=1` — rows within the impact pulse and its immediate high-magnitude
  aftermath (see §5.2 phase 2 and 3a).
- `label=0` — everything else, including all of Class B, including the
  hazard shock itself.

Do **not** label a whole file `1`. Downstream, a 100-sample window counts as a
positive only if **≥20% of its rows** are `label=1`, so precise per-row
boundaries decide which windows become positives. Sloppy labeling silently
changes your class balance.

**Class B is labeled `0` throughout — that is the entire point.** A pothole
strike is a genuine high-G event that is genuinely not a crash.

---

## 3. Dataset composition

### 3.1 Volume target

| Class | Scenario files | Rationale |
|---|---|---|
| A — crashes | **200–300** | Each file = one independent crash event |
| B — hazards | **300–400** | Must outnumber crashes; this is the false-positive defense |

**Independent scenarios matter far more than total rows.** The existing real
dataset's core weakness is that its ~8000 rows contain only **3 distinct crash
events** — a model cannot learn what varies *between* crashes from 3 examples,
no matter how many overlapping windows you slice from them. 250 genuinely
distinct scenarios beats 25 scenarios repeated with seed tweaks.

Each file: **20–60 seconds** of continuous data (1000–3000 rows at 50 Hz).

### 3.2 Class A mix

| Crash type | Share | Notes |
|---|---|---|
| Frontal | 35% | Most common; best-characterized in literature |
| Rear-end (struck from behind) | 20% | Lower peak, distinct rebound signature |
| Side / T-bone | 25% | Lateral-dominant |
| Rollover | 8% | Long multi-axis event, genuinely rare — do not over-represent |
| Low-speed / minor | 12% | Fender-bender range; tests the decision threshold |

Cross-cut every type with:
- **Severity:** minor / moderate / severe (see §5.3 magnitude bands)
- **Pre-impact braking:** ~50% with hard braking, ~50% with none (an
  intersection T-bone has zero warning; a model trained only on
  "braking→impact" will miss unwarned collisions)
- **Impact speed:** spread across 20–120 km/h, correlated with severity
- **Vehicle class:** light / medium / heavy (heavier → lower peak g, longer
  pulse for equivalent severity)

### 3.3 Class B mix

| Hazard | Share | Notes |
|---|---|---|
| Pothole strike | 30% | Sharp single vertical shock; the canonical false positive |
| Speed breaker / hump | 25% | Two-axle double bump, distinctive spacing |
| Rumble strip | 15% | Periodic high-frequency vertical oscillation |
| Unpaved / broken road | 15% | Sustained multi-second vertical roughness |
| Aggressive maneuvers | 10% | Hard braking, sharp swerve, aggressive lane change |
| Kerb strike / minor scrape | 5% | Genuinely near the crash boundary — the hardest negatives |

Vary vehicle speed across all of these — **the same pothole at 60 km/h looks
very different from 20 km/h**, and speed-dependent variation is exactly what
the model needs to learn.

---

## 4. Scenario structure

Every file follows this timeline:

```
[ Phase 1: pre-event driving ]→[ Phase 2: event ]→[ Phase 3: aftermath ]→[ Phase 4: settle ]
        5–30 s                    80 ms – 3 s          0.5–1.5 s           remainder
```

### 4.1 Phase 1 — Pre-event driving (both classes)

Plausible driving at scenario speed. Not a flat line — real driving has
continuous low-amplitude road input, minor steering, speed variation. Include:
- road-surface noise appropriate to the scenario's road type
- gentle speed/heading variation
- occasional mild events (lane change, mild braking)

**For ~50% of Class A:** hard braking immediately before impact — sustained
**−0.6 g to −1.0 g** (−5.9 to −9.8 m/s²) on `acc_x` for 1–3 s, optionally with
4–12 Hz oscillation superimposed (ABS modulation). The other ~50%: no warning
at all.

### 4.2 Phase 2 — The event

See §5 for full parameter tables.

### 4.3 Phase 3 — Aftermath

**Class A:** decaying oscillation over 0.5–1.5 s — suspension rebound,
structural ringing. Model as an exponentially-decaying sinusoid, ~5–15 Hz,
envelope decaying to near-baseline. Do **not** cut from peak straight to flat;
that discontinuity is physically wrong and trivially learnable as a synthetic
fingerprint.

**Class B:** shorter settle (0.2–0.6 s), lower amplitude — a pothole rings the
suspension briefly, it does not deform structure.

### 4.4 Phase 4 — Settle

**Class A:** speed drops sharply toward 0 (severe) or partially (minor).
Accel/gyro settle to low-noise baseline. Keep small idle vibration — engines
run after crashes; a dead-flat zero signal is unrealistic.

**Class B:** driving continues normally. Speed unchanged or briefly dipped.
**This resumption is a genuine discriminative signal** — after a real crash the
vehicle stops; after a pothole it drives on. Make it accurate.

---

## 5. Physics parameters

All values assume **gravity-compensated** convention (§2.4). All in vehicle
frame (chassis-mounted IMU), **not** occupant-body values.

### 5.1 Axis convention

- `acc_x` — longitudinal, **forward positive**. Frontal impact → large negative.
- `acc_y` — lateral, **right positive**. Struck on left → large positive.
- `acc_z` — vertical, **up positive**. Pothole → sharp negative then positive rebound.
- `gyro_x` roll, `gyro_y` pitch, `gyro_z` yaw.

### 5.2 Pulse shape

Real crash pulses are **back-loaded** — acceleration builds through the pulse
rather than peaking immediately [1][2]. Use an asymmetric raised-cosine or
skewed haversine with the peak at **~55–70% through** the pulse duration.

Avoid perfect triangles, perfect squares, and symmetric Gaussians — idealized
shapes are themselves a synthetic tell.

### 5.3 Class A — crash parameters

| Type | Dominant axis | Peak (minor) | Peak (moderate) | Peak (severe) | Duration |
|---|---|---|---|---|---|
| Frontal | `acc_x` (−) | 5–12 g | 15–28 g | 30–45 g | 80–150 ms |
| Rear-end | `acc_x` (+) | 4–9 g | 10–20 g | 20–30 g | 90–160 ms |
| Side/T-bone | `acc_y` | 6–14 g | 16–30 g | 30–45 g | 70–130 ms |
| Low-speed | varies | 2–5 g | — | — | 100–200 ms |

(g → m/s²: ×9.81. So 20 g = 196 m/s².)

Modern vehicles trend toward **higher peak, shorter duration** than older ones
[1]. Heavier vehicles: lower peak, longer pulse at equivalent severity.

**Rollover** is structurally different — do not model it as a spike:
- Duration **1–3+ s**, not milliseconds
- Sustained roll rate on `gyro_x`: **2–8 rad/s**, persisting through the event
- Repeated vertical impacts on `acc_z` each ground contact: **5–20 g**,
  spaced 300–800 ms apart
- Multi-axis throughout — significant `acc_y` and `gyro_z` coupling

### 5.4 Class B — hazard parameters

| Hazard | Dominant axis | Peak | Duration | Signature |
|---|---|---|---|---|
| Pothole (shallow) | `acc_z` | 1.5–4 g | 40–90 ms | Single sharp down-up |
| Pothole (deep, speed) | `acc_z` | **4–9 g** | 50–120 ms | **Deliberately in crash range** |
| Speed breaker | `acc_z` | 2–6 g | 150–400 ms | **Two bumps** (front then rear axle), spacing = wheelbase ÷ speed |
| Rumble strip | `acc_z` | 0.5–2 g | 1–3 s | Periodic **15–40 Hz** oscillation |
| Unpaved road | `acc_z`, `acc_y` | 1–3 g | 3–15 s | Sustained broadband roughness |
| Hard braking | `acc_x` (−) | 0.6–1.0 g | 1–3 s | Sustained, not impulsive |
| Sharp swerve | `acc_y`, `gyro_z` | 0.4–0.8 g | 1–2 s | Lateral + yaw coupled |
| Kerb strike | `acc_y`, `acc_z` | 3–7 g | 60–150 ms | Hardest negative — near crash boundary |

**Deep potholes at speed genuinely overlap the minor-crash magnitude range.
This is intentional and is the entire point of Class B.** The model must learn
to separate them on *structure* — axis distribution, duration, aftermath,
whether the vehicle stopped — rather than raw magnitude alone.

**Speed breaker axle spacing:** the two bumps are separated by
`wheelbase / speed` seconds. At 2.7 m wheelbase and 25 km/h (6.9 m/s) →
~390 ms apart. At 40 km/h → ~245 ms. Compute this properly; it is a real,
learnable, physically-grounded discriminator.

### 5.5 Gyroscope coupling — do not leave gyro flat

Real impacts are never perfectly symmetric. Every translational event produces
some rotational response:

| Event | Expected gyro response |
|---|---|
| Frontal impact | Pitch (`gyro_y`) nose-dive, 0.3–1.5 rad/s |
| Side impact | Roll (`gyro_x`) + yaw (`gyro_z`), 0.5–3 rad/s |
| Rear impact | Pitch, smaller magnitude |
| Pothole | Brief roll (single-wheel strike) 0.2–0.8 rad/s |
| Speed breaker | Pitch on each axle crossing, low roll (both wheels hit together) |

A large acceleration spike with flat gyro is physically impossible and an
obvious synthetic artifact.

**Note:** the UAH negative class has **synthetic gyro** (UAH hardware has no
gyroscope — values were derived by differentiating GPS heading and
accelerometer roll/pitch). Your synthetic gyro should be *physically*
realistic, not matched to UAH's derivation artifacts.

### 5.6 Noise model — everywhere, not just in calm segments

Add realistic sensor noise across the **entire** file — pre-event, during the
peak, and after.

- Accelerometer: Gaussian, σ ≈ 0.02–0.08 m/s², plus slow bias drift
- Gyroscope: Gaussian, σ ≈ 0.002–0.01 rad/s, plus slow bias drift
- Optionally: quantization to a realistic sensor LSB
- Vary the noise floor **between** files (different units, different mounting)

A pristine noiseless impact pulse sitting next to noisy calm driving is the
single most common synthetic-data giveaway. Do not do it.

---

## 6. Provenance artifacts — mandatory for commercial use

### 6.1 `PROVENANCE.md`

Must state:
- Who generated the data, when, with what tool version
- **Explicit statement that no VZCrash data or VZCrash-derived statistic was
  used at any point**
- Every source consulted for physics parameters (the §8 references)
- Whether the Kaggle real exemplars were used, and in what role (reference
  only vs. training input) — plus their license status
- Known limitations and intended use

### 6.2 `manifest.csv`

One row per scenario file:

```
filename, class, subtype, severity, impact_speed_kmh, vehicle_class,
peak_accel_ms2, peak_axis, event_start_row, event_end_row, duration_s,
n_rows, random_seed, generator_version
```

This makes the dataset auditable, lets us slice metrics by scenario type, and
lets anyone regenerate any single file.

### 6.3 `generator_config.json`

Every parameter and the master seed. **The whole dataset must be exactly
reproducible from this file plus the generator source.** For a safety-critical
commercial product, "we can't reproduce our training data" is not an acceptable
answer.

### 6.4 Generator source code

Version-controlled, in the repo. Not a notebook that lived on one laptop.

---

## 7. Acceptance criteria — verify before handing over

### 7.1 Automated checks (all must pass)

- [ ] Every file: exactly the 10 columns, correct names/order, no nulls/NaN/inf
- [ ] Every file: 50 Hz, uniform row spacing, 1000–3000 rows
- [ ] Gravity convention matches §2.4 and is **identical across both classes**
- [ ] Class A: every file has ≥1 `label=1` row; label runs are contiguous
- [ ] Class B: **zero** `label=1` rows in any file
- [ ] `manifest.csv` row count == actual file count; every filename resolves
- [ ] Regenerating from `generator_config.json` reproduces byte-identical output
- [ ] Peak magnitudes fall within the §5 bands for each declared subtype
- [ ] Speed-breaker axle spacing matches `wheelbase / speed` within 10%

### 7.2 The adversarial check — the important one

**Train a binary classifier to distinguish synthetic windows from real windows**
(real = UAH negatives and, if licensing permits, the Kaggle crash exemplars).
Use the same 56 hand-crafted features the production Random Forest uses.

- **AUC ≈ 0.5–0.7** → good. Synthetic data is statistically hard to separate
  from real.
- **AUC > 0.9** → **fail.** Your generator has a fingerprint. The crash model
  will learn that fingerprint instead of crash physics, and every metric you
  produce will be inflated garbage.

If it fails, inspect feature importances — they will tell you exactly which
statistic is leaking (usually noise floor, gravity offset, or a too-clean
pulse shape). Fix and re-run.

**This check is not optional.** It is the difference between synthetic data
that helps and synthetic data that silently destroys the model's real-world
performance while making the metrics look better.

### 7.3 Visual review

Plot 20 random scenarios per class (all 6 channels). A human must eyeball
them against the real crash exemplars. If they look obviously synthetic to a
person, they are obviously synthetic to a classifier.

### 7.4 Distribution review

Histogram peak magnitude, duration, and speed across the dataset. Check for
unintended clustering — if 200 "varied" scenarios pile up at three magnitude
values, the varying isn't working.

---

## 8. What NOT to do

| Don't | Why |
|---|---|
| Touch VZCrash in any capacity | §0.2 — licensing firewall |
| Generate at ≠50 Hz and resample | Spectral artifacts → §7.2 failure |
| Use different gravity conventions per class | Perfectly separating confound |
| Make one template with 300 seeds | Not 300 independent events |
| Leave gyro flat during impacts | Physically impossible |
| Use noiseless pulses | Most common synthetic tell |
| Skip Class B | Product fails on real Indian roads |
| **Report metrics measured on synthetic test data** | Meaningless — measures generator recognition, not crash detection. Synthetic is for **training only**. All reported metrics must come from held-out **real** data. |

---

## 9. Deliverables checklist

- [ ] `crash/` — 200–300 CSVs, spec-compliant
- [ ] `hazard/` — 300–400 CSVs, spec-compliant
- [ ] `manifest.csv`
- [ ] `generator_config.json`
- [ ] `PROVENANCE.md`
- [ ] Generator source, version-controlled
- [ ] §7.1 automated check results
- [ ] §7.2 adversarial AUC result **with the number reported**
- [ ] §7.3 visual review plots

---

## References

Physics parameter ranges are drawn from public crash-test and biomechanics
literature — independent of VZCrash:

[1] *Homogenization of Vehicle Fleet Frontal Crash Pulses from 2000–2010* —
    peak deceleration and pulse duration trends across model years; basis for
    the frontal magnitude/duration bands and the modern-vehicle trend note.

[2] *Full Frontal Car Crash Tests: Empirical Evidence about Shape of
    Deceleration Pulses* — basis for the back-loaded pulse shape requirement.

[3] NHTSA/IIHS side-impact (MDB and pendulum) test literature — cited here
    partly as a **warning**: published side-impact figures are frequently
    occupant-body measurements (e.g. pelvic acceleration), which are *not* the
    same quantity as chassis IMU readings and run substantially higher. Use
    vehicle-frame values.

[4] NHTSA side-collision / rollover-transition statistics — basis for
    rollover's low share of the crash mix.

The bands in §5 are deliberately **wide and conservative** because they derive
from summary-level sourcing. If you need tighter values, consult the primary
papers directly — do not narrow the ranges arbitrarily, and do not narrow them
by looking at VZCrash.
