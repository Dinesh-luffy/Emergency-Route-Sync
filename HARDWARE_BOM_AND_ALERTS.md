# Alert Output Design & Bill of Materials

**Status:** Design decision record + costed BOM (estimates, pre-quotation).
**Scope:** how a nearby driver actually receives the alert, and what the
retrofit unit costs to build.

---

## PART 1 — ALERT OUTPUT DESIGN

### 1.1 What the receiving driver actually needs

Every ERS unit is both a sender and a receiver. When a verified emergency is
broadcast nearby, the driver receiving it needs three things, in this order:

1. **That there is one** — must reach them without requiring they be looking
   anywhere in particular
2. **Which direction it's coming from** — otherwise they cannot decide which
   way to move
3. **Roughly how close / how urgent** — determines whether to act now or stay
   aware

Anything beyond those three is decoration, and decoration on a windscreen is
a liability.

### 1.2 Glanceable, not readable — the distinction that matters

There is a real difference between a display a driver **glances at** and one
they **read**:

- A directional indicator (an arrow, a lit segment on one side) is understood
  in roughly half a second, in peripheral vision, the same way a blind-spot
  warning lamp works.
- A line of scrolling text requires sustained foveal attention and multiple
  glances away from the road. Driver-distraction guidance generally treats a
  single glance beyond ~2 seconds as unsafe, and text on a moving display
  reliably exceeds that.

So: **the unit gets a display, but it displays symbols, not sentences.** This
preserves the project's original no-screen rationale (avoiding
distracted-driving liability and OEM dashboard dependency) while still giving
the driver something to *see*, which is what you asked for. If a fleet
customer later demands text, that becomes an explicit, documented trade-off —
not a default.

### 1.3 Specified output

**Audio — primary channel.**
- Small 3 W speaker driven by a class-D amplifier
- Two-stage design: an attention tone (rising two-tone chirp, distinct from
  reversing sensors and indicator clicks), followed by a short spoken phrase
  from pre-recorded audio stored on the device — *"Emergency vehicle, left"*
- Pre-recorded clips, not text-to-speech: no cloud round trip, no latency, and
  it works with zero signal
- Multi-language by simply shipping different clip sets — important for Indian
  fleet deployment (Hindi, English, Tamil, Telugu, Marathi, Bengali as a
  starting set)
- Volume auto-scales with cabin noise estimated from vehicle speed

**Visual — secondary channel.**
- An 8-segment addressable LED bar (WS2812B-class) on the unit's antenna puck
  at the windscreen base, in the driver's peripheral vision without obscuring
  the road
- **Direction**: the segment(s) toward the emergency's bearing illuminate
- **Proximity**: pulse rate increases as the emergency vehicle closes
- **Severity/tier**: colour — amber for a civilian SOS, red for a
  sensor-verified crash or an ambulance on Path A
- Auto-dimming via ambient light sensor, so it is not blinding at night

**Why the LED sits on the antenna puck rather than the main unit:** the main
unit is under the seat (see `HARDWARE_MOUNTING_DESIGN.md`), where nobody can
see it. The puck is already at the windscreen base for GNSS/cellular reasons,
so it is the natural place for a driver-visible indicator. One cable, two
jobs.

### 1.4 Deliberately excluded

- **External-facing display on the emergency vehicle.** Tempting, but a
  following driver cannot read a screen on a car ahead at speed, and it does
  nothing for the vehicles further up the road that actually need to move.
  The whole point of the cellular tier is reaching vehicles *beyond* line of
  sight. An external display solves the wrong problem.
- **Any driver-facing text screen.** See §1.2.
- **Haptic seat/steering feedback.** Requires OEM integration, which the
  project has deliberately avoided.

---

## PART 2 — CRITICAL SENSOR ISSUE FOUND WHILE COSTING

The project spec has so far said "MPU6050-class IMU." **That part cannot
measure a crash.**

The MPU6050 and similar consumer 6-axis IMUs have a maximum accelerometer
range of **±16 g**. The crash magnitudes in
`SYNTHETIC_CRASH_DATA_GENERATION.md` §5.3 are:

- Minor crash: 5–14 g — measurable
- Moderate crash: 15–30 g — **clips**
- Severe crash: 30–45 g — **clips badly**

A clipped signal loses exactly the peak that distinguishes a severe crash
from a moderate one, and the flat-topped waveform is not what the model was
trained on. The detector would still fire on a big impact, but every
magnitude-derived feature above 16 g is meaningless, and severity estimation
for the insurance-grade crash report becomes impossible.

**Fix: dual-accelerometer design.**

| Sensor | Range | Purpose |
|---|---|---|
| 6-axis IMU (MPU6050 / ICM-42688 class) | ±16 g, ±2000 °/s | Normal driving, kinematic urgency, gyroscope, pothole-range events |
| Dedicated high-g accelerometer (H3LIS331DL / ADXL375 class) | ±200–400 g | Impact capture without saturation |

Both are sampled; the high-g channel is only consulted when the low-g channel
approaches saturation. This is standard practice in airbag and crash-recorder
electronics, and it is how the synthetic data's 45 g ceiling becomes
measurable in the field rather than aspirational.

**This changes the BOM and should be reflected in the paper's hardware
description.**

---

## PART 3 — BILL OF MATERIALS

All figures are **indicative estimates in INR**, based on typical Indian
distributor pricing for modules. They are **not quotations.** Actual cost
depends on supplier, volume, and whether modules or bare ICs are used.

### 3.1 Per-unit BOM

| # | Component | Notes | Prototype (1–10 units) | Volume (1,000+) |
|---|---|---|---|---|
| 1 | MCU module (ESP32-S3, Wi-Fi + BLE) | Edge inference, BLE tier | ₹400 – 550 | ₹280 – 350 |
| 2 | 6-axis IMU (±16 g) | Normal motion, gyro | ₹120 – 200 | ₹70 – 110 |
| 3 | **High-g accelerometer (±200 g)** | **Impact capture — see Part 2** | ₹450 – 1,200 | ₹300 – 700 |
| 4 | GNSS module — **must support NavIC/IRNSS** (see §3.5) | Position, heading, speed | ₹800 – 1,400 | ₹500 – 850 |
| 5 | Cellular modem (LTE Cat-1, e.g. EC200U) | Primary transport | ₹1,300 – 2,200 | ₹950 – 1,500 |
| 6 | eSIM (MFF2 solderable) | Independent of driver's phone | ₹120 – 250 | ₹80 – 150 |
| 7 | Combo GNSS + LTE antenna puck | Windscreen base | ₹350 – 600 | ₹220 – 380 |
| 8 | Speaker (3 W) + class-D amplifier | Primary alert channel | ₹130 – 250 | ₹80 – 150 |
| 9 | Addressable LED bar + ambient light sensor | Directional indicator | ₹120 – 250 | ₹70 – 150 |
| 10 | Power supply (automotive buck, 12 V → 5 V/3.3 V) | Load-dump tolerant | ₹180 – 350 | ₹110 – 220 |
| 11 | Protection (TVS, reverse-polarity, fusing) | Alternator spike survival | ₹80 – 160 | ₹50 – 100 |
| 12 | Backup power (supercap or small LiFePO4) | Report a crash after power loss | ₹250 – 450 | ₹150 – 300 |
| 13 | Enclosure, ruggedised, IP54 | Floor-level dust/water | ₹250 – 500 | ₹120 – 250 |
| 14 | PCB fabrication | 4-layer, small form factor | ₹300 – 600 | ₹90 – 180 |
| 15 | Assembly + test | SMT, functional test, calibration | ₹400 – 900 | ₹150 – 300 |
| 16 | Harness, fuse tap, mounting hardware | Install kit | ₹200 – 350 | ₹120 – 200 |
| | **Estimated total, per unit** | | **₹5,350 – 9,910** | **₹3,290 – 5,740** |

**Working figures:** roughly **₹7,000–8,000 per prototype unit**, trending
toward **₹4,000–5,000 at volume**. The cellular modem and the high-g
accelerometer are the two largest levers.

### 3.2 Non-recurring engineering (one-time)

| Item | Estimate |
|---|---|
| PCB design and 2–3 prototype iterations | ₹40,000 – 1,00,000 |
| Enclosure design and tooling (low-volume 3D print → injection mould) | ₹25,000 – 3,00,000 |
| Certification: WPC/ETA for the short-range tier | ₹50,000 – 1,50,000 |
| Automotive EMC / vibration pre-compliance testing | ₹75,000 – 2,00,000 |

Injection-mould tooling is the step change — worth deferring until fleet
volume justifies it. 3D-printed or off-the-shelf enclosures are adequate for
a pilot.

### 3.3 Recurring, per unit per month

| Item | Estimate |
|---|---|
| eSIM data (IoT tariff, low-volume telemetry) | ₹40 – 150 / month |
| Cloud infrastructure, amortised per device | ₹15 – 40 / month |
| **Total recurring cost base** | **₹55 – 190 / month** |

Telemetry is small (kinematic + GPS, no video), so an IoT data tariff is
sufficient. This cost base sits underneath the subscription pricing in the
business model — the margin structure works because the recurring cost is
tens of rupees, not hundreds.

### 3.4 What this implies commercially

At roughly ₹4,000–5,000 build cost at volume, a hardware price in the
**₹8,000–12,000** range leaves healthy margin while staying below the cost of
most commercial fleet telematics units — which this device also replaces,
since it records signed crash evidence. Combined with a subscription of a few
hundred rupees per vehicle per month against a ₹55–190 cost base, the unit
economics are workable.

**These numbers need supplier quotations before they go in front of an
investor or a customer.** They are engineering estimates for planning, not
commitments.

### 3.5 The AIS-140 convergence — why the price point is not the problem

The natural objection to a ₹8,000–12,000 device is that an Indian buyer will
not pay it. For a **private consumer, that is almost certainly correct** —
dashcams sell for ₹2,000–6,000 and basic trackers for less. This is precisely
why the go-to-market is fleet-first, and that instinct is sound.

For **commercial fleets the economics are entirely different, because the
spend is already mandatory.**

**AIS-140** (Automotive Industry Standard 140, published by ARAI under MoRTH)
requires most public-service and national-permit commercial vehicles to carry
a **Vehicle Location Tracking Device (VLTD)** with:

- continuous position reporting to a state-approved backend
- **one or more panic buttons** for driver or passenger
- an embedded SIM
- **dual-constellation GNSS including NavIC/IRNSS**, India's own satellite
  system

Compliance is enforced by state RTOs at registration, fitness renewal and
permit issuance. Current market pricing for AIS-140 VLTDs is roughly
**₹3,500 – ₹12,000 per vehicle**.

Three consequences:

1. **Our price sits inside a band fleets already pay.** We are not asking for
   new budget so much as competing for budget that is legally compelled.
2. **The functional overlap is substantial.** AIS-140 already mandates a
   panic button — functionally the manual SOS trigger — plus eSIM and GNSS.
   Emergency Route Sync adds trust verification, arbitration and the corridor
   broadcast on top of hardware the regulation already requires.
3. **NavIC support becomes a hard BOM requirement** if we pursue this path,
   which is why item 4 above is now specified as NavIC-capable rather than a
   generic GPS module. This raises GNSS cost modestly.

**The honest caveat:** actually *replacing* a fleet's AIS-140 device requires
AIS-140 certification through ARAI or ICAT — a genuine regulatory programme
with real cost and lead time, not a formality. Until then Emergency Route Sync
is an **additional** device alongside a compliant VLTD, competing on its own
merits rather than on displacement.

Certification is therefore a strategic decision to take deliberately, with
its own budget and timeline, once pilot data justifies it. It is listed in
open items below, not assumed.

---

## Open items

- [ ] Obtain real quotations for items 3, 4 and 5 — they dominate the BOM
- [ ] Select the specific high-g accelerometer and confirm its sampling rate
      supports the 50 Hz windowing (most support far higher)
- [ ] Decide LTE Cat-1 vs. Cat-M/NB-IoT — cheaper modem, but confirm a
      persistent MQTT session is viable on the chosen bearer
- [ ] Record and validate the multi-language alert clip set with real drivers
- [ ] Confirm the LED bar's placement does not fall within the regulated
      windscreen obstruction zone
- [ ] Select a NavIC/IRNSS-capable GNSS module and confirm its cost delta
- [ ] Scope AIS-140 certification (ARAI/ICAT): cost, lead time, and test
      requirements — decide whether to pursue displacement of the mandated
      VLTD or to sit alongside it in the pilot phase
