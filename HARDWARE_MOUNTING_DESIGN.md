# Hardware Mounting & Installation Design

**Status:** Design decision record. Applies to the ERS retrofit unit.
**Why this document exists:** mounting is not a packaging detail. It is
upstream of the crash detector's accuracy, the pothole false-positive
problem, and the axis/gravity conventions the training pipeline depends on.
A correct model on a badly mounted device produces garbage.

---

## 1. Why mounting is a first-order engineering decision

An IMU measures the motion of **whatever it is rigidly attached to** — not
the vehicle. Three consequences drive the entire design:

**1.1 A compliant mount is a mechanical filter you did not design.**
Mounted on a flexing plastic dashboard, a suction cup, or an OBD-II dongle
hanging off its connector, the sensor measures the *mount's* resonance
superimposed on the vehicle's motion. A compliant mount simultaneously
**attenuates the genuine crash impulse** (which is short and high-frequency,
80–150 ms) and **amplifies road-input frequencies near the mount's resonance**.
That is precisely backwards for our hardest problem: separating a pothole
strike from a real collision. Mount compliance actively destroys the signal
distinction the model is trying to learn.

**1.2 Distance from the centre of gravity injects rotational artefacts.**
A sensor at distance `r` from the vehicle's CoG does not read the CoG's
acceleration. Rotation adds a centripetal term (`ω²r`) and angular
acceleration adds a tangential term (`αr`). During a crash involving yaw or
roll — most real crashes — a far-from-CoG sensor reads substantially
different magnitudes than the vehicle actually experiences. The same error
appears in ordinary cornering, adding noise to the negative class.

**1.3 Orientation must be known, not assumed.**
Every axis convention decision in the training pipeline (`acc_x` =
longitudinal, `acc_z` = vertical, the gravity-normalisation work) assumes
readings arrive in the **vehicle frame**. A device installed at an arbitrary
angle delivers the device frame instead. Without correction, each installation
has a different axis mapping and the model receives incoherent input. See §5.

---

## 2. Competing requirements

| # | Requirement | Pulls toward |
|---|---|---|
| R1 | Rigid coupling to vehicle structure | Steel floor pan, seat rails, structural members |
| R2 | Close to vehicle CoG | Low, central, near the B-pillar line |
| R3 | GPS sky visibility | High, near glass |
| R4 | Cellular signal | Away from enclosed metal |
| R5 | Thermal survival | Away from the dashboard and direct sun |
| R6 | Retrofit installable without dismantling the car | Accessible trim areas |
| R7 | No obstruction of driver's view | Not on the windscreen centre |
| R8 | Tamper and theft resistance | Concealed |
| R9 | Stable power | Near the fusebox / ignition-switched supply |
| R10 | Survives the crash it is measuring | Structurally protected zone |

**R1/R2/R5/R8 pull low and central. R3/R4 pull high and near glass.** These
cannot be satisfied by a single enclosure, which is the core of the design
problem.

---

## 3. Candidate locations considered

| Location | Rigidity | CoG proximity | Thermal | GPS/Cell | Retrofit ease | Verdict |
|---|---|---|---|---|---|---|
| Windscreen / dash top (dashcam style) | Poor — plastic, suction cup | Poor | **~100 °C** | Excellent | Excellent | **Rejected** |
| Behind glovebox | Poor — plastic substructure | Poor | Moderate | Poor | Good | Rejected |
| OBD-II port dongle | Poor — cantilevered on a plastic bracket | Poor | Moderate | Poor | Excellent | Rejected |
| Engine bay | Good | Poor | Severe + EMI + engine vibration | Poor | Poor | Rejected |
| Centre console / floor tunnel | Good — steel | Good | Good | Poor | Moderate | Viable |
| **Under front passenger seat, on the seat rail / floor pan** | **Excellent — bolted steel** | **Excellent** | **Good** | Poor | Moderate | **Selected** |

**Note on the dashboard option.** It is the easiest installation and the
obvious consumer choice, which is exactly why it is tempting. It fails on
three independent counts: mount compliance (§1.1), CoG distance (§1.2), and
thermal — measured dashboard surface temperatures in hot climates approach
**100 °C**, above commercial (70 °C) and industrial (85 °C) component
ratings, and far above the ~60 °C at which Li-ion cells degrade rapidly and
become a safety concern. For a device that must remain in a parked vehicle
through an Indian summer, this is disqualifying.

**Note on the OBD-II option.** Attractive because it is tool-free and
self-powered. Rejected because the OBD connector is mounted on a plastic
bracket under the dash and a dongle cantilevered from it is mechanically the
worst case for an IMU. It would also place us on the CAN bus, which the
project has deliberately avoided as an OEM-dependency.

---

## 4. Selected design: split unit

### 4.1 Main unit — under the front passenger seat

Bolted to the **seat rail mounting points or directly to the floor pan**.
Seat rails are fastened into structural steel, giving a rigid, well-defined
load path to the chassis.

Satisfies:
- **R1** rigid steel coupling — the IMU measures the vehicle, not a mount
- **R2** low and near the longitudinal centre, minimising `ω²r` / `αr` error
- **R5** cabin floor is far cooler than the dashboard; seat-level surfaces
  measure around 70 °C at worst versus ~100 °C on the dash, and the floor
  sits below that again, shaded by the seat
- **R8** concealed and not visible from outside the vehicle
- **R7** no impact on driver visibility whatsoever
- **R10** within the occupant survival cell, the most structurally protected
  volume of the vehicle

### 4.2 Antenna puck — windscreen base / dash edge

A small passive GNSS + cellular antenna module on a thin cable, adhered at
the base of the windscreen where the dashboard meets the glass.

Satisfies **R3** and **R4** without dragging the IMU into the thermal and
compliance problems of the dashboard. The puck contains no processor, no
battery, and no IMU, so dashboard temperature is a far weaker constraint for
it. This is standard practice in commercial telematics.

### 4.3 Power

Permanent-live plus ignition-sense taken from the fusebox via an
add-a-circuit fuse tap, **not** the cigarette lighter socket, which is
switched inconsistently across vehicles and is a common failure point. The
device needs to remain reachable when the ignition is off in order to report
a crash in a stationary vehicle.

### 4.4 Explicitly: no vibration damping

It is tempting to isolate the unit on rubber mounts. **Do not.** Damping
attenuates the very impulse the crash detector exists to measure. Engine and
road high-frequency noise is removed digitally, in software, where the filter
characteristics are known and identical across the fleet. Mechanical damping
would make every installation's frequency response slightly different, which
is unmanageable at fleet scale.

---

## 5. Installation calibration — mandatory

Because installation orientation varies between vehicles and between
installers, the device **must not assume** a fixed axis mapping. Every unit
runs a one-time calibration at commissioning:

**Step 1 — gravity reference (vehicle stationary, level ground).**
Average the accelerometer over several seconds. The resulting vector is
gravity in the *device* frame, which fixes the device's roll and pitch
relative to vertical.

**Step 2 — forward reference (short straight drive with gentle acceleration).**
The dominant horizontal acceleration component during straight-line
acceleration identifies the vehicle's forward axis, fixing the remaining yaw
degree of freedom.

**Step 3 — store the rotation matrix.**
Compute the 3×3 rotation `R` from device frame to vehicle frame. Persist it
per-device. Apply `R` to every accelerometer and gyroscope reading *before*
feature extraction or inference.

**Step 4 — periodic re-validation.**
Re-check the gravity vector during long stationary periods. A persistent
change indicates the unit has shifted or its mounting has loosened. This
condition should raise a maintenance flag and, until resolved, be treated
like a circuit-breaker demotion — a device whose orientation is unknown
cannot be trusted for ungated Path A dispatch.

**This step is what makes the training-pipeline axis conventions valid in the
field.** Without it, the gravity-normalisation and axis-convention work in
the crash detector applies only to the training data, not to deployed
devices.

---

## 6. Consequences for the ML pipeline

1. **Synthetic training data must be generated in the vehicle frame**
   (`acc_x` longitudinal, `acc_y` lateral, `acc_z` vertical), because
   calibration guarantees field data arrives in that frame. This is already
   specified in `SYNTHETIC_CRASH_DATA_GENERATION.md` §5.1.
2. **Rigid mounting narrows the pothole/crash overlap.** A compliant mount
   inflates road-input magnitude through resonance, pushing pothole strikes
   further into crash-magnitude territory. Rigid mounting keeps the classes
   as separable as the physics allows — it does not solve the problem, but it
   stops us making it worse.
3. **Mounting location must be recorded per device.** Fleet vehicles differ
   (hatchback vs. truck vs. ambulance), and crash signatures scale with
   vehicle mass and structure. Location and vehicle class belong in the
   device registration record as model context.
4. **Field data collection must use the production mounting.** Data gathered
   with a phone on a dashboard will not transfer to a floor-mounted unit.
   This is a prerequisite for the Indian-road data acquisition phase.

---

## 7. Why this is compatible with the go-to-market

Under-seat installation needs a trained installer and roughly 20–30 minutes
per vehicle, versus about 30 seconds for a stick-on dashboard device. For a
consumer product that would be a serious adoption barrier.

**For the fleet-first strategy it is a non-issue.** Fleets install in bulk at
a depot, already schedule vehicles for servicing, and already accept
professional fitment for existing telematics and tracking hardware. The
go-to-market choice therefore *unlocks* the technically correct mounting
decision rather than fighting it.

If a consumer SKU is ever introduced, it will need either a professional
fitment channel or an explicitly documented accuracy trade-off for a
self-install variant. That trade-off should be quantified, not assumed.

---

## 8. Open items

- [ ] Confirm seat-rail bolt patterns and clearances for the target vehicle
      classes in the initial pilot fleet
- [ ] Measure actual under-seat thermal profile in an Indian summer, parked
      in direct sun, over a full day
- [ ] Validate the calibration routine's yaw estimate against a known
      reference on a test vehicle
- [ ] Define the enclosure's ingress rating for floor-level mounting (dust
      and occasional water ingress from footwells are realistic)
- [ ] Quantify the accuracy delta between floor mounting and dashboard
      mounting once hardware exists, so any future consumer SKU is an
      informed trade-off
