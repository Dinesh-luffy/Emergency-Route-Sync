# -*- coding: utf-8 -*-
"""MSME 2026 deck for Emergency Route Sync - v2.
Deliberately varied layouts per slide, punchier copy, and a per-slide
TECH NOTE box defining the jargon used on that slide."""
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
import os

OUT = r"d:\Emergency route sync\EmergencyRouteSync_MSME2026.pptx"
FIG = r"d:\Emergency route sync\ieee_figures"

NAVY   = RGBColor(0x14, 0x23, 0x3B)
INK    = RGBColor(0x22, 0x2E, 0x43)
SLATE  = RGBColor(0x44, 0x53, 0x69)
GREY   = RGBColor(0x6B, 0x77, 0x8A)
RUST   = RGBColor(0xC2, 0x5B, 0x1E)
RUST_L = RGBColor(0xFB, 0xEE, 0xE4)
GREEN  = RGBColor(0x1B, 0x6B, 0x47)
GREEN_L= RGBColor(0xE9, 0xF3, 0xEE)
LIGHT  = RGBColor(0xF1, 0xF4, 0xF8)
LINE   = RGBColor(0xD5, 0xDD, 0xE7)
WHITE  = RGBColor(0xFF, 0xFF, 0xFF)
PALE   = RGBColor(0xBC, 0xC8, 0xD8)

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
M, W = 0.72, 13.333 - 1.44


def tx(s, x, y, w, h, text, size=13, color=SLATE, bold=False, align=PP_ALIGN.LEFT,
       italic=False, sp=1.12, anchor=MSO_ANCHOR.TOP, font="Calibri"):
    b = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    f = b.text_frame; f.word_wrap = True; f.vertical_anchor = anchor
    f.margin_left = f.margin_right = f.margin_top = f.margin_bottom = 0
    for i, ln in enumerate(text.split("\n")):
        p = f.paragraphs[0] if i == 0 else f.add_paragraph()
        p.alignment = align; p.line_spacing = sp
        r = p.add_run(); r.text = ln
        r.font.size = Pt(size); r.font.bold = bold; r.font.italic = italic
        r.font.color.rgb = color; r.font.name = font
    return b


def box(s, x, y, w, h, fill, line=None, shape=MSO_SHAPE.RECTANGLE):
    sh = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb = fill
    if line is None: sh.line.fill.background()
    else: sh.line.color.rgb = line; sh.line.width = Pt(0.9)
    sh.shadow.inherit = False
    if sh.has_text_frame: sh.text_frame.text = ""
    return sh


def slide():
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid(); s.background.fill.fore_color.rgb = WHITE
    return s


def head(s, crit, title, kicker=None):
    tx(s, M, 0.44, W, 0.26, crit.upper(), size=11.5, color=RUST, bold=True)
    tx(s, M, 0.76, W, 0.60, title, size=30, color=NAVY, bold=True)
    y = 1.44
    if kicker:
        tx(s, M, y, W * 0.82, 0.40, kicker, size=13.5, color=GREY, sp=1.18)
        y += 0.52
    return y


def technote(s, terms, x=None, y=6.16, w=None):
    """Small glossary box: list of (term, meaning)."""
    w = w or W
    x = M if x is None else x
    h = 0.30 + 0.315 * len(terms)
    box(s, x, y, w, h, RGBColor(0xFA, 0xFB, 0xFD), line=LINE)
    box(s, x, y, 0.045, h, RGBColor(0x9A, 0xA7, 0xB8))
    tx(s, x + 0.20, y + 0.11, 1.4, 0.22, "TECH NOTE", size=9, color=GREY, bold=True)
    yy = y + 0.11
    for term, mean in terms:
        tx(s, x + 1.55, yy, 1.55, 0.24, term, size=10.5, color=NAVY, bold=True)
        tx(s, x + 3.05, yy, w - 3.30, 0.24, mean, size=10.5, color=GREY)
        yy += 0.315


# ─────────────────────────────────────────────────────────── 1  TITLE
s = slide()
box(s, 0, 0, 13.333, 7.5, NAVY)
box(s, 0, 0, 0.20, 7.5, RUST)
tx(s, 1.20, 1.55, 11, 0.28, "MSME INNOVATIVE SCHEME 2026", size=12, color=RUST, bold=True)
tx(s, 1.20, 1.95, 11, 1.05, "Emergency Route Sync", size=54, color=WHITE, bold=True)
tx(s, 1.20, 3.05, 11, 0.45, "An emergency corridor that works on the network India already has.",
   size=20, color=RGBColor(0xD9, 0xE2, 0xEE))
box(s, 1.20, 3.78, 1.7, 0.04, RUST)
tx(s, 1.20, 4.10, 9.6, 0.95,
   "A driver declares an emergency, or a crash is detected. Either way the road ahead is told — verified, over 4G/5G.\n"
   "No V2X spectrum. No roadside units. No carmaker permission needed.",
   size=14, color=PALE, sp=1.30)
# three quick facts, uneven widths so it reads designed rather than generated
facts = [("Backend", "built and running"), ("Core IP", "identified, filing planned"), ("Stage", "prototype, pre-hardware")]
xx = 1.20
for lab, val in facts:
    tx(s, xx, 5.45, 3.1, 0.24, lab.upper(), size=10, color=RUST, bold=True)
    tx(s, xx, 5.72, 3.1, 0.28, val, size=13, color=WHITE)
    xx += 3.35
tx(s, 1.20, 6.62, 11, 0.30, "[Project Lead]   ·   [Institution]   ·   [Email / Phone]",
   size=11.5, color=RGBColor(0x8A, 0x99, 0xB0))

# ─────────────────────────── 2  CRITERION 1 — two emergencies
s = slide()
y = head(s, "Criterion 1 · Problem relevance & societal usefulness",
         "Two emergencies. The road answers neither.",
         "One is a father driving his wife to hospital. One is a car that has just been hit. Today nothing "
         "ahead of either of them moves.")
box(s, M, y, 3.50, 2.62, NAVY)
tx(s, M + 0.30, y + 0.28, 2.9, 0.85, "4,00,000+", size=40, color=WHITE, bold=True)
tx(s, M + 0.30, y + 1.18, 2.9, 0.80,
   "road accident cases reported in India in a single year (NCRB)", size=12, color=PALE, sp=1.20)
tx(s, M + 0.30, y + 1.98, 2.9, 0.55,
   "Survival is decided in the first hour — and the first hour is spent in traffic.",
   size=11, color=RUST, bold=True, sp=1.16)

rx = M + 3.84
rwid = W - 3.84
box(s, rx, y, rwid, 1.26, RUST_L)
box(s, rx, y, 0.05, 1.26, RUST)
tx(s, rx + 0.28, y + 0.15, rwid - 0.56, 0.28, "A driver declares an emergency", size=14, color=NAVY, bold=True)
tx(s, rx + 0.28, y + 0.49, rwid - 0.56, 0.68,
   "Nothing has crashed, so nothing triggers. He has no way to tell the cars ahead that this is real — and no "
   "reason for them to believe him if he could. Today’s answer is a green corridor arranged by hand, an officer "
   "at each junction. Fine for a scheduled organ transport. Useless at 9pm on a Tuesday.",
   size=11.8, color=INK, sp=1.16)
box(s, rx, y + 1.36, rwid, 1.26, LIGHT)
box(s, rx, y + 1.36, 0.05, 1.26, GREY)
tx(s, rx + 0.28, y + 1.51, rwid - 0.56, 0.28, "A car detects a crash", size=14, color=NAVY, bold=True)
tx(s, rx + 0.28, y + 1.85, rwid - 0.56, 0.68,
   "Phones and telematics boxes already do this, and place a call — that part is genuinely solved. But not one "
   "vehicle nearby is told, so the pile-up behind it happens anyway, and the ambulance sent to help enters the "
   "same jam that caused the delay.",
   size=11.8, color=SLATE, sp=1.16)
box(s, M, y + 2.82, W, 1.00, NAVY)
tx(s, M + 0.30, y + 2.98, W - 0.60, 0.30,
   "Neither path changes the road ahead. That is the only part we work on.", size=14, color=WHITE, bold=True)
tx(s, M + 0.30, y + 3.34, W - 0.60, 0.46,
   "V2X was meant to fix this. It needs licensed spectrum and roadside units India does not have — TRAI opened "
   "consultation only in 2026. We built for the network that already exists.", size=11.5, color=PALE, sp=1.16)
technote(s, [("V2X", "Vehicle-to-Everything. Direct radio between vehicles. Needs licensed spectrum and roadside hardware."),
             ("V2N", "Vehicle-to-Network. Vehicles talk via the mobile network instead. Works on today’s 4G/5G.")])

# ─────────────────────────── 3  CRITERION 2 — numbered pillars
s = slide()
y = head(s, "Criterion 2 · Innovation, novelty & IP potential",
         "Anyone can press a button. The hard part is believing them.",
         "V2X security assumes every sender carries a certificate from an authority. Retrofit civilian cars carry nothing. "
         "Deciding whether to trust them is the problem we solve.")
pills = [
    ("01", "SOS Trust-Confidence Scorer",
     "Device history, GPS heading toward a hospital, IMU-measured urgency. One auditable number: "
     "broadcast, arbitrate, or suppress.", RUST),
    ("02", "Arbitration & Aging Engine",
     "Borrowed from OS scheduling. Priority rises the longer a claim waits, so nothing is starved. "
     "The same mechanism punishes abuse.", RUST),
    ("03", "Crash evidence, not a crash alarm",
     "Impact sensing feeds the trust score instead of dialling out alone. A confirmed crash is what "
     "earns an uncertified car instant dispatch.", RUST),
    ("04", "Circuit Breaker",
     "A unit that keeps crying wolf is demoted from instant dispatch to the strict path. A change of "
     "evidence standard, not just priority.", GREY),
]
pw = (W - 0.90) / 4
for i, (num, t, b, acc) in enumerate(pills):
    x = M + i * (pw + 0.30)
    box(s, x, y, pw, 2.30, LIGHT)
    box(s, x, y, pw, 0.045, acc)
    tx(s, x + 0.24, y + 0.22, 0.8, 0.34, num, size=20, color=acc, bold=True)
    tx(s, x + 0.24, y + 0.64, pw - 0.46, 0.56, t, size=13, color=NAVY, bold=True)
    tx(s, x + 0.24, y + 1.22, pw - 0.46, 0.96, b, size=10.5, color=SLATE, sp=1.13)
# IP band, visually different from the pillars
box(s, M, y + 2.52, W, 1.26, NAVY)
tx(s, M + 0.30, y + 2.68, 2.6, 0.28, "IP POSITION", size=10.5, color=RUST, bold=True)
tx(s, M + 0.30, y + 3.00, W - 0.60, 0.68,
   "Prior art reviewed against emergency-preemption and claim-legitimacy patents. What looks distinct: verifying the "
   "trajectory continuously and revoking mid-corridor, scoring against multiple possible hospitals, a provable "
   "waiting-time bound, and a dual-range sensing chain that stays unsaturated through a real impact. "
   "The filing route and the data licensing behind it are set out at the end of this deck.",
   size=12, color=PALE, sp=1.18)
technote(s, [("MLFQ", "Multi-Level Feedback Queue. An OS scheduling idea that stops low-priority work waiting forever."),
             ("PKI", "Public Key Infrastructure. The certificate system V2X relies on to prove a sender is authorised."),
             ("Saturation", "When an impact exceeds a sensor's measuring limit, the reading flat-tops and the real force is lost.")],
         y=5.95)

# ─────────────────────────── 4  CRITERION 3 — built + the device
s = slide()
y = head(s, "Criterion 3 · Technical feasibility & implementation",
         "This part is already running.")
lw = 5.95
tx(s, M, y, lw, 0.28, "Built and under internal testing", size=15, color=GREEN, bold=True)
built = ["FastAPI backend, PostgreSQL/PostGIS, MQTT broker, Docker",
         "Trust-Confidence Scorer, fully deterministic and auditable",
         "Arbitration & Aging Engine, Circuit Breaker",
         "Hospital data seeded across 8 Indian cities",
         "Simulation agents, JWT and API-key auth on ingest",
         "React dashboard, live WebSocket feed"]
yy = y + 0.38
for it in built:
    box(s, M + 0.02, yy + 0.07, 0.10, 0.10, GREEN)
    tx(s, M + 0.30, yy, lw - 0.30, 0.28, it, size=12.2, color=SLATE)
    yy += 0.305
box(s, M, yy + 0.10, lw, 0.98, RUST_L)
box(s, M, yy + 0.10, 0.05, 0.98, RUST)
tx(s, M + 0.26, yy + 0.24, lw - 0.5, 0.72,
   "We didn’t just claim the fairness guarantee. We ran the production arbitration code: under constant "
   "top-priority load, the lowest-priority claim still got its corridor at 139.3 simulated minutes.",
   size=11.6, color=INK, sp=1.15)
arch = os.path.join(FIG, "Fig1_System_Architecture.png")
if os.path.exists(arch):
    s.shapes.add_picture(arch, Inches(M + lw + 0.40), Inches(y + 0.02), width=Inches(4.85))
tx(s, M + lw + 0.40, y + 2.38, W - lw - 0.40, 0.85,
   "Everything on the vehicle side is off-the-shelf: an ESP32-class controller, an IMU, a GPS module and a "
   "cellular modem. No custom silicon, no spectrum licence, no deal with a carmaker.",
   size=11.8, color=SLATE, sp=1.16)
# ---- the physical device, folded in from the mounting study ----
box(s, M, y + 3.34, W, 1.04, LIGHT)
box(s, M, y + 3.34, 0.05, 1.04, NAVY)
dev = [("Mounted under the passenger seat",
        "Bolted to steel, low and central, clear of a 100°C dashboard. A soft mount would blur the pothole-crash line."),
       ("LED bar plus spoken audio",
        "A driver has about two seconds to absorb a warning. The light is glanceable; the voice carries the detail."),
       ("₹3,290 – 5,740 at volume",
        "Estimated bill of materials, plus ₹55–190 a month running. Not yet quoted by a supplier.")]
dw = (W - 0.70) / 3
for i, (t, b_) in enumerate(dev):
    x = M + 0.30 + i * dw
    tx(s, x, y + 3.46, dw - 0.30, 0.26, t, size=11.8, color=NAVY, bold=True)
    tx(s, x, y + 3.74, dw - 0.30, 0.56, b_, size=10.4, color=SLATE, sp=1.13)
technote(s, [("MQTT", "Lightweight messaging protocol that keeps an always-on link between device and cloud."),
             ("PostGIS", "Map extension for PostgreSQL. Answers ‘who is within 800 m of here’ in one query."),
             ("BOM", "Bill of Materials. The parts list and what they cost — estimated here, not supplier-quoted.")], y=5.94)

# ─────────────────────────── 5  CRITERION 4 — flow layout
s = slide()
y = head(s, "Criterion 4 · Market, demand & import substitution",
         "Sell to one fleet. Get a working network the same day.",
         "The first buyer of a device-to-device safety product normally has nobody to talk to. Fleets solve that, "
         "because one signature equips every vehicle at once.")
steps = [("Fleet operator buys", "Ambulance, school transport or logistics. Every vehicle fitted together."),
         ("Network exists on day one", "Their vehicles alert each other immediately. Value from week one, not year two."),
         ("Density spills over", "Once fleets saturate a corridor, private cars have a reason to join.")]
sw = (W - 1.30) / 3
for i, (t, b) in enumerate(steps):
    x = M + i * (sw + 0.65)
    box(s, x, y, sw, 1.65, LIGHT)
    tx(s, x + 0.24, y + 0.22, sw - 0.48, 0.30, t, size=13.5, color=NAVY, bold=True)
    tx(s, x + 0.24, y + 0.62, sw - 0.48, 0.85, b, size=11.5, color=SLATE, sp=1.15)
    if i < 2:  # arrow between steps
        ar = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + sw + 0.16), Inches(y + 0.68), Inches(0.34), Inches(0.28))
        ar.fill.solid(); ar.fill.fore_color.rgb = RUST; ar.line.fill.background(); ar.shadow.inherit = False
box(s, M, y + 1.95, W * 0.545, 1.85, GREEN_L)
box(s, M, y + 1.95, 0.05, 1.85, GREEN)
tx(s, M + 0.28, y + 2.14, W * 0.545 - 0.56, 0.28, "Import substitution", size=14, color=GREEN, bold=True)
tx(s, M + 0.28, y + 2.50, W * 0.545 - 0.56, 0.95,
   "Fleet telematics hardware sold in India today is largely imported. This is designed and integrated here, "
   "from commodity parts, and it deliberately avoids imported V2X chipsets and foreign roadside standards.",
   size=12, color=SLATE, sp=1.16)
rx2 = M + W * 0.545 + 0.32
tx(s, rx2, y + 2.14, W - W * 0.545 - 0.32, 0.28, "We compete for money already committed", size=14, color=NAVY, bold=True)
tx(s, rx2, y + 2.50, W - W * 0.545 - 0.32, 1.28,
   "AIS-140 already compels most commercial vehicles to fit a tracking device with a panic button, eSIM and NavIC — "
   "₹3,500 to ₹12,000 per vehicle, by law. We are priced inside a budget fleets must spend anyway, offering a device "
   "that does considerably more. Replacing their unit outright needs ARAI/ICAT certification, so the pilot fits "
   "alongside it.", size=11.5, color=SLATE, sp=1.16)
technote(s, [("AIS-140", "Indian standard making a tracking device with panic button mandatory on most commercial vehicles."),
             ("NavIC", "India's own satellite navigation system. AIS-140 requires devices to support it."),
             ("ARAI / ICAT", "The government test agencies that certify automotive equipment as road-legal.")], y=6.05)

# ─────────────────────────── 6  CRITERION 5 — revenue rows with numbers
s = slide()
y = head(s, "Criterion 5 · Business model, scalability & viability",
         "One box. Three ways it earns.")
rows = [("Hardware", "₹3,290 – 5,740",
         "One-time margin on the retrofit unit at volume. A prototype build costs ₹5,350 – 9,910. Commodity "
         "parts, no custom silicon.", RUST),
        ("Platform subscription", "recurring",
         "Trust scoring, arbitration, the dispatcher dashboard and signed incident reports. Priced per vehicle "
         "per month.", GREEN),
        ("Bundled eSIM data", "₹55 – 190 / month",
         "Connectivity we carry and bill on. Also the reason the device never depends on a driver’s phone.", GREEN)]
bwid = W * 0.60
yy = y
for t, fig, b_, acc in rows:
    box(s, M, yy, bwid, 1.12, LIGHT)
    box(s, M, yy, 0.05, 1.12, acc)
    tx(s, M + 0.28, yy + 0.16, 3.4, 0.28, t, size=14, color=NAVY, bold=True)
    tx(s, M + 3.75, yy + 0.13, bwid - 4.05, 0.32, fig, size=15, color=acc, bold=True)
    tx(s, M + 0.28, yy + 0.56, bwid - 0.56, 0.48, b_, size=11.4, color=SLATE, sp=1.14)
    yy += 1.24
box(s, M, yy + 0.04, bwid, 0.52, GREEN_L)
box(s, M, yy + 0.04, 0.05, 0.52, GREEN)
tx(s, M + 0.28, yy + 0.18, bwid - 0.56, 0.26,
   "For context: AIS-140 already obliges fleets to fit a ₹3,500 – 12,000 tracker by law.",
   size=11.3, color=SLATE, bold=True)
rx3 = M + bwid + 0.36
rw3 = W - bwid - 0.36
tx(s, rx3, y + 0.02, rw3, 0.28, "Scales without redesign", size=14, color=NAVY, bold=True)
tx(s, rx3, y + 0.38, rw3, 1.10,
   "Same box in an ambulance, a truck or a hatchback. The cloud scales sideways as devices multiply, and the "
   "alert radius shrinks automatically in dense traffic so drivers aren’t spammed.", size=12, color=SLATE, sp=1.18)
tx(s, rx3, y + 1.66, rw3, 0.28, "Why the economics work", size=14, color=NAVY, bold=True)
tx(s, rx3, y + 2.02, rw3, 1.15,
   "Two of the three streams recur every month, so a fitted vehicle keeps earning. And selling to fleets means "
   "one relationship equips hundreds of vehicles instead of chasing hundreds of buyers.",
   size=12, color=SLATE, sp=1.18)
tx(s, rx3, y + 3.30, rw3, 0.60,
   "Hardware figures are estimated from a costed parts list, not yet quoted by a supplier.",
   size=10.8, color=GREY, italic=True, sp=1.16)
technote(s, [("SaaS", "Software as a Service. Customers pay a recurring fee for cloud access rather than buying software once."),
             ("eSIM", "Embedded SIM. Connectivity soldered into the device, activated remotely, billed by us.")])

# ─────────────────────────── 7  CRITERION 6 — three impact bands
s = slide()
y = head(s, "Criterion 6 · Social, economic & environmental impact",
         "Impact without pouring a single kilometre of concrete.")
bands = [("Social", GREEN, GREEN_L,
          "Emergency priority stops being a privilege of official vehicles. The trust layer is what keeps that "
          "from being abused. Privacy is structural: we process movement and location only. No heart rate, no "
          "health data, so DPDP health obligations never attach."),
         ("Economic", RUST, RUST_L,
          "Shorter emergency transit. Fewer disputed liability claims, because the crash record is signed and "
          "tamper-evident. One device instead of two for fleets already buying telematics."),
         ("Environmental", GREY, LIGHT,
          "No roadside units to manufacture, power or maintain, and no new telecom build. Clearing incidents "
          "faster also cuts stop-start idling around them, though we have not measured that in the field yet "
          "and do not claim a figure.")]
yy = y
for t, acc, fl, b in bands:
    box(s, M, yy, W, 1.24, fl)
    box(s, M, yy, 0.05, 1.24, acc)
    tx(s, M + 0.28, yy + 0.20, 2.1, 0.30, t, size=15, color=acc, bold=True)
    tx(s, M + 2.55, yy + 0.20, W - 2.85, 0.90, b, size=12, color=SLATE, sp=1.18)
    yy += 1.38
technote(s, [("IMU", "Inertial Measurement Unit. The accelerometer and gyroscope that sense impact and motion."),
             ("DPDP Act", "India's data protection law (2023). Health data carries extra duties, so we collect none.")])

# ─────────────────────────── 8  CRITERION 7 — timeline
s = slide()
y = head(s, "Criterion 7 · Team, readiness & implementation plan",
         "The software is done. Next is silicon and a real road.")
# timeline rail
rail_y = y + 1.02
box(s, M + 0.25, rail_y, W - 0.5, 0.035, LINE)
phases = [("DONE", "Phases 1–6", "Cloud backend, trust scoring,\narbitration, auth, dashboard", GREEN),
          ("NOW", "Model validation", "Leakage-safe re-evaluation,\nIEEE INDICON 2026 paper", RUST),
          ("NEXT", "Hardware prototype", "Build the ruggedised unit,\nbench and road testing", NAVY),
          ("THEN", "Fleet pilot", "One operator, real Indian road\ndata, model refinement", GREY)]
pw2 = (W - 0.5) / 4
for i, (badge, t, b, acc) in enumerate(phases):
    cx = M + 0.25 + pw2 * i + pw2 / 2
    dot = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(cx - 0.105), Inches(rail_y - 0.085), Inches(0.21), Inches(0.21))
    dot.fill.solid(); dot.fill.fore_color.rgb = acc; dot.line.color.rgb = WHITE; dot.line.width = Pt(2)
    dot.shadow.inherit = False
    tx(s, cx - pw2 / 2 + 0.10, y + 0.32, pw2 - 0.20, 0.24, badge, size=10, color=acc, bold=True)
    tx(s, cx - pw2 / 2 + 0.10, y + 0.58, pw2 - 0.20, 0.28, t, size=13.5, color=NAVY, bold=True)
    tx(s, cx - pw2 / 2 + 0.10, rail_y + 0.30, pw2 - 0.20, 0.80, b, size=11.3, color=SLATE, sp=1.16)
# team + credibility
box(s, M, y + 2.42, W * 0.40, 1.55, LIGHT)
tx(s, M + 0.26, y + 2.60, W * 0.40 - 0.5, 0.26, "Team", size=13.5, color=NAVY, bold=True)
tx(s, M + 0.26, y + 2.94, W * 0.40 - 0.5, 0.95,
   "[Name] — backend & systems\n[Name] — machine learning\n[Name] — hardware / embedded\nMentor: [Name], [Institution]",
   size=12, color=SLATE, sp=1.22)
box(s, M + W * 0.40 + 0.30, y + 2.42, W * 0.60 - 0.30, 1.55, GREEN_L)
box(s, M + W * 0.40 + 0.30, y + 2.42, 0.05, 1.55, GREEN)
tx(s, M + W * 0.40 + 0.56, y + 2.60, W * 0.60 - 0.82, 0.26, "What we've already shown we can do", size=13.5, color=GREEN, bold=True)
tx(s, M + W * 0.40 + 0.56, y + 2.94, W * 0.60 - 0.82, 1.00,
   "Shipped a working distributed system: geospatial backend, message broker, auth, arbitration, dashboard. "
   "Proved the fairness guarantee by running the real code. And caught four flaws in our own evaluation method "
   "before publishing any number.", size=12, color=SLATE, sp=1.18)
box(s, M, y + 4.08, W, 0.55, LIGHT)
box(s, M, y + 4.08, 0.05, 0.55, GREY)
tx(s, M + 0.28, y + 4.24, W - 0.56, 0.26,
   "Not started, and we say so: no hardware component bought yet  ·  Indian road data collection  ·  "
   "fleet pilot  ·  WPC certification for the short-range tier.", size=11.5, color=SLATE)
technote(s, [("Edge inference", "Running the AI model on the device itself. 10–50 ms, and it still works with no signal.")], y=6.18)

# ─────────────────────────── 9  DEFENSIBILITY — patent + data
s = slide()
y = head(s, "Defensibility", "What we will own that a competitor cannot copy.",
         "Neither of these needs a single piece of hardware to exist. Both can be secured before the first "
         "unit is built.")
bw = (W - 0.36) / 2
# ---- patent
box(s, M, y, bw, 2.78, LIGHT)
box(s, M, y, bw, 0.05, RUST)
tx(s, M + 0.28, y + 0.22, bw - 0.56, 0.28, "The patent position", size=14.5, color=NAVY, bold=True)
claims = ["Continuous trajectory verification, with the corridor revoked mid-journey if the claim stops holding.",
          "Scoring a claim against several candidate hospitals, not one destination the driver declares.",
          "A provable bound on how long any claim can be made to wait.",
          "A dual-range sensing chain that stays unsaturated through a real impact."]
yy = y + 0.62
for c in claims:
    box(s, M + 0.30, yy + 0.08, 0.09, 0.09, RUST)
    tx(s, M + 0.52, yy, bw - 0.85, 0.44, c, size=11, color=SLATE, sp=1.14)
    yy += 0.47
tx(s, M + 0.28, y + 2.42, bw - 0.56, 0.30,
   "Prior art reviewed against emergency-preemption and claim-legitimacy patents. A formal search is still "
   "pending, and we say so.", size=10.5, color=GREY, italic=True, sp=1.14)
# ---- data
rx5 = M + bw + 0.36
box(s, rx5, y, bw, 2.78, NAVY)
tx(s, rx5 + 0.28, y + 0.22, bw - 0.56, 0.28, "The data position", size=14.5, color=WHITE, bold=True)
dpts = ["The public crash datasets that exist are research-licence only. We deliberately do not train the "
        "shipping model on them.",
        "We generate Indian road-hazard data from physics into the band no public dataset covers.",
        "Provenance is recorded per file, so the commercial licence stays clean."]
yy = y + 0.62
for c in dpts:
    box(s, rx5 + 0.30, yy + 0.08, 0.09, 0.09, RUST)
    tx(s, rx5 + 0.52, yy, bw - 0.85, 0.48, c, size=11, color=PALE, sp=1.14)
    yy += 0.55
box(s, rx5 + 0.28, y + 2.26, bw - 0.56, 0.36, RUST)
tx(s, rx5 + 0.44, y + 2.34, bw - 0.80, 0.26,
   "0.62g is the hardest of 653 public events. Real crashes start at 15g.",
   size=10.5, color=WHITE, bold=True)
# ---- filing route
box(s, M, y + 2.98, W, 0.92, GREEN_L)
box(s, M, y + 2.98, 0.05, 0.92, GREEN)
tx(s, M + 0.28, y + 3.13, 2.4, 0.26, "FILING ROUTE", size=10, color=GREEN, bold=True)
tx(s, M + 2.90, y + 3.13, W - 3.20, 0.62,
   "DPIIT startup recognition gives an 80% rebate on patent fees and fast-track examination. The SIPP "
   "facilitator-fee scheme lapsed on 31 March 2026 with no successor announced, so we budget agent fees "
   "commercially rather than assume reimbursement.", size=11.5, color=SLATE, sp=1.16)
technote(s, [("Provisional application", "An early, cheaper filing that locks in a date and gives 12 months to complete the full specification."),
             ("DPIIT", "The department that grants startup recognition, which unlocks the patent fee rebate and faster examination.")],
         y=6.02)

# ─────────────────────────── 10  CLOSE
s = slide()
box(s, 0, 0, 13.333, 7.5, NAVY)
box(s, 0, 0, 0.20, 7.5, RUST)
tx(s, 1.20, 1.75, 11, 0.28, "IN CLOSING", size=12, color=RUST, bold=True)
tx(s, 1.20, 2.15, 11.2, 1.15, "Built for the roads and the network\nwe have right now.",
   size=34, color=WHITE, bold=True, sp=1.18)
box(s, 1.20, 3.66, 1.7, 0.04, RUST)
pts = [("A real problem", "Emergency access in Indian traffic, for citizens as well as ambulances."),
       ("Defensible IP", "Trusting a sender who holds no certificate. Fairness with a provable bound."),
       ("Proof where it counts", "A backend that runs, and a guarantee verified by executing the code."),
       ("A business, not a demo", "Fleet-first, with recurring hardware, platform and connectivity revenue.")]
yy = 4.02
for t, b in pts:
    box(s, 1.20, yy + 0.07, 0.07, 0.26, RUST)
    tx(s, 1.44, yy, 3.9, 0.28, t, size=13.5, color=WHITE, bold=True)
    tx(s, 5.55, yy + 0.015, 6.6, 0.30, b, size=12.3, color=PALE)
    yy += 0.58
tx(s, 1.20, 6.66, 11, 0.30, "Thank you.    [Project Lead]  ·  [Email / Phone]",
   size=13, color=RUST, bold=True)

prs.save(OUT)
print("Saved:", OUT)
