# -*- coding: utf-8 -*-
"""Fill the official MSME Idea Hackathon 6.0 template with Emergency Route Sync
content. Keeps the template's chrome (banner, orange rule, title bars, Calibri)
and only replaces the body content areas."""
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

SRC = r"d:\Emergency route sync\MSME Idea Hackathon 6.0-PPT Template.pptx"
OUT = r"d:\Emergency route sync\EmergencyRouteSync_MSME_IdeaHackathon6.pptx"

ACCENT = RGBColor(0xE6, 0x7E, 0x22)   # template's own orange
INK    = RGBColor(0x1E, 0x29, 0x39)
BODY   = RGBColor(0x39, 0x45, 0x56)
MUTED  = RGBColor(0x6B, 0x77, 0x88)

prs = Presentation(SRC)


def body_box(slide, marker):
    """Find the template's content textbox by a word in its placeholder text."""
    for sh in slide.shapes:
        if sh.has_text_frame and marker.lower() in sh.text_frame.text.lower():
            return sh
    return None


def fill(tf, blocks, head_pt=17, bullet_pt=13.5, sub_pt=12):
    """blocks = list of (heading, [bullet, ...]) ; a bullet starting with '>' is a sub-bullet."""
    tf.word_wrap = True
    tf.clear()
    first = True
    for heading, bullets in blocks:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.line_spacing = 1.15
        p.space_before = Pt(0 if p is tf.paragraphs[0] else 11)
        p.space_after = Pt(3)
        r = p.add_run(); r.text = heading
        r.font.size = Pt(head_pt); r.font.bold = True
        r.font.color.rgb = ACCENT; r.font.name = "Calibri"
        for b in bullets:
            q = tf.add_paragraph()
            q.line_spacing = 1.13
            q.space_after = Pt(2)
            sub = b.startswith(">")
            text = b[1:].strip() if sub else b
            q.level = 1 if sub else 0
            rr = q.add_run()
            rr.text = ("\u2013  " if sub else "\u2022  ") + text
            rr.font.size = Pt(sub_pt if sub else bullet_pt)
            rr.font.color.rgb = MUTED if sub else BODY
            rr.font.name = "Calibri"


def set_line(shape, lines, size=20, bold=True, color=INK):
    tf = shape.text_frame
    tf.word_wrap = True
    tf.clear()
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.line_spacing = 1.2
        r = p.add_run(); r.text = ln
        r.font.size = Pt(size); r.font.bold = bold
        r.font.color.rgb = color; r.font.name = "Calibri"


# ─────────────────────────────────── 1  TITLE
s = prs.slides[0]
t = body_box(s, "TITLE SLIDE")
t.width = Inches(11.0)
set_line(t, ["An AI-verified emergency corridor that lets any vehicle in genuine distress "
             "clear the road ahead \u2014 over the 4G/5G network India already has."],
         size=19, bold=True, color=INK)
th = body_box(s, "Theme:")
th.width = Inches(6.4)
set_line(th, ["Theme: [select from the hackathon theme list]"], size=18, color=ACCENT)
nm = body_box(s, "Name:")
set_line(nm, ["Name: [Project Lead]", "Designation: [Designation]",
              "Organization: [Institution]", "Location: [City, State]"], size=17, color=INK)

# ─────────────────────────────────── 2  PROBLEM
fill(body_box(prs.slides[1], "Problem Statement").text_frame, [
 ("Problem Statement", [
   "A vehicle in a genuine medical emergency has no way to make the road ahead respond \u2014 "
   "and no way to be believed if it asks.",
   "Detecting an emergency is already solved. Acting on it is not. India reported over "
   "4,00,000 road accident cases in a single year (NCRB), and survival is decided in the first hour."]),
 ("Customer Pain Points", [
   "Ambulances lose critical minutes in congestion; green corridors are arranged by hand, "
   "an officer at each junction \u2014 workable for a scheduled organ transport, useless at 9pm on a Tuesday.",
   "A civilian driving a patient to hospital cannot signal genuine urgency, and no driver "
   "ahead has any reason to believe an unverified claim.",
   "After a crash, no nearby vehicle is warned, so the pile-up behind it happens anyway and "
   "the responding ambulance enters the same jam.",
   "Fleets already pay for a legally mandated tracker that does none of this."]),
 ("Existing Alternatives", [
   "Manual green corridors \u2014 human-coordinated, cannot be requested on demand.",
   "eCall / OnStar / phone crash detection \u2014 ends at a phone call to a call centre; the road is unchanged.",
   "AIS-140 VLTD \u2014 location tracking and a panic button only, with no road-side response.",
   "V2X \u2014 needs licensed spectrum and roadside units India does not have; TRAI opened "
   "consultation only in 2026."])])

# ─────────────────────────────────── 3  CUSTOMER SEGMENTS
fill(body_box(prs.slides[2], "Target Customers").text_frame, [
 ("Target Customers", [
   "Primary: commercial fleet operators \u2014 ambulance and EMS services, school transport, "
   "inter-city logistics.",
   "Secondary: state transport corporations and municipal emergency services.",
   "Later stage: private vehicle owners, once corridor density makes the alert useful to them."]),
 ("Early Adopters", [
   "Ambulance and EMS operators, whose core service quality is transit time.",
   "Logistics fleets already procuring AIS-140 hardware, where we compete for committed budget "
   "rather than new budget."]),
 ("Customer Profile", [
   "Operators running roughly 50\u2013500 commercial vehicles from a central depot.",
   "Already legally obliged to fit a tracking device costing \u20b93,500\u201312,000 per vehicle.",
   "Carry measurable liability exposure from disputed accident claims, and already accept "
   "professional fitment of telematics hardware.",
   "Fleet-first also solves the cold-start problem: one signature equips every vehicle at once, "
   "so a working network exists on day one."])])

# ─────────────────────────────────── 4  USP
fill(body_box(prs.slides[3], "Value Proposition").text_frame, [
 ("Value Proposition", [
   "We do not detect emergencies \u2014 we make the road respond to them, and we decide who to believe."]),
 ("Key Benefits", [
   "Shorter emergency transit, for official vehicles and ordinary citizens alike.",
   "Vehicles near an incident are warned, reducing secondary collisions.",
   "A signed, tamper-evident crash record that settles disputed liability claims.",
   "One device where a fleet currently buys a tracker and a dashcam separately."]),
 ("Differentiators", [
   "Trust scoring for senders who hold no certificate \u2014 the problem V2X security "
   "explicitly assumes away.",
   "Arbitration with a provable waiting-time bound, verified by executing the production code.",
   "Runs on today's 4G/5G: no licensed spectrum, no roadside units, no carmaker dependency.",
   "Privacy is structural \u2014 movement and location only, no biometric or health data, so "
   "DPDP health obligations never attach."]),
 ("Tagline", [
   "An emergency corridor that works on the network India already has."])])

# ─────────────────────────────────── 5  COMPETITIVE ADVANTAGE
s5 = prs.slides[4]
intro = body_box(s5, "advantageous")
set_line(intro, ["How Emergency Route Sync compares with what a fleet or a driver can buy today."],
         size=14, bold=False, color=BODY)
tbl = None
for sh in s5.shapes:
    if sh.has_table:
        tbl = sh.table
rows = [
 ("Emergency claim from an uncertified civilian",
  "Trust-scored, arbitrated, and revocable mid-corridor",
  "Unsupported \u2014 V2X assumes certificates; eCall needs a crash"),
 ("What happens after detection",
  "Road ahead is cleared; nearby vehicles are warned",
  "A phone call to a call centre; the road is unchanged"),
 ("Infrastructure required",
  "Existing 4G/5G cellular only",
  "V2X needs licensed spectrum and roadside units"),
 ("Fairness and abuse under competing claims",
  "Aging guarantees service; circuit breaker raises the evidence standard",
  "Undefined, or simple first-come ordering"),
 ("Evidence for a disputed liability claim",
  "Signed, tamper-evident incident record (ECDSA-P256)",
  "Unsigned dashcam video, disputable in a claim"),
 ("Deployment dependency",
  "Retrofit to any vehicle; no OEM or CAN-bus access needed",
  "OEM-embedded, or dependent on carmaker integration"),
]
import copy
_tbl_el = tbl._tbl
while len(tbl.rows) < len(rows) + 1:
    _tbl_el.append(copy.deepcopy(_tbl_el.tr_lst[-1]))
for i, (a, b, c) in enumerate(rows, start=1):
    for j, val in enumerate((a, b, c)):
        cell = tbl.cell(i, j)
        cell.text_frame.clear()
        p = cell.text_frame.paragraphs[0]
        p.line_spacing = 1.1
        r = p.add_run(); r.text = val
        r.font.size = Pt(11.5); r.font.name = "Calibri"
        r.font.color.rgb = INK if j == 1 else BODY
        r.font.bold = (j == 1)
for j in range(3):
    hc = tbl.cell(0, j)
    for p in hc.text_frame.paragraphs:
        for r in p.runs:
            r.font.size = Pt(12.5); r.font.bold = True; r.font.name = "Calibri"

# ─────────────────────────────────── 6  SOLUTION
fill(body_box(prs.slides[5], "Product Overview").text_frame, [
 ("Product Overview", [
   "A retrofit in-vehicle unit paired with a cloud decision layer. The device senses and "
   "declares; the cloud decides whether to believe it, who else needs to know, and who goes first."]),
 ("Core Features", [
   "SOS Trust-Confidence Scorer \u2014 device history, heading toward a hospital and measured "
   "kinematic urgency resolved into one auditable number.",
   "Arbitration & Aging Engine \u2014 MLFQ-derived; priority rises with waiting, so no claim is starved.",
   "Circuit Breaker \u2014 a repeatedly false device is demoted to a stricter evidence standard.",
   "Edge crash detection feeding the trust score as evidence, not dialling out on its own.",
   "Geospatial corridor dispatch, plus LED and spoken-audio alerts in the receiving vehicle."]),
 ("Problem\u2013Solution Fit", [
   "Cannot be believed \u2192 trust scoring for uncertified senders.",
   "Corridors arranged by hand \u2192 automated dispatch with a provable fairness bound.",
   "Nobody near a crash is told \u2192 geofenced broadcast over persistent MQTT.",
   "Abuse risk from opening priority to civilians \u2192 aging and circuit breaker."]),
 ("Technology Stack", [
   "Cloud — FastAPI, PostgreSQL/PostGIS, MQTT (EMQX), Docker, React dashboard, hosted in-region for AIS-140 compliance.",
   "Edge — ESP32-S3, int8 TFLite Micro, dual-range IMU (±16 g / ±200 g), NavIC GNSS, LTE Cat-1 with eSIM."])],
     head_pt=16, bullet_pt=12.5, sub_pt=11.5)
sdg = body_box(prs.slides[5], "SDG:")
sdg.width = Inches(11.5)
sdg.top = Inches(6.52)
set_line(sdg, ["SDG: 3 (target 3.6, road traffic deaths)  ·  11 (target 11.2)  ·  9        TRL: 4 — validated in a lab / simulation environment"], size=14, color=INK)

# ─────────────────────────────────── 7  CHANNELS
fill(body_box(prs.slides[6], "Customer Acquisition").text_frame, [
 ("Customer Acquisition", [
   "Fleet-first direct sales. One operator signature equips an entire fleet, so the network "
   "has participants from week one instead of year two.",
   "Entry wedge: fleets facing AIS-140 renewal, where our device competes for spend they are "
   "already legally committed to.",
   "Pilot with a single ambulance or logistics operator, instrumented to produce the Indian "
   "road data the models still need."]),
 ("Distribution Channels", [
   "Direct enterprise sales to fleet operators and EMS providers.",
   "The existing AIS-140 fitment and installer network, which already performs professional "
   "in-vehicle installation.",
   "State transport department and smart-city tenders \u2014 kept open by hosting on a "
   "MeitY-empanelled cloud in an Indian region.",
   "Later: aftermarket retail and OEM partnerships, once corridor density justifies a "
   "consumer variant."])])

# ─────────────────────────────────── 8  REVENUE STREAMS
fill(body_box(prs.slides[7], "Pricing Model").text_frame, [
 ("Pricing Model", [
   "Hardware sold once, platform and connectivity billed per vehicle per month."]),
 ("Revenue Sources", [
   "Hardware margin \u2014 estimated bill of materials \u20b93,290\u20135,740 per unit at volume "
   "(\u20b95,350\u20139,910 for prototypes).",
   "Platform subscription \u2014 trust scoring, arbitration, dispatcher dashboard and signed "
   "incident reports.",
   "Bundled eSIM data \u2014 carried and billed on, which is also why the device never depends "
   "on a driver's phone."]),
 ("Monetization Strategy", [
   "Two of the three streams recur monthly, so a fitted vehicle keeps earning after the sale.",
   "AIS-140 already obliges fleets to fit a \u20b93,500\u201312,000 tracker by law, so we compete "
   "for committed budget with a device that does considerably more.",
   "Selling to fleets means one relationship equips hundreds of vehicles instead of chasing "
   "hundreds of individual buyers.",
   ">Replacing a fleet's compliant unit outright requires ARAI/ICAT certification, so the pilot "
   "deliberately fits alongside it."])])

# ─────────────────────────────────── 9  COST STRUCTURE
fill(body_box(prs.slides[8], "Fixed Costs").text_frame, [
 ("Fixed Costs (one-time, pre-production)", [
   "PCB design and 2\u20133 prototype iterations \u2014 \u20b940,000\u20131,00,000.",
   "Enclosure design and tooling \u2014 \u20b925,000\u20133,00,000.",
   "WPC/ETA certification for the short-range tier \u2014 \u20b950,000\u20131,50,000.",
   "Automotive EMC and vibration pre-compliance testing \u2014 \u20b975,000\u20132,00,000.",
   "Patent filing \u2014 reduced by the 80% DPIIT startup rebate on official fees."]),
 ("Variable Costs (per unit)", [
   "Bill of materials \u2014 \u20b93,290\u20135,740 at volume; \u20b95,350\u20139,910 at prototype quantities.",
   "Professional installation and commissioning calibration, roughly 20\u201330 minutes per vehicle.",
   ">Largest BOM line items are the LTE modem and the high-g accelerometer, not the processor."]),
 ("Operational Expenses (recurring)", [
   "eSIM data on an IoT tariff \u2014 \u20b940\u2013150 per device per month.",
   "Cloud infrastructure \u2014 a fixed base of roughly \u20b96,000 per month at pilot scale, "
   "amortising to \u20b915\u201340 per device as the fleet grows.",
   "Support, monitoring and model retraining."])])

# ─────────────────────────────────── 10  KEY METRICS
fill(body_box(prs.slides[9], "Business KPIs").text_frame, [
 ("Business KPIs", [
   "Vehicles fitted and fleets signed.",
   "Corridor requests served per month, and share granted, arbitrated or suppressed.",
   "Devices demoted by the circuit breaker \u2014 a direct measure of abuse and of sensor health."]),
 ("Customer Metrics", [
   "Median time from SOS to corridor grant.",
   "False-positive rate per 1,000 km driven \u2014 the metric that decides whether drivers keep "
   "trusting the alert.",
   "Emergency transit time against the operator's own pre-deployment baseline.",
   "Fleet renewal rate at the end of the first subscription year."]),
 ("Financial Metrics", [
   "Bill of materials per unit and gross margin per unit.",
   "Monthly recurring revenue per fitted vehicle.",
   "Customer acquisition cost per fleet, compared against vehicles acquired per signature."]),
 ("Validation Metrics (pre-revenue)", [
   "Crash-detector precision and recall on held-out Indian road data. We do not quote a figure "
   "yet: four flaws were found in our own evaluation method and the re-evaluation is in progress."])])

# ─────────────────────────────────── 11  UNFAIR ADVANTAGE
fill(body_box(prs.slides[10], "Competitive Moat").text_frame, [
 ("Competitive Moat", [
   "Patent position under preparation on four candidate claims: continuous trajectory "
   "verification with mid-corridor revocation; scoring a claim against several candidate "
   "hospitals; a provable waiting-time bound; and a dual-range sensing chain that stays "
   "unsaturated through a real impact.",
   ">Prior art has been reviewed against emergency-preemption and claim-legitimacy patents; "
   "a formal search is still pending."]),
 ("Unique Strategic Assets", [
   "A proprietary Indian road-hazard dataset covering the 0.62 g\u201315 g band that no public "
   "dataset contains \u2014 generated under a licence that permits commercial use.",
   "A working arbitration engine whose fairness guarantee was proved by execution, not asserted: "
   "under constant top-priority load the lowest-priority claim was still served at 139.3 simulated minutes.",
   "Per-install calibration that makes a single trained model valid across a mixed fleet, "
   "rather than only on the test vehicle."]),
 ("Long-Term Defensibility", [
   "Network effects \u2014 each additional fitted vehicle makes every corridor more effective, "
   "and fleet density compounds within a city.",
   "A data flywheel: every pilot vehicle returns labelled Indian road data that competitors "
   "cannot buy.",
   "Regulatory positioning \u2014 in-region hosting and MeitY-empanelled infrastructure keep "
   "government fleet tenders open."])])

# ─────────────────────────────────── 12  THANK YOU
s12 = prs.slides[11]
ty = body_box(s12, "THANKYOU")
set_line(ty, ["Thank you", "[Project Lead]  \u00b7  [Email]  \u00b7  [Phone]"], size=30, color=INK)
ty.text_frame.paragraphs[0].runs[0].font.size = Pt(40)
ty.text_frame.paragraphs[0].runs[0].font.color.rgb = ACCENT
ty.text_frame.paragraphs[1].runs[0].font.size = Pt(16)
ty.text_frame.paragraphs[1].runs[0].font.bold = False
ty.text_frame.paragraphs[1].runs[0].font.color.rgb = MUTED

prs.save(OUT)
print("Saved:", OUT)
