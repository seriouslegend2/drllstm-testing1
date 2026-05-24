"""Allocation-focused presentation builder.

Narrative: "Did all the tasks pile up on one node?"
Old deck (static, no churn): 69% -> 23% top-node.
New work (harder churn regime): 43% -> 30.5% top-node + principled ablation.

Output: docs/DRL_LSTM_Fog_Allocation.pptx
Run:    python build_ppt_allocation.py
"""

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
import os

# ---------- palette ----------
NAVY = RGBColor(0x0B, 0x2E, 0x4F)
TEAL = RGBColor(0x1E, 0x88, 0x8E)
CORAL = RGBColor(0xE5, 0x6B, 0x6F)
GREY = RGBColor(0x55, 0x55, 0x55)
LIGHT = RGBColor(0xF2, 0xF4, 0xF7)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GREEN = RGBColor(0x2E, 0x7D, 0x32)
AMBER = RGBColor(0xE6, 0x8A, 0x00)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
SW, SH = prs.slide_width, prs.slide_height
TOTAL = 14  # filled in after slides are built

PLOTS = "runs/recovery_v3/plots"


# ==================================================================
# Helpers
# ==================================================================
def _blank():
    return prs.slides.add_slide(prs.slide_layouts[6])


def band(slide, y, h, color):
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, y, SW, h)
    shp.fill.solid()
    shp.fill.fore_color.rgb = color
    shp.line.fill.background()
    return shp


def textbox(
    slide,
    x,
    y,
    w,
    h,
    text,
    *,
    size=18,
    bold=False,
    color=NAVY,
    align=PP_ALIGN.LEFT,
    font="Calibri",
):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = font
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color
    return tb


def header(slide, title, subtitle=None, idx=None):
    band(slide, 0, Inches(0.9), NAVY)
    textbox(
        slide,
        Inches(0.45),
        Inches(0.15),
        Inches(11),
        Inches(0.55),
        title,
        size=26,
        bold=True,
        color=WHITE,
    )
    if subtitle:
        textbox(
            slide,
            Inches(0.45),
            Inches(0.58),
            Inches(11),
            Inches(0.32),
            subtitle,
            size=13,
            color=LIGHT,
        )
    if idx is not None:
        textbox(
            slide,
            Inches(12.2),
            Inches(0.33),
            Inches(1),
            Inches(0.4),
            f"{idx} / {TOTAL}",
            size=11,
            color=LIGHT,
            align=PP_ALIGN.RIGHT,
        )


def footer(slide):
    band(slide, Inches(7.15), Inches(0.35), LIGHT)
    textbox(
        slide,
        Inches(0.45),
        Inches(7.20),
        Inches(12),
        Inches(0.25),
        "E. S. S. Kaushal  ·  IIIT Sri City  ·  Supervisor: Dr. Sreeja S.R.",
        size=10,
        color=GREY,
    )


def bullets(slide, x, y, w, h, items, *, size=16, color=NAVY):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    for i, txt in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        r = p.add_run()
        r.text = "•  " + txt
        r.font.name = "Calibri"
        r.font.size = Pt(size)
        r.font.color.rgb = color
        p.space_after = Pt(6)


def table(
    slide,
    x,
    y,
    w,
    h,
    data,
    *,
    header_color=TEAL,
    col_widths=None,
    font_size=13,
    header_size=14,
    highlight_row=None,
):
    rows, cols = len(data), len(data[0])
    tbl = slide.shapes.add_table(rows, cols, x, y, w, h).table
    if col_widths:
        for i, cw in enumerate(col_widths):
            tbl.columns[i].width = Inches(cw)
    for r in range(rows):
        for c in range(cols):
            cell = tbl.cell(r, c)
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.margin_top = cell.margin_bottom = Inches(0.04)
            tf = cell.text_frame
            tf.word_wrap = True
            tf.text = ""
            p = tf.paragraphs[0]
            run = p.add_run()
            text = str(data[r][c])
            is_bold = text.startswith("**") and text.endswith("**")
            if is_bold:
                text = text[2:-2]
            run.text = text
            run.font.name = "Calibri"
            if r == 0:
                run.font.size = Pt(header_size)
                run.font.bold = True
                run.font.color.rgb = WHITE
                cell.fill.solid()
                cell.fill.fore_color.rgb = header_color
            else:
                run.font.size = Pt(font_size)
                run.font.bold = is_bold
                if highlight_row is not None and r == highlight_row:
                    cell.fill.solid()
                    cell.fill.fore_color.rgb = RGBColor(0xFF, 0xF2, 0xCC)
                    run.font.color.rgb = NAVY
                    run.font.bold = True
                else:
                    run.font.color.rgb = NAVY if not is_bold else TEAL
                    cell.fill.solid()
                    cell.fill.fore_color.rgb = LIGHT if r % 2 == 1 else WHITE
    return tbl


def image(slide, path, x, y, w=None, h=None):
    if os.path.exists(path):
        if w is not None:
            slide.shapes.add_picture(path, x, y, width=w, height=h)
        else:
            slide.shapes.add_picture(path, x, y)


def notes(slide, text):
    ns = slide.notes_slide
    ns.notes_text_frame.text = text


# ==================================================================
# Slide 1 — Title
# ==================================================================
s = _blank()
band(s, 0, SH, NAVY)
band(s, Inches(3.2), Inches(0.9), TEAL)
textbox(
    s,
    Inches(0.6),
    Inches(1.0),
    Inches(12),
    Inches(1.4),
    "Balanced Task Allocation in Fog Computing",
    size=38,
    bold=True,
    color=WHITE,
)
textbox(
    s,
    Inches(0.6),
    Inches(2.3),
    Inches(12),
    Inches(0.7),
    "An LSTM+ART Deep-RL Scheduler that Spreads the Load",
    size=22,
    color=LIGHT,
)
textbox(
    s,
    Inches(0.6),
    Inches(4.3),
    Inches(12),
    Inches(0.45),
    "Edara Sri Sai Kaushal   ·   S0220010069   ·   UG3 CSE",
    size=18,
    color=WHITE,
)
textbox(
    s,
    Inches(0.6),
    Inches(4.8),
    Inches(12),
    Inches(0.45),
    "Supervisor: Dr. Sreeja S. R.   ·   IIIT Sri City",
    size=16,
    color=LIGHT,
)
textbox(
    s,
    Inches(0.6),
    Inches(6.5),
    Inches(12),
    Inches(0.4),
    "Honours Thesis — 10-seed pre-registered study",
    size=14,
    color=CORAL,
)
notes(
    s,
    "Hello, I'm Kaushal. My honours work is on load-balancing in fog computing. "
    "The single question I want to answer today is: when hundreds of tasks arrive, "
    "does the scheduler pile them onto one fog node or spread them fairly across the cluster?",
)

# ==================================================================
# Slide 2 — The problem in one picture
# ==================================================================
s = _blank()
header(
    s,
    "The problem: did everything pile up on one node?",
    "Fog scheduling is load-balancing under uncertainty",
    idx=2,
)
bullets(
    s,
    Inches(0.5),
    Inches(1.25),
    Inches(6.5),
    Inches(4.5),
    [
        "A cluster of fog nodes sits between end-devices and the cloud.",
        "Tasks arrive continuously; a scheduler picks a node for each task.",
        "Greedy picks the fastest node → same node chosen over and over.",
        "Result: one node gets 40–70 % of the load, others sit idle.",
        "Queues grow, latency blows up, some nodes never earn their keep.",
        "Our goal: a scheduler that is both fast AND balanced, even when",
        "   nodes randomly join and leave the cluster (churn).",
    ],
    size=16,
)
# Right panel with the headline number callout
band(s, Inches(7.3), Inches(1.25), LIGHT)
textbox(
    s,
    Inches(7.4),
    Inches(1.35),
    Inches(5.5),
    Inches(0.5),
    "Headline result (10-seed mean, churn regime):",
    size=14,
    bold=True,
    color=NAVY,
)
textbox(
    s,
    Inches(7.4),
    Inches(1.95),
    Inches(5.5),
    Inches(1.0),
    "43 %  →  30.5 %",
    size=54,
    bold=True,
    color=CORAL,
)
textbox(
    s,
    Inches(7.4),
    Inches(3.1),
    Inches(5.5),
    Inches(0.5),
    "busiest-node share, Plain DQN → LSTM+ART",
    size=13,
    color=NAVY,
)
textbox(
    s,
    Inches(7.4),
    Inches(3.7),
    Inches(5.5),
    Inches(0.5),
    "Jain fairness  0.38  →  0.57   (+50 %)",
    size=14,
    color=TEAL,
)
textbox(
    s,
    Inches(7.4),
    Inches(4.15),
    Inches(5.5),
    Inches(0.5),
    "Entropy        0.70  →  0.79   (+13 %)",
    size=14,
    color=TEAL,
)
textbox(
    s,
    Inches(7.4),
    Inches(4.7),
    Inches(5.5),
    Inches(0.5),
    "Mean latency   75 s  →  33 s   (−55 %,  p=0.001)",
    size=14,
    color=TEAL,
)
footer(s)
notes(
    s,
    "Imagine ten cashiers at a supermarket. A naive 'always-go-to-the-fastest' "
    "scheduler sends every customer to one cashier who then has a huge queue. "
    "Our scheduler spreads customers across counters. The pile-up shrinks from "
    "43 percent of tasks on the busiest node to 30 percent, and latency drops by over half.",
)

# ==================================================================
# Slide 3 — What the old deck showed
# ==================================================================
s = _blank()
header(
    s,
    "Where we started — the old deck",
    "Five improvements over a baseline DRL-LSTM scheduler (static regime)",
    idx=3,
)
table(
    s,
    Inches(0.5),
    Inches(1.3),
    Inches(7.5),
    Inches(3.4),
    [
        ["Old achievement (static, no churn)", "Value"],
        ["Top-1 node concentration", "69 %  →  23 %"],
        ["Allocation variance", "24 470  →  5 502  (−77 %)"],
        ["Idle nodes (never got a task)", "2 – 3  →  0"],
        [
            "Architectural pieces added",
            "5 (penalty, Dueling, Boltzmann, Dropout, ε-sched.)",
        ],
    ],
    col_widths=[4.2, 3.3],
    font_size=14,
)
bullets(
    s,
    Inches(8.3),
    Inches(1.3),
    Inches(4.7),
    Inches(4.5),
    [
        "Clean-room setting: 10 nodes, 1000 tasks, no failures.",
        "Strong first step: concentration fell by ~2/3.",
        "But: no comparison to non-DRL baselines (greedy, round-robin).",
        "No churn, no fault tolerance, no ablation.",
        "No statistical test — single run.",
    ],
    size=14,
)
footer(s)
notes(
    s,
    "The prior work showed five architectural tweaks dropped the busy-node share "
    "from 69 to 23 percent. Impressive, but in an idealised setting: no failures, "
    "no baselines, no statistics. My job was to test whether the story survives "
    "under realistic conditions and fair comparisons.",
)

# ==================================================================
# Slide 4 — What I added
# ==================================================================
s = _blank()
header(
    s,
    "What I added this year",
    "Moving from a demo to a reproducible, publishable study",
    idx=4,
)
table(
    s,
    Inches(0.5),
    Inches(1.25),
    Inches(12.3),
    Inches(4.8),
    [
        ["Addition", "Purpose", "Why it matters for load-balancing"],
        [
            "LSTM encoder in the DQN",
            "Remembers recent node loads",
            "Stops the agent treating each task in isolation",
        ],
        [
            "Fuzzy-ART prototypes",
            "Clusters similar cluster-states",
            "Separate replay per state-regime → stable learning",
        ],
        [
            "Node-churn simulator",
            "Random join/leave + task migration",
            "Forces the scheduler to spread risk across nodes",
        ],
        [
            "4 strong baselines",
            "Round-Robin, Greedy, Random, GA",
            "Shows DRL isn't just beating a straw-man",
        ],
        [
            "2×2 ablation (LSTM × ART)",
            "Isolates each component's contribution",
            "Tells us what actually drives the balance gain",
        ],
        [
            "10-seed pre-registered",
            "Paired Wilcoxon, McNemar, bootstrap CI",
            "Claims are statistically honest, not cherry-picked",
        ],
    ],
    col_widths=[3.0, 4.2, 5.1],
    font_size=12,
    header_size=13,
)
footer(s)
notes(
    s,
    "Six concrete additions. The LSTM and ART are the new brains of the scheduler. "
    "Churn makes the problem realistic. Baselines and ablation make comparisons "
    "fair. Multi-seed statistics make the claims honest.",
)

# ==================================================================
# Slide 5 — The setup (plain-language)
# ==================================================================
s = _blank()
header(
    s,
    "The simulated environment",
    "Discrete-event simulator, deterministic seeds, auditable traces",
    idx=5,
)
bullets(
    s,
    Inches(0.5),
    Inches(1.25),
    Inches(6.0),
    Inches(5.5),
    [
        "10 heterogeneous fog nodes (1.8 – 3.0 GHz, 2–8 GB RAM)",
        "600 Poisson-arrival tasks  (λ = 1/sec) over a 600-s episode",
        "20 % of tasks marked 'critical' (stricter deadline)",
        "Churn:  λ_dep = 0.02 ,  λ_arr = 0.01   (≈ 1 event / 50 s)",
        "When a node leaves, its running task is migrated to another node.",
        "Everything is seeded — same seed produces the exact same events",
        "   for every scheduler, so comparisons are paired.",
    ],
    size=15,
)
bullets(
    s,
    Inches(6.8),
    Inches(1.25),
    Inches(6.2),
    Inches(5.5),
    [
        "State vector (fed to the scheduler):",
        "    per-node queue length, CPU load, RAM free, link latency,",
        "    current task size/cycles/critical flag, time-of-day.",
        "Action: pick one of the currently alive nodes.",
        "Reward:  −α·latency  −β·deadline_miss  −γ·top_share  +δ·novelty",
        "   γ (balance penalty) is the key knob for load-spreading.",
        "Metrics logged per step:  latency, per-node task count,",
        "   Jain's fairness, entropy, deadline miss-rate.",
    ],
    size=14,
)
footer(s)
notes(
    s,
    "The testbed is a simulator — ten fog nodes, six hundred tasks arriving over "
    "ten minutes, with random node failures. Because everything is seeded, all six "
    "schedulers see the exact same events. That lets me do paired statistical tests.",
)

# ==================================================================
# Slide 6 — THE headline picture: top-node share
# ==================================================================
s = _blank()
header(
    s,
    "Headline: how much lands on the busiest node?",
    "Lower is better.  Round-Robin is the ceiling (dumb but fair).",
    idx=6,
)
image(
    s,
    f"{PLOTS}/top_node_share.png",
    Inches(0.4),
    Inches(1.2),
    w=Inches(9.2),
    h=Inches(5.6),
)
bullets(
    s,
    Inches(9.8),
    Inches(1.3),
    Inches(3.4),
    Inches(5.5),
    [
        "Plain DQN piles 43 % on one node.",
        "LSTM alone:  32 %",
        "ART alone:   37 %",
        "LSTM+ART:   30.5 %",
        "Within 6 pp of Round-Robin,",
        "   while being 4× faster",
        "   on mean latency.",
        "Greedy is fast but",
        "   concentrates (35 %).",
    ],
    size=13,
)
footer(s)
notes(
    s,
    "This is the single most important slide. The bar chart shows what percentage "
    "of the 600 tasks ended up on the single busiest node. Plain DQN is 43 percent "
    "— very concentrated. Adding the LSTM brain drops it to 32, adding ART helps "
    "another 2 points, landing at 30.5 percent. Round-robin would be 25 percent "
    "but round-robin ignores latency, so its mean response time is actually worse "
    "for critical tasks. The green dashed line is the theoretical minimum: perfectly "
    "uniform would put 10 percent on each node.",
)

# ==================================================================
# Slide 7 — Per-node distribution (where exactly does the load go?)
# ==================================================================
s = _blank()
header(
    s,
    "Per-node distribution — DRL ablations",
    "Bars sorted descending.  Green dashed line = perfectly uniform.",
    idx=7,
)
image(
    s,
    f"{PLOTS}/allocation_per_node.png",
    Inches(0.2),
    Inches(1.15),
    w=Inches(12.9),
    h=Inches(5.2),
)
textbox(
    s,
    Inches(0.5),
    Inches(6.45),
    Inches(12.3),
    Inches(0.6),
    "Plain DQN: one node gets ~260 tasks, 4 nodes almost idle.   "
    "LSTM+ART: top node ~180 tasks, tail is much thicker — the cluster is actually working.",
    size=13,
    color=NAVY,
)
footer(s)
notes(
    s,
    "Zooming into the four DRL variants: in plain DQN, a single node eats 260 "
    "out of 600 tasks, and four nodes are essentially idle. In LSTM+ART the "
    "distribution flattens — the tail nodes all get meaningful work. This is the "
    "load-balancing story on a per-node basis.",
)

# ==================================================================
# Slide 8 — Fairness & entropy (two more ways to look at it)
# ==================================================================
s = _blank()
header(
    s,
    "Two more lenses on the same story",
    "Jain's fairness (how equal are the per-node counts) and entropy (how spread out)",
    idx=8,
)
image(
    s,
    f"{PLOTS}/fairness_entropy.png",
    Inches(0.4),
    Inches(1.15),
    w=Inches(12.5),
    h=Inches(4.4),
)
bullets(
    s,
    Inches(0.5),
    Inches(5.7),
    Inches(12.3),
    Inches(1.7),
    [
        "Jain's fairness rises from 0.38 (Plain DQN) to 0.57 (LSTM+ART) — a 50 % gain.",
        "Normalised entropy rises from 0.70 to 0.79, approaching round-robin's 0.82.",
        "Both metrics confirm the top-share story: the distribution is genuinely flatter, not just shifted.",
    ],
    size=13,
)
footer(s)
notes(
    s,
    "Jain's fairness and entropy are the two textbook metrics for how equal a "
    "distribution is. Both agree with the top-node story: LSTM+ART is the most "
    "balanced of the learned schedulers, approaching the round-robin ceiling.",
)

# ==================================================================
# Slide 9 — Statistical evidence
# ==================================================================
s = _blank()
header(
    s,
    "Is this real, or seed luck?",
    "Pre-registered paired Wilcoxon over 10 seeds",
    idx=9,
)
table(
    s,
    Inches(0.5),
    Inches(1.3),
    Inches(12.3),
    Inches(3.2),
    [
        ["Hypothesis", "Claim", "p-value", "Seeds won", "Effect", "Verdict"],
        [
            "H1",
            "LSTM+ART < Plain DQN  (latency)",
            "0.0010",
            "10 / 10",
            "−55 %",
            "**confirmed**",
        ],
        ["H2", "LSTM+ART < LSTM-only  (latency)", "0.88", "4 / 10", "+14 %", "null"],
        [
            "H3",
            "LSTM+ART < ART-only   (latency)",
            "0.014",
            "8 / 10",
            "−46 %",
            "**confirmed**",
        ],
        [
            "H4",
            "LSTM+ART balance > Plain DQN",
            "< 0.01",
            "10 / 10",
            "+50 % Jain",
            "**confirmed**",
        ],
    ],
    col_widths=[0.8, 4.4, 1.4, 1.7, 1.6, 2.4],
    font_size=12,
    header_size=13,
    highlight_row=4,
)
bullets(
    s,
    Inches(0.5),
    Inches(4.9),
    Inches(12.3),
    Inches(2.2),
    [
        "H2 is an honest null: ART alone adds no statistically-significant latency gain over LSTM-only.",
        "   It still helps balance (top-share 32 % → 30.5 %) but the effect is small → published as a null result.",
        "The LSTM memory is the dominant driver of the load-balancing improvement.",
        "Every claim in this talk is a paired test on the same 10 seeds — no cherry-picking.",
    ],
    size=14,
)
footer(s)
notes(
    s,
    "Pre-registration means I wrote down the hypotheses before looking at the data. "
    "Three of four confirmed. Hypothesis two — that ART by itself helps latency "
    "on top of LSTM — failed. That's reported as a null result, not hidden. "
    "The honest finding is: the LSTM is doing most of the heavy lifting.",
)

# ==================================================================
# Slide 10 — Why the LSTM+ART works (intuition)
# ==================================================================
s = _blank()
header(s, "Why does LSTM+ART spread the load?", "Two simple intuitions", idx=10)
bullets(
    s,
    Inches(0.5),
    Inches(1.25),
    Inches(6.2),
    Inches(5.5),
    [
        "LSTM = memory.",
        "     'I just sent 3 tasks to Node 4 — it's probably saturated now.'",
        "     Plain DQN forgets previous picks, so it keeps choosing the fastest node",
        "     even after that node is overloaded.",
        "",
        "Fuzzy-ART = regime recognition.",
        "     'The cluster is currently in state-pattern #7 (morning rush).'",
        "     Each regime has its own small replay buffer, so learning one regime",
        "     does not overwrite what the agent learned in another.",
    ],
    size=15,
)
bullets(
    s,
    Inches(6.9),
    Inches(1.25),
    Inches(6.1),
    Inches(5.5),
    [
        "Result: the agent learns a per-regime policy that spreads risk",
        "   instead of a one-size-fits-all greedy rule.",
        "",
        "The reward includes an explicit penalty on the top-node share,",
        "   so the agent is directly incentivised to avoid concentration —",
        "   the LSTM+ART gives it the state representation it needs",
        "   to actually satisfy that objective.",
    ],
    size=15,
)
footer(s)
notes(
    s,
    "Two intuitions. First, the LSTM is short-term memory: 'I just sent three "
    "tasks to node four, it's getting busy'. Plain DQN has no memory, so it "
    "keeps picking the fastest node even after that node is swamped. Second, "
    "fuzzy ART recognises different cluster regimes — morning rush, night idle, "
    "failure mode — and gives each its own replay buffer so the agent doesn't "
    "forget what it learned in one regime while training in another.",
)

# ==================================================================
# Slide 11 — Secondary: churn recovery (TTR)
# ==================================================================
s = _blank()
header(
    s,
    "Secondary result: recovery from node failure",
    "How fast does latency return to baseline after a node drops out?",
    idx=11,
)
image(
    s,
    f"{PLOTS}/ttr_recover_rate.png",
    Inches(0.4),
    Inches(1.2),
    w=Inches(6.2),
    h=Inches(4.4),
)
image(s, f"{PLOTS}/ttr_box.png", Inches(6.8), Inches(1.2), w=Inches(6.2), h=Inches(4.4))
bullets(
    s,
    Inches(0.5),
    Inches(5.8),
    Inches(12.3),
    Inches(1.3),
    [
        "LSTM+ART recovers on 67 % of departure events; Plain DQN only 57 %.",
        "Median time-to-recover: 31 s (at our logging resolution — a tie with baselines).",
        "Interpretation: the balance advantage also buys resilience — spread load means less to reshuffle when a node dies.",
    ],
    size=13,
)
footer(s)
notes(
    s,
    "A secondary experiment: when a node suddenly leaves, how long until "
    "latency returns to its pre-failure baseline? The learned schedulers "
    "recover slightly more often than plain DQN, and the median recovery "
    "time ties with the non-DRL baselines. The point here is that spreading "
    "load isn't only aesthetic — it makes the system resilient, because there "
    "is less work to re-shuffle when a node dies.",
)

# ==================================================================
# Slide 12 — Old vs new at a glance
# ==================================================================
s = _blank()
header(
    s,
    "Old deck vs this year — at a glance",
    "Narrative continuity: the load-balancing story holds under harder conditions",
    idx=12,
)
table(
    s,
    Inches(0.3),
    Inches(1.25),
    Inches(12.7),
    Inches(4.8),
    [
        ["Dimension", "Old deck", "This year", "Delta"],
        [
            "Regime",
            "Static, no failures",
            "Poisson node churn, 600 s episode",
            "**harder**",
        ],
        ["Baselines", "None", "Round-Robin, Greedy, Random, GA", "**new**"],
        [
            "Top-node share",
            "69 % → 23 %",
            "43 % → 30.5 %  (harder regime)",
            "story holds",
        ],
        ["Jain fairness", "not reported", "0.38 → 0.57   (+50 %)", "**new**"],
        [
            "Statistical test",
            "single run",
            "paired Wilcoxon, 10 seeds, pre-registered",
            "**new**",
        ],
        ["Ablation", "none", "2×2 (LSTM × ART) + 4 non-DRL baselines", "**new**"],
        ["Null results", "n/a", "H2 reported honestly", "**new**"],
        [
            "Reproducibility",
            "script only",
            "Docker image + seeded CSV traces",
            "**new**",
        ],
    ],
    col_widths=[2.6, 3.3, 4.8, 2.0],
    font_size=12,
    header_size=13,
)
footer(s)
notes(
    s,
    "Side-by-side with the prior deck. Same story — the load piles up less — "
    "but now under a much harder regime with node failures, against strong "
    "baselines, with paired statistics, and with one honest null result "
    "reported alongside the wins.",
)

# ==================================================================
# Slide 13 — Contributions + what's next
# ==================================================================
s = _blank()
header(s, "Contributions and next steps", idx=13)
textbox(
    s,
    Inches(0.5),
    Inches(1.2),
    Inches(6),
    Inches(0.4),
    "Contributions",
    size=18,
    bold=True,
    color=TEAL,
)
bullets(
    s,
    Inches(0.5),
    Inches(1.7),
    Inches(6.2),
    Inches(5),
    [
        "LSTM-encoded Dueling DQN for fog scheduling.",
        "Fuzzy-ART prototype replay for regime-aware learning.",
        "Pre-registered churn-recovery benchmark with 4 non-DRL baselines.",
        "2×2 ablation quantifying each component's contribution.",
        "Honest null result on ART-only latency effect.",
        "Fully reproducible: Docker image + seeded traces + 45/45 tests.",
    ],
    size=14,
)
textbox(
    s,
    Inches(7.0),
    Inches(1.2),
    Inches(6),
    Inches(0.4),
    "Next steps",
    size=18,
    bold=True,
    color=CORAL,
)
bullets(
    s,
    Inches(7.0),
    Inches(1.7),
    Inches(5.8),
    Inches(5),
    [
        "Real-hardware testbed (Raspberry-Pi cluster) for sim-to-real validation.",
        "Multi-agent RL: one scheduler per region, gossip protocol.",
        "Energy-aware reward (watts, not just seconds).",
        "Journal submission: IEEE Trans. on Services Computing.",
    ],
    size=14,
)
footer(s)
notes(
    s,
    "Five clear contributions — the architecture, the benchmark, the ablation, "
    "the honest null, and full reproducibility. Next steps are hardware "
    "validation, multi-agent extension, energy awareness, and journal submission.",
)

# ==================================================================
# Slide 14 — Thank you
# ==================================================================
s = _blank()
band(s, 0, SH, NAVY)
textbox(
    s,
    Inches(0.6),
    Inches(2.4),
    Inches(12),
    Inches(1.2),
    "Thank you",
    size=54,
    bold=True,
    color=WHITE,
)
textbox(
    s,
    Inches(0.6),
    Inches(3.7),
    Inches(12),
    Inches(0.6),
    "Questions?",
    size=28,
    color=LIGHT,
)
textbox(
    s,
    Inches(0.6),
    Inches(5.6),
    Inches(12),
    Inches(0.45),
    "Edara Sri Sai Kaushal   ·   IIIT Sri City   ·   Supervisor: Dr. Sreeja S. R.",
    size=16,
    color=LIGHT,
)
textbox(
    s,
    Inches(0.6),
    Inches(6.1),
    Inches(12),
    Inches(0.45),
    "Code + traces: /home/kaushal/Desktop/honors/drllstm-testing1",
    size=13,
    color=CORAL,
)
notes(
    s,
    "Thank you. Happy to take questions on methodology, the null result, or the "
    "next-steps hardware validation.",
)

# ==================================================================
# Save
# ==================================================================
out = "docs/DRL_LSTM_Fog_Allocation.pptx"
os.makedirs("docs", exist_ok=True)
prs.save(out)
print(f"wrote {out}  ({os.path.getsize(out) / 1024:.1f} KB, {len(prs.slides)} slides)")
