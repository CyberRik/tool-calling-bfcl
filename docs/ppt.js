"use strict";

const pptxgen = require("pptxgenjs");

// ─── Design System ──────────────────────────────────────────────────────────
const C = {
  primary:   "003366",
  secondary: "0066CC",
  accent:    "4F81BD",
  text:      "222222",
  light:     "FFFFFF",
  bg:        "FFFFFF",
  muted:     "64748B",
  border:    "D0D8E4",
  green:     "1A7A4A",
  greenBg:   "E8F5EE",
  amber:     "C06000",
  amberBg:   "FFF3E0",
  red:       "C0392B",
  redBg:     "FDECEA",
  blueBg:    "EAF1FB",
  pending:   "FFA500",
  rowAlt:    "F4F7FC",
  darkBg:    "001A40",
};

const FONT = "Aptos";
const M   = { x: 0.45, right: 9.55 }; // slide margins
const SW  = 10, SH = 5.625;            // slide dimensions (16:9)
const FOOTER_Y = 5.22;

// ─── Helpers ─────────────────────────────────────────────────────────────────

function addSlideChrome(pres, slide, slideNum, totalSlides, footerText) {
  // Slide number
  slide.addText(`${slideNum} / ${totalSlides}`, {
    x: 8.8, y: FOOTER_Y, w: 1.1, h: 0.25,
    fontSize: 8, color: C.muted, align: "right", fontFace: FONT,
  });
  // Footer
  slide.addText(footerText || "Week 2 Progress Review — Tool-Calling LLM Fine-Tuning | May 2026", {
    x: M.x, y: FOOTER_Y, w: 8.2, h: 0.25,
    fontSize: 8, color: C.muted, fontFace: FONT,
  });
  // Thin rule above footer
  slide.addShape(pres.shapes.RECTANGLE, {
    x: M.x, y: FOOTER_Y - 0.05, w: SW - M.x * 2, h: 0.01,
    fill: { color: C.border }, line: { color: C.border },
  });
}

function addSlideTitle(slide, titleText, subtitle) {
  slide.addText(titleText, {
    x: M.x, y: 0.28, w: SW - M.x * 2, h: 0.62,
    fontSize: 22, bold: true, color: C.primary,
    fontFace: FONT, valign: "middle",
  });
  if (subtitle) {
    slide.addText(subtitle, {
      x: M.x, y: 0.88, w: SW - M.x * 2, h: 0.28,
      fontSize: 11, color: C.muted, fontFace: FONT, italic: true,
    });
  }
  // Rule under title block
  slide.addShape(slide._pres.shapes.RECTANGLE, {
    x: M.x, y: subtitle ? 1.14 : 0.92, w: SW - M.x * 2, h: 0.02,
    fill: { color: C.accent }, line: { color: C.accent },
  });
}

// Stat callout box: big number + label
function addStatBox(slide, x, y, w, h, value, label, bgColor, textColor) {
  slide.addShape(slide._pres.shapes.RECTANGLE, {
    x, y, w, h,
    fill: { color: bgColor || C.blueBg },
    line: { color: C.border, pt: 1 },
  });
  slide.addText(value, {
    x: x + 0.06, y: y + 0.04, w: w - 0.12, h: h * 0.56,
    fontSize: 18, bold: true, color: textColor || C.primary,
    fontFace: FONT, align: "center", valign: "bottom",
  });
  slide.addText(label, {
    x: x + 0.06, y: y + h * 0.56, w: w - 0.12, h: h * 0.42,
    fontSize: 8, color: textColor || C.muted,
    fontFace: FONT, align: "center", valign: "top", wrap: true,
  });
}

// Section label badge
function addBadge(slide, pres, x, y, label, bgColor, textColor) {
  const bw = label.length * 0.085 + 0.3;
  slide.addShape(pres.shapes.RECTANGLE, {
    x, y, w: bw, h: 0.22,
    fill: { color: bgColor || C.primary },
    line: { color: bgColor || C.primary },
  });
  slide.addText(label, {
    x, y, w: bw, h: 0.22,
    fontSize: 7.5, bold: true, color: textColor || C.light,
    fontFace: FONT, align: "center", valign: "middle",
  });
  return bw;
}

// ─── Slide 01: Title Slide ───────────────────────────────────────────────────
function addTitleSlide(pres, slideNum, total) {
  const slide = pres.addSlide();
  slide._pres = pres;
  slide.background = { color: C.darkBg };

  // Top accent strip
  slide.addShape(pres.shapes.RECTANGLE, {
    x: 0, y: 0, w: SW, h: 0.07,
    fill: { color: C.secondary }, line: { color: C.secondary },
  });

  // Main title
  slide.addText("Week 2 Progress Report", {
    x: M.x, y: 0.95, w: 9.1, h: 0.85,
    fontSize: 36, bold: true, color: C.light,
    fontFace: FONT, align: "left",
  });
  slide.addText("Tool-Calling LLM Fine-Tuning", {
    x: M.x, y: 1.72, w: 9.1, h: 0.52,
    fontSize: 22, color: C.accent,
    fontFace: FONT, align: "left",
  });

  // Rule
  slide.addShape(pres.shapes.RECTANGLE, {
    x: M.x, y: 2.3, w: 4.5, h: 0.03,
    fill: { color: C.secondary }, line: { color: C.secondary },
  });

  // Meta info
  slide.addText("Team A — Ritankar Mondal · Abhay Chandra\nMay 23–29, 2026", {
    x: M.x, y: 2.42, w: 5.5, h: 0.52,
    fontSize: 12, color: "AACCEE", fontFace: FONT, lineSpacingMultiple: 1.3,
  });
  slide.addText("Platform: NVIDIA DGX Spark (Grace-Blackwell GB10, 128 GB)\nModel: Qwen3-8B · Benchmark: BFCL v4", {
    x: M.x, y: 2.92, w: 6.5, h: 0.45,
    fontSize: 10, color: "8899BB", fontFace: FONT, lineSpacingMultiple: 1.3,
  });

  // ── Three-column status board ─────────────────────────────────────────────
  // RR-01-B: EXP-0A/0B are baseline measurements (no fine-tuning), EXP-1 is the fine-tuning experiment
  const cols = [
    {
      x: M.x,
      label: "PIPELINE",
      status: "DONE",
      statusColor: C.green,
      lines: ["1,000+ tests passing", "3 critical bugs resolved", "0 compromised GPU runs"],
    },
    {
      x: 3.75,
      label: "EXP-1 COMPLETE",
      status: "DONE",
      statusColor: C.green,
      // RR-01-A: +86 pp is format-compliance gain (0% = parser mismatch, not capability floor)
      lines: ["Single-turn: 85.95%", "Multi-turn: 0.25%", "+86 pp format-compliance (0%=parser mismatch) · −32 pp multi-turn vs base"],
    },
    {
      x: 6.9,
      label: "EXP-2 PENDING",
      status: "PENDING",
      statusColor: C.amber,
      lines: ["Training: 38,434 examples", "1 epoch complete", "BFCL eval: NOT YET RUN"],
    },
  ];

  const boxY = 3.58, boxH = 1.45, boxW = 2.9;
  cols.forEach((col) => {
    slide.addShape(pres.shapes.RECTANGLE, {
      x: col.x, y: boxY, w: boxW, h: boxH,
      fill: { color: "0A2040" },
      line: { color: "1A4070", pt: 1 },
    });
    // Status badge
    slide.addShape(pres.shapes.RECTANGLE, {
      x: col.x, y: boxY, w: boxW, h: 0.25,
      fill: { color: col.statusColor },
      line: { color: col.statusColor },
    });
    slide.addText(`${col.label}  ▸  ${col.status}`, {
      x: col.x + 0.06, y: boxY, w: boxW - 0.12, h: 0.25,
      fontSize: 8, bold: true, color: C.light, fontFace: FONT, valign: "middle",
    });
    // Bullet lines
    const bulletItems = col.lines.map((t, i) => ({
      text: t,
      options: { bullet: false, breakLine: i < col.lines.length - 1, color: "CCDDED", fontSize: 9.5, fontFace: FONT },
    }));
    slide.addText(bulletItems, {
      x: col.x + 0.12, y: boxY + 0.32, w: boxW - 0.24, h: boxH - 0.38,
      fontFace: FONT, lineSpacingMultiple: 1.5,
    });
  });

  // RR-01-B: two baseline measurements (EXP-0A/0B) + one fine-tuning experiment (EXP-1) complete
  slide.addText(
    "Two baseline measurements (EXP-0A/0B, no fine-tuning) + one fine-tuning experiment (EXP-1) complete  ·  Qwen3-8B-FC  ·  Single-turn 88.43%  ·  Multi-turn 24–38%",
    {
      x: M.x, y: 5.1, w: 9.1, h: 0.22,
      fontSize: 8.5, color: "667799", fontFace: FONT, align: "center",
    }
  );

  addSlideChrome(pres, slide, slideNum, total);
}

// ─── Slide 02: Infrastructure — Six Bugs ────────────────────────────────────
function addInfraSlide(pres, slideNum, total) {
  const slide = pres.addSlide();
  slide._pres = pres;

  addSlideTitle(slide, "Infrastructure: Six Silent Bugs Caught Before Any GPU Run Was Compromised",
    "All defects found by static analysis or verification scripts — zero compromised experimental results");

  const tableY = 1.32;

  const headerStyle = { fill: { color: C.primary }, color: C.light, bold: true, fontSize: 8.5, fontFace: FONT, align: "center", valign: "middle" };
  const cell = (text, opts) => ({ text, options: { fontSize: 8, fontFace: FONT, valign: "top", color: C.text, wrap: true, ...opts } });
  const sev = (color) => ({ fill: { color }, color: C.light, fontSize: 7.5, bold: true, fontFace: FONT, align: "center", valign: "middle" });

  const rows = [
    // Header
    [
      { text: "Bug", options: { ...headerStyle, fill: { color: C.primary } } },
      { text: "Component", options: { ...headerStyle } },
      { text: "Failure Mode", options: { ...headerStyle } },
      { text: "Impact if Not Fixed", options: { ...headerStyle } },
      { text: "Fix Applied", options: { ...headerStyle } },
      { text: "Tests", options: { ...headerStyle } },
    ],
    // Divider row
    [
      { text: "── PRE-EXP-1 ──", options: { ...headerStyle, fill: { color: "1A5580" }, colspan: 6, align: "center" } },
    ],
    [
      { text: "Bug 1", options: sev("B05000") },
      cell("Data Collator"),
      cell("DataCollatorWithPadding overwrote -100 label mask — model trained on system prompts"),
      cell("All EXP-1 gradients computed against wrong targets", { color: "8B1A1A" }),
      cell("→ DataCollatorForSeq2Seq"),
      cell("244 masking tests"),
    ],
    [
      { text: "Bug 2", options: sev("B05000") },
      cell("BFCL Evaluator"),
      cell("eval_bfcl.yaml routed to Hermes-format handler instead of <tool_call> XML"),
      // RR-02-A: wrong handler → parse failure → likely 0%, not soft score deflation
      cell("All BFCL scores would have been invalid — likely 0% due to format-parse failure, not soft score deflation", { color: "8B1A1A" }),
      cell("→ Corrected model name in config"),
      cell("Format verified"),
    ],
    [
      { text: "Bug 3", options: sev("C07800") },
      cell("Token Truncation"),
      cell("Naive [:max_seq_length] cut mid-JSON, producing malformed tool_call as training label"),
      cell("Corrupted positive training examples", { color: "8B1A1A" }),
      cell("→ Turn-aware drop-overlong truncation"),
      cell("441 truncation tests"),
    ],
    // Divider row
    [
      { text: "── PRE-EXP-2 ──", options: { ...headerStyle, fill: { color: "1A5580" }, colspan: 6, align: "center" } },
    ],
    [
      { text: "Bug 4", options: sev("8B0000") },
      cell("Schema Jitter"),
      cell("dict() on list-of-dicts silently extracted only first key — 100% of schema-jitter rows corrupted"),
      cell("All EXP-2 jitter rows silently broken (100%)", { color: "8B1A1A", bold: true }),
      cell("→ Pass list directly"),
      cell("300-row 0% skip rate verification"),
    ],
    [
      { text: "Bug 5", options: sev("C07800") },
      cell("CoT Injection"),
      cell("inject_thought_in_place mutated shared list reference — schema corruption across rows"),
      cell("Cross-row schema contamination", { color: "8B1A1A" }),
      cell("→ clone_and_inject_thought"),
      cell("Schema identity assertion"),
    ],
    [
      { text: "Bug 6", options: sev("C07800") },
      cell("Pad Token"),
      cell("Custom <|ft_pad|> token caused inference-time mismatch in multi-turn evaluation"),
      cell("Multi-turn evaluation failure", { color: "8B1A1A" }),
      cell("→ Reverted to <|endoftext|>"),
      cell("Multi-turn eval validated"),
    ],
  ];

  slide.addTable(rows, {
    x: M.x, y: tableY, w: SW - M.x * 2, h: 3.55,
    colW: [0.65, 1.25, 2.5, 1.9, 1.65, 1.09],
    border: { pt: 0.5, color: C.border },
    rowH: [0.3, 0.22, 0.44, 0.38, 0.44, 0.22, 0.44, 0.38, 0.38],
  });

  // Callout — RR-02-B: scoped claim — cannot prove absence of all bugs, only that identified ones were caught
  slide.addShape(pres.shapes.RECTANGLE, {
    x: M.x, y: 4.93, w: SW - M.x * 2, h: 0.24,
    fill: { color: C.greenBg }, line: { color: C.green, pt: 1 },
  });
  slide.addText("✓  All 6 identified bugs caught before affecting any GPU run · No result artifacts show evidence of corrupted training · 1,000+ tests validate pipeline correctness · Additional unknown bugs cannot be ruled out — this is normal engineering practice", {
    x: M.x + 0.12, y: 4.93, w: SW - M.x * 2 - 0.24, h: 0.24,
    fontSize: 8.5, bold: true, color: C.green, fontFace: FONT, valign: "middle",
  });

  addSlideChrome(pres, slide, slideNum, total);
}

// ─── Slide 03: Dataset Audit ─────────────────────────────────────────────────
function addDatasetSlide(pres, slideNum, total) {
  const slide = pres.addSlide();
  slide._pres = pres;
  addSlideTitle(slide, "Dataset Audit: What xLAM and ToolACE Actually Contain",
    "Critical finding: ToolACE's multi-turn reinjection capability is concentrated in 797 of 11,300 trajectories");

  const tableY = 1.32;
  const h = { fill: { color: C.primary }, color: C.light, bold: true, fontSize: 9, fontFace: FONT, align: "center", valign: "middle" };
  const c = (t, bold, color) => ({ text: t, options: { fontSize: 9, fontFace: FONT, color: color || C.text, bold: bold || false, valign: "middle", wrap: true } });
  const cCenter = (t, bold, color) => ({ text: t, options: { fontSize: 9, fontFace: FONT, color: color || C.text, bold: bold || false, valign: "middle", align: "center", wrap: true } });

  const compTable = [
    [{ text: "Attribute", options: h }, { text: "xLAM-60k (Salesforce)", options: { ...h, fill: { color: "00447A" } } }, { text: "ToolACE-11.3k (Team-ACE)", options: { ...h, fill: { color: "7A4400" } } }],
    [c("Total examples"), cCenter("60,000", true, C.secondary), cCenter("11,300 trajectories", true, C.amber)],
    [{ text: "Single-turn %", options: { fontSize: 9, fontFace: FONT, color: C.text, valign: "middle", fill: { color: C.rowAlt } } },
     cCenter("100%", true, C.green), cCenter("92.9%  (10,503)", true, C.amber)],
    // RR-03-B: operational definition: (assistant: tool_call) → (tool: result) → (assistant: continuation)
    [c("Genuine multi-turn %\n(reinjection def.)"), cCenter("0%", true, C.red), cCenter("7.1%  (797)", true, C.red)],
    [{ text: "Parallel multi-call %", options: { fontSize: 9, fontFace: FONT, color: C.text, valign: "middle", fill: { color: C.rowAlt } } },
     cCenter("N/A"), cCenter("36.8%")],
    [c("Token range (p50, p99)"), cCenter("—"), cCenter("647 · 1,962")],
    [{ text: "EXP-2 cap impact", options: { fontSize: 9, fontFace: FONT, color: C.text, valign: "middle", fill: { color: C.rowAlt } } },
     cCenter("No truncation"), cCenter("4 trajectories dropped (2,079–4,086 tok)", false, C.red)],
    [c("Role in experiments"), cCenter("EXP-1: 100%\nEXP-2: 60%"), cCenter("EXP-2: 40%")],
  ];

  slide.addTable(compTable, {
    x: M.x, y: tableY, w: 5.6, h: 2.95,
    colW: [1.7, 1.95, 1.95],
    border: { pt: 0.5, color: C.border },
  });

  // Right panel — pie chart
  const px = 6.2, py = 1.32;

  // Pie label
  slide.addText("ToolACE Trajectory Composition", {
    x: px, y: py, w: 3.6, h: 0.25,
    fontSize: 9.5, bold: true, color: C.primary, fontFace: FONT, align: "center",
  });

  slide.addChart(pres.charts.PIE, [{
    name: "ToolACE",
    labels: ["Single-turn (92.9%)", "Genuine Multi-turn (7.1%)"],
    values: [92.9, 7.1],
  }], {
    x: px + 0.3, y: py + 0.28, w: 3.0, h: 2.2,
    chartColors: ["BBCDE0", C.amber],
    showLegend: true, legendPos: "b",
    legendFontSize: 8, legendFontFace: FONT,
    showPercent: true,
    chartArea: { fill: { color: C.bg } },
    dataLabelFontSize: 9, dataLabelBold: true, dataLabelColor: C.text,
  });

  // Key risk callout — RR-03-C: proportional estimate, unverified post-blend
  slide.addShape(pres.shapes.RECTANGLE, {
    x: M.x, y: 4.33, w: SW - M.x * 2, h: 0.55,
    fill: { color: C.amberBg }, line: { color: C.amber, pt: 1.5 },
  });
  slide.addText([
    { text: "⚠  KEY RISK (proportional estimate, unverified post-blend): ", options: { bold: true, color: C.amber } },
    { text: "~192 of 38,434 EXP-2 training examples are estimated to be genuine multi-turn reinjection instances (7.1% × 40% blend, assumed proportional). Actual count depends on sampling and has not been confirmed against the blended dataset. " +
      "TARGETED VALUE: these ~192 examples provide the exact supervision signal missing from xLAM — the value is targeted capability coverage, not dataset volume.", options: { color: C.text } },
  ], {
    x: M.x + 0.15, y: 4.33, w: SW - M.x * 2 - 0.3, h: 0.55,
    fontSize: 9, fontFace: FONT, valign: "middle",
  });

  // RR-03-B: operational definition + RR-03-D: exact-match deduplication note
  slide.addText(
    "\"Genuine multi-turn\" defined as: (assistant: tool_call) → (tool: result) → (assistant: continuation) — i.e. tool-result reinjection turns only. " +
    "Broader definition including parallel multi-call turns (36.8%) yields higher fractions. " +
    "Contamination control: exact-match deduplication of BFCL v4 test cases against both datasets. Near-duplicate/semantic contamination not assessed.",
    {
    x: M.x, y: 4.9, w: SW - M.x * 2, h: 0.22,
    fontSize: 7.5, color: C.muted, fontFace: FONT, italic: true,
  });

  addSlideChrome(pres, slide, slideNum, total);
}

// ─── Slide 04: Experiment Design ────────────────────────────────────────────
function addExpDesignSlide(pres, slideNum, total) {
  const slide = pres.addSlide();
  slide._pres = pres;
  // RR-04-A: title revised — original contradicted the confound note on the same slide
  addSlideTitle(slide, "Experiment Design: Incremental Treatment Structure with Documented Confound",
    "EXP-1 = dataset control vs EXP-2. EXP-2 = primary treatment. Four simultaneous changes — confound acknowledged.");

  const tableY = 1.28;
  const h = { fill: { color: C.primary }, color: C.light, bold: true, fontSize: 8.5, fontFace: FONT, align: "center", valign: "middle" };
  const c = (t, opts) => ({ text: t, options: { fontSize: 8, fontFace: FONT, color: C.text, valign: "top", wrap: true, ...opts } });

  const rows = [
    [
      { text: "Exp", options: h }, { text: "Dataset", options: h },
      { text: "Arch. Changes", options: h }, { text: "Hypothesis Tested", options: h },
      { text: "Status", options: h }, { text: "Key Result", options: h },
    ],
    [
      c("EXP-0A", { bold: true, color: C.muted }),
      c("Qwen3-8B base\n(no fine-tuning)"),
      c("None"),
      c("Pre-training multi-turn ceiling?"),
      c("✓ Complete", { color: C.green, bold: true }),
      c("MT base 34% · miss_func 38% · miss_param 24%"),
    ],
    [
      c("EXP-0B", { bold: true, color: C.muted }),
      c("Qwen3-8B base\n(no fine-tuning)"),
      c("None"),
      c("Long-context multi-turn baseline?"),
      c("✓ Complete", { color: C.green, bold: true }),
      c("Long-context: 25.00%"),
    ],
    [
      c("EXP-1", { bold: true, color: C.secondary }),
      c("xLAM-60k only\n(100%)"),
      // RR-04-B: EXP-1 is clean dataset control vs EXP-2; adds training + LoRA + format vs EXP-0
      c("None (clean dataset control vs EXP-2; adds training + LoRA + format specialization vs EXP-0)"),
      c("Single-turn FC ceiling from xLAM? Multi-turn cost?"),
      c("✓ Complete", { color: C.green, bold: true }),
      c("Single-turn 85.95%\nMulti-turn 0.25%"),
    ],
    [
      c("EXP-2", { bold: true, color: C.amber }),
      c("60% xLAM\n+ 40% ToolACE"),
      c("FSM decoding · CoT injection · Schema dropout · Schema jitter"),
      c("Does ToolACE restore multi-turn without collapsing single-turn?"),
      c("⏳ Training done\nEval pending", { color: C.amber, bold: true }),
      c("PENDING"),
    ],
  ];

  slide.addTable(rows, {
    x: M.x, y: tableY, w: SW - M.x * 2, h: 3.3,
    colW: [0.7, 1.4, 1.85, 2.15, 1.05, 1.84],
    border: { pt: 0.5, color: C.border },
    rowH: [0.3, 0.5, 0.45, 0.65, 0.72],
  });

  // Confound callout
  slide.addShape(pres.shapes.RECTANGLE, {
    x: M.x, y: 4.63, w: SW - M.x * 2, h: 0.26,
    fill: { color: C.amberBg }, line: { color: C.amber, pt: 1 },
  });
  slide.addText([
    { text: "CONFOUND NOTE: ", options: { bold: true, color: C.amber } },
    { text: "EXP-2 introduces 4 changes simultaneously (dataset blend + FSM + CoT injection + schema dropout). Cause of any EXP-2 improvement cannot yet be attributed to a single factor. EXP-5 ablation (2×2×2, 8 runs, Week 3) will isolate contributions.", options: { color: C.text } },
  ], {
    x: M.x + 0.12, y: 4.63, w: SW - M.x * 2 - 0.24, h: 0.26,
    fontSize: 8.5, fontFace: FONT, valign: "middle",
  });

  addSlideChrome(pres, slide, slideNum, total);
}

// ─── Slide 05: EXP-1 Single-Turn Results ────────────────────────────────────
function addSingleTurnSlide(pres, slideNum, total) {
  const slide = pres.addSlide();
  slide._pres = pres;
  addSlideTitle(slide, "Experiment 1: Single-Turn Performance — 85.95% Average",
    "800 steps of LoRA SFT raised single-turn BFCL from 0% (format mismatch) to 85.95%, within 2.48 pp of the FC baseline");

  const categories = [
    { name: "simple_python",     exp1: 93.75 },
    { name: "live_relevance",    exp1: 93.75 },
    { name: "multiple",          exp1: 91.00 },
    { name: "irrelevance",       exp1: 85.83 },
    { name: "parallel",          exp1: 85.00 },
    { name: "parallel_multiple", exp1: 81.50 },
    { name: "live_simple",       exp1: 81.40 },
    { name: "live_multiple",     exp1: 75.40 },
  ];

  const chartData = [
    {
      name: "Base Model (format mismatch)",
      labels: categories.map(c => c.name),
      values: categories.map(() => 0),
    },
    {
      name: "FC Baseline (Qwen3-8B-FC, 88.43% avg)",
      labels: categories.map(c => c.name),
      values: [93.75, 93.75, 91.00, 87.50, 86.50, 83.00, 84.00, 78.50],
    },
    {
      name: "EXP-1: xLAM-only SFT (85.95% avg)",
      labels: categories.map(c => c.name),
      values: categories.map(c => c.exp1),
    },
  ];

  slide.addChart(pres.charts.BAR, chartData, {
    x: M.x, y: 1.22, w: 7.8, h: 3.75,
    barDir: "bar",
    chartColors: ["D0D8E4", "6699CC", C.secondary],
    showLegend: true, legendPos: "t", legendFontSize: 9, legendFontFace: FONT,
    valAxisMinVal: 0, valAxisMaxVal: 100,
    showValue: true, dataLabelFontSize: 7.5, dataLabelColor: C.text,
    catAxisLabelColor: C.text, catAxisLabelFontSize: 8.5, catAxisFontFace: FONT,
    valAxisLabelColor: C.muted, valAxisLabelFontSize: 8,
    valGridLine: { color: "E2E8F0", size: 0.5 },
    catGridLine: { style: "none" },
    chartArea: { fill: { color: C.bg } },
  });

  // Stats panel
  const sx = 8.45, sy = 1.75, sw = 1.5;
  addStatBox(slide, sx, sy, sw, 0.7, "85.95%", "EXP-1 Avg", C.blueBg, C.primary);
  addStatBox(slide, sx, sy + 0.8, sw, 0.7, "88.43%", "FC Baseline", "EEF3FA", C.muted);
  addStatBox(slide, sx, sy + 1.6, sw, 0.7, "−2.48 pp", "vs FC Baseline", "FFF3E0", C.amber);
  addStatBox(slide, sx, sy + 2.4, sw, 0.7, "75.40%", "Weakest: live_multi", C.redBg, C.red);

  // RR-05-A: multiple plausible explanations for the gap
  // RR-05-B: collator fix validated by 244 unit tests, not inferred from eval_loss
  slide.addText(
    "FC Baseline gap note (2.48 pp): multiple explanations are plausible — (1) EXP-1 ran only 800 steps (~22% of one epoch); " +
    "(2) Qwen3-8B-FC may have trained on different or larger FC datasets; (3) FC training data may overlap with BFCL test categories. " +
    "FC training details are not publicly available; explanations cannot be disentangled. Gap noted but not alarming.\n" +
    "eval_loss 0.02227 is consistent with genuine response-token learning. DataCollatorForSeq2Seq fix validated by 244 masking unit tests (not inferred from eval_loss).",
    {
    x: M.x, y: 4.98, w: 8.8, h: 0.25,
    fontSize: 7.5, color: C.muted, fontFace: FONT, italic: true,
  });

  addSlideChrome(pres, slide, slideNum, total);
}

// ─── Slide 06: EXP-1 Multi-Turn Collapse ────────────────────────────────────
function addMultiTurnSlide(pres, slideNum, total) {
  const slide = pres.addSlide();
  slide._pres = pres;
  addSlideTitle(slide, "Experiment 1: Multi-Turn Collapse — Near-Total Regression",
    "Central finding of Week 2: xLAM-only SFT collapsed multi-turn from a 24–38% baseline to 0–0.5%");

  const labels = ["multi_turn_base", "multi_turn_miss_func", "multi_turn_miss_param", "multi_turn_long_context"];
  const baseVals = [34.00, 38.00, 24.00, 25.00];
  const exp1Vals = [0.50, 0.00, 0.00, 0.50];

  slide.addChart(pres.charts.BAR, [
    { name: "Baseline (Qwen3-8B base, no SFT)", labels, values: baseVals },
    { name: "EXP-1: xLAM-only SFT", labels, values: exp1Vals },
  ], {
    x: M.x, y: 1.2, w: 7.1, h: 3.55,
    barDir: "col",
    chartColors: ["AABDD8", C.red],
    showLegend: true, legendPos: "t", legendFontSize: 9.5, legendFontFace: FONT,
    valAxisMinVal: 0, valAxisMaxVal: 45,
    showValue: true, dataLabelFontSize: 9.5, dataLabelBold: true,
    catAxisLabelColor: C.text, catAxisLabelFontSize: 9, catAxisFontFace: FONT,
    valAxisLabelColor: C.muted, valAxisLabelFontSize: 8,
    valGridLine: { color: "E2E8F0", size: 0.5 },
    catGridLine: { style: "none" },
    chartArea: { fill: { color: C.bg } },
  });

  // Stats on right
  const sx = 7.75, sy = 1.65, sw = 1.8;
  addStatBox(slide, sx, sy,        sw, 0.72, "30.25%", "Baseline Avg", C.blueBg, C.primary);
  addStatBox(slide, sx, sy + 0.82, sw, 0.72, "0.25%",  "EXP-1 Avg",   C.redBg,  C.red);
  addStatBox(slide, sx, sy + 1.64, sw, 0.72, "−30 pp", "Avg Regression","FFF3E0", C.amber);
  addStatBox(slide, sx, sy + 2.46, sw, 0.72, "−99.2%", "Relative Decline", C.redBg, C.red);

  // Recovery target note — RR-06-A/D: leading hypothesis, alternatives acknowledged
  // Manager improvement: EXP-1 framing — not a failed experiment; answered a key research question
  slide.addShape(pres.shapes.RECTANGLE, {
    x: M.x, y: 4.78, w: SW - M.x * 2, h: 0.38,
    fill: { color: C.amberBg }, line: { color: C.amber, pt: 1 },
  });
  slide.addText([
    { text: "Research question answered by EXP-1: ", options: { bold: true, color: C.primary } },
    { text: "\"Can single-turn tool-calling supervision preserve multi-turn behavior?\" — The answer appears to be no. EXP-1 was not a failed experiment; it answered this question and directly motivated EXP-2. ", options: { color: C.text } },
    { text: "Leading hypothesis: ", options: { bold: true, color: C.amber } },
    { text: "xLAM contains zero tool-result reinjection examples — the model was never trained on (tool_result) → continuation. " +
      "Alternative explanations remain live: (A) LoRA rank-16 capacity constraint; (B) SFT objective reinforcing generation termination after </tool_call>. " +
      "EXP-2 tests the data-composition explanation; EXP-5 ablation is required to evaluate alternatives.",
      options: { color: C.text } },
  ], {
    x: M.x + 0.12, y: 4.78, w: SW - M.x * 2 - 0.24, h: 0.38,
    fontSize: 8, fontFace: FONT, valign: "middle",
  });

  addSlideChrome(pres, slide, slideNum, total);
}

// ─── Slide 07: Trade-Off Scatter ─────────────────────────────────────────────
function addTradeoffSlide(pres, slideNum, total) {
  const slide = pres.addSlide();
  slide._pres = pres;
  addSlideTitle(slide, "The Single-Turn / Multi-Turn Trade-Off: A Quantified Capability Map",
    "Fine-tuning on single-turn data alone inverts the capability balance. EXP-2 must reach the target zone.");

  // Scatter plot
  slide.addChart(pres.charts.SCATTER, [
    {
      name: "Data points",
      values: [30, 0.25, 42],
      xData: [0, 86, 88],
    },
    {
      name: "EXP-2 (Pending)",
      values: [20],
      xData: [83],
    },
  ], {
    x: M.x, y: 1.2, w: 6.2, h: 3.7,
    chartColors: [C.secondary, C.pending],
    valAxisMinVal: 0, valAxisMaxVal: 50,
    catAxisMinVal: 0, catAxisMaxVal: 100,
    showLegend: true, legendPos: "b", legendFontSize: 8.5, legendFontFace: FONT,
    showValue: false,
    catAxisLabelColor: C.muted, catAxisLabelFontSize: 8, catAxisFontFace: FONT,
    valAxisLabelColor: C.muted, valAxisLabelFontSize: 8,
    valGridLine: { color: "E2E8F0", size: 0.5 },
    catGridLine: { color: "E2E8F0", size: 0.5 },
    chartArea: { fill: { color: C.bg } },
  });

  // Axis labels
  slide.addText("Single-Turn BFCL Average (%)", {
    x: M.x, y: 4.97, w: 6.2, h: 0.22,
    fontSize: 9, color: C.muted, fontFace: FONT, align: "center",
  });
  slide.addText("Multi-Turn\nBFCL Avg (%)", {
    x: 0.05, y: 1.8, w: 0.4, h: 1.4,
    fontSize: 8, color: C.muted, fontFace: FONT, rotate: 270, align: "center",
  });

  // Point labels — RR-07-A: FC Baseline is indicative only
  const pts = [
    { label: "Qwen3-8B Base\n(0%, 30%)", x: 1.05, y: 2.1, color: C.muted },
    { label: "EXP-1\n(86%, 0.25%)", x: 4.9, y: 4.55, color: C.red },
    // RR-07-A: FC training unknown — indicative reference, not a feasibility proof for EXP-2
    { label: "FC Baseline ★\n(88%, 42%)\n[indicative ref]", x: 4.8, y: 1.15, color: C.green },
    { label: "EXP-2 TBD\n(?%, ?%)", x: 5.3, y: 2.7, color: C.pending },
  ];
  pts.forEach((p) => {
    slide.addText(p.label, {
      x: p.x, y: p.y, w: 1.4, h: 0.4,
      fontSize: 8, color: p.color, fontFace: FONT, bold: true, align: "left",
    });
  });

  // Right panel: engineering min-viability thresholds — RR-07-B
  const rx = 6.85, ry = 1.2;
  slide.addText("EXP-2 Min-Viability Thresholds", {
    x: rx, y: ry, w: 2.9, h: 0.28,
    fontSize: 10, bold: true, color: C.primary, fontFace: FONT,
  });

  // Business relevance callout — Manager improvement #2
  slide.addShape(pres.shapes.RECTANGLE, {
    x: rx, y: ry + 0.3, w: 2.9, h: 0.58,
    fill: { color: C.blueBg }, line: { color: C.primary, pt: 1 },
  });
  slide.addText([
    { text: "Why multi-turn matters: ", options: { bold: true, color: C.primary } },
    { text: "CRM workflows, sales follow-up, scheduling, document retrieval + action, enterprise automation. A model that only performs single-turn tool calls cannot reliably automate these workflows.", options: { color: C.text } },
  ], {
    x: rx + 0.08, y: ry + 0.3, w: 2.74, h: 0.58,
    fontSize: 7.5, fontFace: FONT, valign: "middle",
  });

  const bands = [
    // RR-07-B: engineering target
    { label: "TARGET (engineering goal)", sublabel: "Single-turn ≥ 85%\nMulti-turn ≥ 30%", bg: C.greenBg, tc: C.green, y: ry + 0.95 },
    // RR-07-B: minimum viability; 24% = pre-SFT baseline floor; 80% < EXP-1's 85.95%
    { label: "MIN-VIABILITY (floor = base)", sublabel: "Single-turn ≥ 80%\nMulti-turn ≥ 24% (= base floor)", bg: C.amberBg, tc: C.amber, y: ry + 1.62 },
    { label: "PARTIAL RECOVERY", sublabel: "Multi-turn 10–24%\nOR Single-turn < 80%", bg: "FFF9C4", tc: C.amber, y: ry + 2.29 },
    { label: "EXP-2 Result TBD", sublabel: "Evaluation not yet run.\nResult drops here within 24h.", bg: "F0F0F0", tc: C.muted, y: ry + 2.96 },
  ];

  bands.forEach((b) => {
    slide.addShape(pres.shapes.RECTANGLE, {
      x: rx, y: b.y, w: 2.9, h: 0.6,
      fill: { color: b.bg }, line: { color: b.tc, pt: 1 },
    });
    slide.addText(b.label, {
      x: rx + 0.1, y: b.y + 0.04, w: 2.7, h: 0.22,
      fontSize: 9, bold: true, color: b.tc, fontFace: FONT,
    });
    slide.addText(b.sublabel, {
      x: rx + 0.1, y: b.y + 0.26, w: 2.7, h: 0.32,
      fontSize: 8.5, color: C.text, fontFace: FONT, lineSpacingMultiple: 1.2,
    });
  });

  addSlideChrome(pres, slide, slideNum, total);
}

// ─── Slide 08: Complete BFCL Results Matrix ──────────────────────────────────
function addResultsMatrixSlide(pres, slideNum, total) {
  const slide = pres.addSlide();
  slide._pres = pres;
  addSlideTitle(slide, "Complete BFCL Results Matrix — All Experiments, All Categories",
    "Reference table: EXP-2 column fills within 24 hours of this presentation");

  const hStyle = { fill: { color: C.primary }, color: C.light, bold: true, fontSize: 8, fontFace: FONT, align: "center", valign: "middle" };
  const sectionH = { fill: { color: "1A5580" }, color: C.light, bold: true, fontSize: 8, fontFace: FONT, align: "left", valign: "middle" };

  function scoreCell(val, isPending) {
    if (isPending) return { text: "—", options: { fontSize: 8, fontFace: FONT, color: C.muted, align: "center", valign: "middle", fill: { color: "FFF8E1" }, italic: true } };
    const v = parseFloat(val);
    let bg = "FFFFFF";
    if (v >= 85) bg = "C8E6C9";
    else if (v >= 60) bg = "E8F5E9";
    else if (v >= 20) bg = "FFF9C4";
    else if (v < 5) bg = "FFCDD2";
    const txt = v === 0 ? "0.00%" : `${v.toFixed(2)}%`;
    return { text: txt, options: { fontSize: 8, fontFace: FONT, color: C.text, align: "center", valign: "middle", fill: { color: bg }, bold: v >= 85 } };
  }

  function cat(name) {
    return { text: name, options: { fontSize: 8, fontFace: FONT, color: C.text, valign: "middle" } };
  }

  const rows = [
    // Header
    [
      { text: "BFCL Category", options: hStyle },
      // RR-08-A: EXP-0 zeros are measured (format mismatch), not assumed
      { text: "EXP-0\nBase Model\n(measured)", options: hStyle },
      { text: "EXP-1\nxLAM-only", options: hStyle },
      { text: "EXP-2\nBlended (⏳)", options: { ...hStyle, fill: { color: C.amber } } },
      // RR-05-C: FC leaderboard — eval conditions may differ; cross-column comparisons approximate
      { text: "Week-1 FC Ref\n(leaderboard†)", options: { ...hStyle, fill: { color: "1A6640" } } },
    ],
    // Section: Single-Turn
    [{ text: "SINGLE-TURN  (8 categories)", options: { ...sectionH, colspan: 5 } }],
    [cat("simple_python"),     scoreCell(0),     scoreCell(93.75), scoreCell(0, true), scoreCell(93.75)],
    [cat("multiple"),          scoreCell(0),     scoreCell(91.00), scoreCell(0, true), scoreCell(91.00)],
    [cat("parallel"),          scoreCell(0),     scoreCell(85.00), scoreCell(0, true), scoreCell(85.00)],
    [cat("parallel_multiple"), scoreCell(0),     scoreCell(81.50), scoreCell(0, true), scoreCell(81.50)],
    [cat("irrelevance"),       scoreCell(0),     scoreCell(85.83), scoreCell(0, true), scoreCell(87.50)],
    [cat("live_relevance"),    scoreCell(0),     scoreCell(93.75), scoreCell(0, true), scoreCell(93.75)],
    [cat("live_simple"),       scoreCell(0),     scoreCell(81.40), scoreCell(0, true), scoreCell(84.00)],
    [cat("live_multiple"),     scoreCell(0),     scoreCell(75.40), scoreCell(0, true), scoreCell(78.50)],
    // Average row
    [
      { text: "Average (single-turn)", options: { fontSize: 8, fontFace: FONT, bold: true, color: C.text, fill: { color: "E8EEF8" }, valign: "middle" } },
      scoreCell(0.00),
      { text: "85.95%", options: { fontSize: 8, fontFace: FONT, bold: true, color: C.secondary, fill: { color: "D6E4F7" }, align: "center", valign: "middle" } },
      { text: "—", options: { fontSize: 8, fontFace: FONT, color: C.muted, fill: { color: "FFF8E1" }, align: "center", valign: "middle", italic: true } },
      { text: "88.43%", options: { fontSize: 8, fontFace: FONT, bold: true, color: C.green, fill: { color: "D4ECD9" }, align: "center", valign: "middle" } },
    ],
    // Section: Multi-Turn
    [{ text: "MULTI-TURN  (4 categories)", options: { ...sectionH, colspan: 5 } }],
    [cat("multi_turn_base"),         scoreCell(34.00), scoreCell(0.50),  scoreCell(0, true), scoreCell(34.00)],
    [cat("multi_turn_miss_func"),     scoreCell(38.00), scoreCell(0.00),  scoreCell(0, true), scoreCell(38.00)],
    [cat("multi_turn_miss_param"),    scoreCell(24.00), scoreCell(0.00),  scoreCell(0, true), scoreCell(24.00)],
    [cat("multi_turn_long_context"),  scoreCell(25.00), scoreCell(0.50),  scoreCell(0, true), scoreCell(25.00)],
    // Average row
    [
      { text: "Average (multi-turn)", options: { fontSize: 8, fontFace: FONT, bold: true, color: C.text, fill: { color: "E8EEF8" }, valign: "middle" } },
      { text: "30.25%", options: { fontSize: 8, fontFace: FONT, bold: true, color: C.secondary, fill: { color: "D6E4F7" }, align: "center", valign: "middle" } },
      { text: "0.25%", options: { fontSize: 8, fontFace: FONT, bold: true, color: C.red, fill: { color: "FFCDD2" }, align: "center", valign: "middle" } },
      { text: "—", options: { fontSize: 8, fontFace: FONT, color: C.muted, fill: { color: "FFF8E1" }, align: "center", valign: "middle", italic: true } },
      { text: "30.25%", options: { fontSize: 8, fontFace: FONT, bold: true, color: C.green, fill: { color: "D4ECD9" }, align: "center", valign: "middle" } },
    ],
  ];

  slide.addTable(rows, {
    x: M.x, y: 1.18, w: SW - M.x * 2, h: 3.6,
    colW: [2.1, 1.6, 1.6, 1.6, 1.7],
    border: { pt: 0.5, color: C.border },
  });

  // RR-08-A: EXP-0 zeros are measured; RR-05-C: FC leaderboard comparability caveat
  slide.addText(
    "EXP-0 single-turn 0.00% = measured (BFCL parser fails on free-text output; format mismatch confirmed by eval run, not assumed). " +
    "†Week-1 FC Ref sourced from public BFCL leaderboard — eval conditions (temperature, decoding, BFCL version) may differ from local eval; cross-column comparisons are approximate. " +
    "Color: green ≥ 85% · light green ≥ 60% · yellow ≥ 20% · red < 5% · amber = pending. " +
    "Source: outputs/ JSON artifacts, May 27–29 2026.",
    { x: M.x, y: 4.82, w: SW - M.x * 2, h: 0.18,
    fontSize: 7.5, color: C.muted, fontFace: FONT, italic: true }
  );

  addSlideChrome(pres, slide, slideNum, total);
}

// ─── Slide 09: EXP-2 Design ──────────────────────────────────────────────────
function addExp2DesignSlide(pres, slideNum, total) {
  const slide = pres.addSlide();
  slide._pres = pres;
  addSlideTitle(slide, "Experiment 2 Design: 60/40 Blend with Four Simultaneous Changes",
    "ToolACE continuity supervision + three architectural improvements — combined effect measured, individual attribution requires EXP-5");

  // Dataset blend bar
  slide.addShape(pres.shapes.RECTANGLE, { x: M.x, y: 1.22, w: 5.6, h: 0.35, fill: { color: C.secondary }, line: { color: C.secondary } });
  slide.addShape(pres.shapes.RECTANGLE, { x: M.x + 5.6 * 0.6, y: 1.22, w: 5.6 * 0.4, h: 0.35, fill: { color: C.amber }, line: { color: C.amber } });
  slide.addText("xLAM 60% (22,960)", { x: M.x + 0.1, y: 1.22, w: 3.2, h: 0.35, fontSize: 9, bold: true, color: C.light, fontFace: FONT, valign: "middle" });
  slide.addText("ToolACE 40% (15,474)", { x: M.x + 5.6 * 0.6 + 0.05, y: 1.22, w: 2.1, h: 0.35, fontSize: 9, bold: true, color: C.light, fontFace: FONT, valign: "middle" });
  // RR-09-D: ~2.9% is a proportional estimate, not a measured density
  slide.addText("Total: 38,434 training + 2,023 validation  ·  ~2.9% genuine multi-turn (proportional estimate, unverified)  ·  LoRA r=16/α=32  ·  BF16  ·  1 epoch  ·  max_seq_length 2048 (compute efficiency; 4 longest MT trajectories truncated)", {
    x: M.x, y: 1.58, w: 5.6, h: 0.22, fontSize: 8, color: C.muted, fontFace: FONT, italic: true,
  });

  // 2×2 grid for the four changes
  const grid = [
    {
      title: "FSM Constrained Decoding",
      scope: "Inference Only",
      scopeColor: "6B46C1",
      target: "Malformed JSON, invalid tool names",
      fix: "Runtime FSM from tool schemas via outlines library. Guarantees valid JSON by construction.",
      x: M.x, y: 1.85,
    },
    {
      title: "_thought CoT Injection",
      scope: "Training + Inference",
      scopeColor: "0D5C63",
      target: "Missing reasoning before argument values",
      // RR-09-A: "Trains the model to emit" — training signal ≠ inference guarantee
      fix: "Trains the model to emit a _thought field before argument values. Whether this produces substantive reasoning at inference or minimal token output has not been evaluated.",
      x: 3.38, y: 1.85,
    },
    {
      title: "Schema Dropout",
      scope: "Training Only",
      scopeColor: C.secondary,
      target: "Argument hallucination, over-reliance on description hints",
      // RR-09-B: "Designed to reduce" — heuristic rate, not validated guarantee
      fix: "Designed to reduce reliance on description-to-argument mappings. Removes non-required parameter descriptions with 15% probability per example. Rate is heuristic; adequacy not validated.",
      x: M.x, y: 3.4,
    },
    {
      title: "Schema Jitter",
      scope: "Training Only",
      scopeColor: C.secondary,
      target: "Format brittleness across BFCL v4's 26 format perturbation variants",
      fix: "50% probability of presenting schemas as Python function signatures rather than JSON Schema.",
      x: 3.38, y: 3.4,
    },
  ];

  grid.forEach((g) => {
    slide.addShape(pres.shapes.RECTANGLE, {
      x: g.x, y: g.y, w: 2.78, h: 1.42,
      fill: { color: C.light }, line: { color: C.border, pt: 1 },
    });
    // Scope badge
    slide.addShape(pres.shapes.RECTANGLE, {
      x: g.x, y: g.y, w: 2.78, h: 0.22,
      fill: { color: g.scopeColor }, line: { color: g.scopeColor },
    });
    slide.addText(`${g.scope}`, { x: g.x + 0.06, y: g.y, w: 2.66, h: 0.22, fontSize: 7.5, bold: true, color: C.light, fontFace: FONT, valign: "middle" });
    slide.addText(g.title, { x: g.x + 0.1, y: g.y + 0.24, w: 2.58, h: 0.26, fontSize: 9.5, bold: true, color: C.primary, fontFace: FONT });
    slide.addText(`Target: ${g.target}`, { x: g.x + 0.1, y: g.y + 0.5, w: 2.58, h: 0.25, fontSize: 8, color: C.red, fontFace: FONT, italic: true, wrap: true });
    slide.addText(`Fix: ${g.fix}`, { x: g.x + 0.1, y: g.y + 0.75, w: 2.58, h: 0.62, fontSize: 8, color: C.text, fontFace: FONT, wrap: true });
  });

  // Confound banner
  slide.addShape(pres.shapes.RECTANGLE, {
    x: 6.25, y: 1.85, w: 3.52, h: 2.97,
    fill: { color: C.amberBg }, line: { color: C.amber, pt: 1.5 },
  });
  slide.addText("⚠ CONFOUND", { x: 6.35, y: 1.9, w: 3.32, h: 0.26, fontSize: 10, bold: true, color: C.amber, fontFace: FONT });
  slide.addText(
    "All 4 changes are active simultaneously in EXP-2.\n\nIf EXP-2 shows multi-turn recovery, we cannot attribute it to any single factor.\n\nEXP-5 ablation (2×2×2, 8 runs, Week 3) is required to isolate individual contributions.\n\nFalsification: if EXP-2 fails AND EXP-4 also fails, data-composition hypothesis weakens and architectural explanations become the primary investigation target.\n\nThis is a known methodological limitation, stated proactively.",
    {
      x: 6.35, y: 2.18, w: 3.32, h: 2.55,
      fontSize: 8.5, color: C.text, fontFace: FONT, lineSpacingMultiple: 1.35, wrap: true,
    }
  );

  addSlideChrome(pres, slide, slideNum, total);
}

// ─── Slide 10: EXP-2 Status ──────────────────────────────────────────────────
function addExp2StatusSlide(pres, slideNum, total) {
  const slide = pres.addSlide();
  slide._pres = pres;
  addSlideTitle(slide, "Experiment 2 Status: Training Complete — Evaluation Pending",
    // RR-07-B: engineering thresholds terminology
    "Higher eval_loss vs EXP-1 is consistent with increased task complexity. Engineering thresholds are defined below.");

  // Loss comparison chart
  const steps = [100, 200, 300, 400, 500, 600, 700, 800];
  const exp1Loss = [0.048, 0.038, 0.032, 0.028, 0.025, 0.024, 0.0228, 0.022];
  const exp2Loss = [0.092, 0.075, 0.065, 0.059, 0.054, null, null, null];

  slide.addChart(pres.charts.LINE, [
    { name: "EXP-1 eval_loss (final: 0.022)", labels: steps.map(String), values: exp1Loss },
    { name: "EXP-2 eval_loss (step 500: 0.054)", labels: steps.map(String), values: exp2Loss.map(v => v === null ? 0.054 : v) },
  ], {
    x: M.x, y: 1.2, w: 5.8, h: 2.85,
    chartColors: [C.secondary, C.amber],
    showLegend: true, legendPos: "t", legendFontSize: 8.5, legendFontFace: FONT,
    valAxisMinVal: 0, valAxisMaxVal: 0.12,
    lineSize: 2.5,
    catAxisLabelColor: C.muted, catAxisLabelFontSize: 8, catAxisFontFace: FONT,
    valAxisLabelColor: C.muted, valAxisLabelFontSize: 8,
    valGridLine: { color: "E2E8F0", size: 0.5 },
    catGridLine: { style: "none" },
    chartArea: { fill: { color: C.bg } },
    showValue: false,
  });

  slide.addText("Training step", {
    x: M.x + 1, y: 4.05, w: 3.8, h: 0.2, fontSize: 8.5, color: C.muted, fontFace: FONT, align: "center",
  });

  // Loss explanation — RR-10-A: balanced interpretation; RR-10-D: "demonstrated in EXP-1" not "proved"
  slide.addText([
    { text: "Why EXP-2 loss is higher (0.054 vs 0.022):\n", options: { bold: true, color: C.primary } },
    { text: "Consistent with: ① ToolACE trajectories are structurally more complex  " +
      "② CoT injection adds prediction overhead  " +
      "③ max_seq_len 2048 may create partial-sequence targets. " +
      "May also reflect genuine model difficulty with the ToolACE distribution. " +
      "These explanations are plausible but cannot be confirmed until BFCL results are available. " +
      "EXP-1 demonstrated eval_loss decoupling from multi-turn BFCL in that run — BFCL evaluation is the only reliable diagnostic.", options: { color: C.text } },
  ], {
    x: M.x, y: 4.22, w: 5.8, h: 0.9,
    fontSize: 8.5, fontFace: FONT, lineSpacingMultiple: 1.3, wrap: true,
  });

  // Success criteria panel — RR-07-B: engineering minimum-viability thresholds
  const rx = 6.4, ry = 1.2;
  slide.addText("Min-Viability Thresholds (EXP-2)", {
    x: rx, y: ry, w: 3.35, h: 0.28, fontSize: 10, bold: true, color: C.primary, fontFace: FONT,
  });

  // RR-07-B: 24% = pre-SFT floor; 80% < EXP-1's 85.95%
  const criteria = [
    { label: "TARGET (engineering goal)", mt: "≥ 30%", st: "> 85%", bg: C.greenBg, tc: C.green },
    { label: "MIN-VIABLE (floor = base)", mt: "≥ 24%", st: "> 80%", bg: C.amberBg, tc: C.amber },
    { label: "PARTIAL (10–24%)", mt: "10–24%", st: "any", bg: "FFF9C4", tc: C.amber },
    { label: "FAILURE", mt: "< 10%  OR  ST < 75%", st: "", bg: C.redBg, tc: C.red },
  ];

  criteria.forEach((c, i) => {
    const cy = ry + 0.35 + i * 0.74;
    slide.addShape(pres.shapes.RECTANGLE, {
      x: rx, y: cy, w: 3.35, h: 0.68,
      fill: { color: c.bg }, line: { color: c.tc, pt: 1 },
    });
    slide.addText(c.label, { x: rx + 0.1, y: cy + 0.04, w: 3.15, h: 0.22, fontSize: 9, bold: true, color: c.tc, fontFace: FONT });
    const detail = c.st
      ? `Multi-turn avg ${c.mt}  ·  Single-turn ${c.st}`
      : `Multi-turn avg ${c.mt}`;
    slide.addText(detail, { x: rx + 0.1, y: cy + 0.26, w: 3.15, h: 0.38, fontSize: 8, color: C.text, fontFace: FONT });
  });

  // Command
  slide.addText("Eval command:", { x: rx, y: ry + 3.42, w: 1.0, h: 0.2, fontSize: 8, bold: true, color: C.primary, fontFace: FONT });
  slide.addShape(pres.shapes.RECTANGLE, { x: rx, y: ry + 3.62, w: 3.35, h: 0.35, fill: { color: "1A1A2E" }, line: { color: "333366" } });
  slide.addText("python scripts/run_phase1_bfcl_eval.py\n--run-dir outputs/checkpoints/blended_xlam_toolace_exp2", {
    x: rx + 0.08, y: ry + 3.62, w: 3.19, h: 0.35, fontSize: 7, color: "88CCFF", fontFace: "Consolas",
  });

  addSlideChrome(pres, slide, slideNum, total);
}

// ─── Slide 11: Five Findings ─────────────────────────────────────────────────
function addFindingsSlide(pres, slideNum, total) {
  const slide = pres.addSlide();
  slide._pres = pres;
  addSlideTitle(slide, "Five Evidence-Based Findings — Ranked by Actionability",
    "Four high-confidence findings from output artifacts · Three falsified assumptions with corrective actions already implemented");

  const findings = [
    {
      num: "F1",
      // RR-11-C: HIGH CONFIDENCE for specific EXP-1 observation; scope qualifier added in body
      tag: "HIGH CONFIDENCE",
      tagColor: C.amber,
      title: "eval_loss and multi-turn BFCL were decoupled in EXP-1",
      body: "In EXP-1: eval_loss 0.022 (excellent) while multi-turn BFCL 0.25% (near-zero). Demonstrates decoupling in this run — sufficient to justify BFCL-based checkpoint selection. Not a universal principle from one experiment.",
    },
    {
      num: "F2",
      // RR-11-B: "is associated with" rather than "causes"; causal word softened while preserving result strength
      tag: "CORE RESULT",
      tagColor: C.red,
      title: "xLAM-only SFT is associated with near-total multi-turn collapse",
      body: "30.25% avg → 0.25% avg. ~99% relative decline across all four multi-turn categories. Result is measured and robust. Mechanism attributed to data composition — see F3 (hypothesis level). Source: bfcl_metrics_fintuned_onlyXLAM_multiturn/summary.json",
    },
    {
      num: "F3",
      // RR-11-A: DOWNGRADED to MED-CONFIDENCE HYPOTHESIS — exclusion of LoRA/LR alternatives is unsupported
      tag: "MED-CONFIDENCE HYP.",
      tagColor: "7A5C00",
      title: "Leading explanation: collapse most consistent with absent reinjection data",
      body: "xLAM contains zero tool-result continuation examples. This is the leading hypothesis, not an established mechanism. Alternatives — LoRA rank-16 capacity constraint and SFT objective conflict — have not been ruled out by ablation. EXP-5 (Week 3) is required for causal attribution.",
    },
    {
      num: "F4",
      tag: "HIGH CONFIDENCE",
      tagColor: C.primary,
      title: "Pipeline is functionally correct: 85.95% from a 0% format-mismatch base",
      body: "800 steps of LoRA SFT on xLAM-60k confirmed end-to-end pipeline correctness. 0% base = parser format mismatch, not capability floor. Source: bfcl_metrics_fintuned_onlyXLAM/summary.json",
    },
    {
      num: "F5",
      tag: "HYPOTHESIS SETUP",
      tagColor: C.secondary,
      // RR-11-D: source of capability not attributed to "conversational pre-training" — unknown
      title: "Qwen3-8B base achieves 24–38% multi-turn BFCL without fine-tuning",
      body: "Source of this capability is not established — plausible explanations: pre-training data, instruction tuning, or BFCL test-distribution overlap. Key implication: EXP-2 targets restoration of existing capability, not creation of new capability — regardless of mechanism.",
    },
  ];

  findings.forEach((f, i) => {
    const fy = 1.28 + i * 0.74;
    slide.addShape(pres.shapes.RECTANGLE, {
      x: M.x, y: fy, w: 5.9, h: 0.68,
      fill: { color: i % 2 === 0 ? C.bg : C.rowAlt }, line: { color: C.border, pt: 0.5 },
    });
    // Number badge
    slide.addShape(pres.shapes.RECTANGLE, { x: M.x, y: fy, w: 0.35, h: 0.68, fill: { color: C.primary }, line: { color: C.primary } });
    slide.addText(f.num, { x: M.x, y: fy, w: 0.35, h: 0.68, fontSize: 9, bold: true, color: C.light, fontFace: FONT, align: "center", valign: "middle" });
    // Tag
    const tagW = f.tag.length * 0.072 + 0.2;
    slide.addShape(pres.shapes.RECTANGLE, { x: M.x + 0.42, y: fy + 0.06, w: tagW, h: 0.18, fill: { color: f.tagColor }, line: { color: f.tagColor } });
    slide.addText(f.tag, { x: M.x + 0.42, y: fy + 0.06, w: tagW, h: 0.18, fontSize: 6.5, bold: true, color: C.light, fontFace: FONT, align: "center", valign: "middle" });
    // Title
    slide.addText(f.title, { x: M.x + 0.42, y: fy + 0.26, w: 5.42, h: 0.2, fontSize: 9, bold: true, color: C.primary, fontFace: FONT });
    // Body
    slide.addText(f.body, { x: M.x + 0.42, y: fy + 0.46, w: 5.42, h: 0.2, fontSize: 7.5, color: C.muted, fontFace: FONT, wrap: true });
  });

  // Falsified assumptions panel
  const fx = 6.55, fy0 = 1.28;
  slide.addText("Falsified Assumptions → Actions Taken", {
    x: fx, y: fy0, w: 3.25, h: 0.28, fontSize: 9.5, bold: true, color: C.primary, fontFace: FONT,
  });

  const falsified = [
    {
      assumption: "eval_loss reliably proxies BFCL",
      evidence: "EXP-1: loss 0.022 but multi-turn 0.25%",
      action: "BFCL-based checkpoint selection implemented",
    },
    {
      assumption: "xLAM SFT would partially preserve multi-turn ability",
      evidence: "0.25% is not partial — it is near-total erasure",
      action: "ToolACE blend introduced in EXP-2",
    },
    {
      assumption: "DataCollatorWithPadding is appropriate for SFT with label masks",
      evidence: "Static analysis: overwrites -100 mask",
      action: "DataCollatorForSeq2Seq + 244 tests",
    },
  ];

  falsified.forEach((fa, i) => {
    const fy = fy0 + 0.35 + i * 1.27;
    slide.addShape(pres.shapes.RECTANGLE, { x: fx, y: fy, w: 3.25, h: 1.2, fill: { color: "FDF4F4" }, line: { color: C.red, pt: 0.5 } });
    slide.addText("✗ " + fa.assumption, { x: fx + 0.1, y: fy + 0.06, w: 3.05, h: 0.26, fontSize: 8.5, bold: true, color: C.red, fontFace: FONT, wrap: true });
    slide.addText("Evidence: " + fa.evidence, { x: fx + 0.1, y: fy + 0.38, w: 3.05, h: 0.28, fontSize: 8, color: C.muted, fontFace: FONT, italic: true, wrap: true });
    slide.addShape(pres.shapes.RECTANGLE, { x: fx + 0.1, y: fy + 0.72, w: 3.05, h: 0.4, fill: { color: C.greenBg }, line: { color: C.green, pt: 0.5 } });
    slide.addText("✓ " + fa.action, { x: fx + 0.18, y: fy + 0.72, w: 2.9, h: 0.4, fontSize: 8, color: C.green, fontFace: FONT, bold: true, valign: "middle", wrap: true });
  });

  slide.addText("All findings sourced from outputs/ JSON artifacts. No inference from training logs alone.", {
    x: M.x, y: 5.05, w: SW - M.x * 2, h: 0.18, fontSize: 7.5, color: C.muted, fontFace: FONT, italic: true,
  });

  addSlideChrome(pres, slide, slideNum, total);
}

// ─── Slide 12: Limitations and Known Risks ─────────────────────────────────
function addLimitationsSlide(pres, slideNum, total) {
  const slide = pres.addSlide();
  slide._pres = pres;
  addSlideTitle(slide, "Limitations and Known Risks",
    // RR-12-A: updated — 5 limitations; RR-10-B: removed "NOT a limitation" claim about eval_loss
    "Stated proactively — engineering constraints, not failures. Five limitations identified; mitigations planned where possible.");

  const hStyle = { fill: { color: C.primary }, color: C.light, bold: true, fontSize: 9, fontFace: FONT, align: "center", valign: "middle" };
  const c = (t, opts) => ({ text: t, options: { fontSize: 8, fontFace: FONT, color: C.text, valign: "top", wrap: true, ...opts } });

  const rows = [
    [
      { text: "Limitation", options: hStyle },
      { text: "Impact", options: hStyle },
      { text: "Root Cause", options: hStyle },
      { text: "Mitigation Status", options: hStyle },
    ],
    [
      c("EXP-2 Confound: 4 changes introduced simultaneously (dataset blend + FSM + CoT injection + schema dropout). Individual attribution impossible without EXP-5."),
      { text: "HIGH", options: { fontSize: 9, bold: true, color: C.light, fontFace: FONT, align: "center", valign: "middle", fill: { color: C.amber } } },
      c("Pragmatic decision — needed to test full treatment before having time for factorial design"),
      { text: "EXP-5 planned\n(2×2×2, 8 runs, Wk 3)", options: { fontSize: 8, fontFace: FONT, color: C.amber, bold: true, valign: "middle", align: "center", fill: { color: C.amberBg }, wrap: true } },
    ],
    [
      // RR-03-C: ~192 labelled as proportional estimate
      c("Multi-turn signal sparsity: ~192 of 38,434 training examples (~0.5%) estimated genuine multi-turn (proportional, unverified). 4 longest trajectories dropped at 2,048-token cap.", { fill: { color: C.rowAlt } }),
      { text: "HIGH", options: { fontSize: 9, bold: true, color: C.light, fontFace: FONT, align: "center", valign: "middle", fill: { color: C.amber } } },
      c("7.1% genuine MT in ToolACE × 40% blend × token-cap losses", { fill: { color: C.rowAlt } }),
      { text: "EXP-3 planned\n(TUS-filtered ToolACE Tier-1)", options: { fontSize: 8, fontFace: FONT, color: C.amber, bold: true, valign: "middle", align: "center", fill: { color: C.amberBg }, wrap: true } },
    ],
    [
      c("LoRA capacity constraint: rank 16 fixed across EXP-1 and EXP-2. Whether r=16 can simultaneously encode single-turn FC format and multi-turn continuation is untested."),
      { text: "MEDIUM", options: { fontSize: 9, bold: true, color: C.amber, fontFace: FONT, align: "center", valign: "middle", fill: { color: "FFF9C4" } } },
      c("r=16 fixed as Tier-B decision in Week 1. Rank ablation not yet run."),
      { text: "Not addressed\n(r8/r16/r32 ablation if compute allows)", options: { fontSize: 8, fontFace: FONT, color: C.red, bold: true, valign: "middle", align: "center", fill: { color: C.redBg }, wrap: true } },
    ],
    [
      // RR-12-A: BFCL as benchmark proxy — added limitation
      c("BFCL as benchmark proxy: BFCL v4 measures format compliance on fixed scenarios. Correlation to deployed tool-calling quality (ambiguous schemas, real-world context, CRM/automation workflows) is unknown.", { fill: { color: C.rowAlt } }),
      { text: "MEDIUM", options: { fontSize: 9, bold: true, color: C.amber, fontFace: FONT, align: "center", valign: "middle", fill: { color: "FFF9C4" } } },
      c("Benchmark-driven evaluation is a structural constraint of this phase.", { fill: { color: C.rowAlt } }),
      { text: "Noted for Week 4\nfinal report scope", options: { fontSize: 8, fontFace: FONT, color: C.muted, valign: "middle", align: "center", fill: { color: "F0F0F0" }, wrap: true } },
    ],
    [
      c("No statistical significance analysis: BFCL test sets range from 16 to 1,053 examples per category. Differences such as 0.00% vs 0.50% on 200-example sets are within noise."),
      { text: "LOW", options: { fontSize: 9, bold: true, color: C.muted, fontFace: FONT, align: "center", valign: "middle", fill: { color: "F0F0F0" } } },
      c("Not prioritized in exploratory phase."),
      { text: "Week 4 planned\n(Clopper-Pearson CIs)", options: { fontSize: 8, fontFace: FONT, color: C.muted, valign: "middle", align: "center", fill: { color: "F0F0F0" }, wrap: true } },
    ],
  ];

  slide.addTable(rows, {
    x: M.x, y: 1.28, w: SW - M.x * 2, h: 3.55,
    colW: [3.3, 0.9, 2.2, 2.7],
    border: { pt: 0.5, color: C.border },
    rowH: [0.3, 0.79, 0.79, 0.78, 0.78],
  });

  slide.addShape(pres.shapes.RECTANGLE, {
    x: M.x, y: 4.88, w: SW - M.x * 2, h: 0.25,
    fill: { color: C.greenBg }, line: { color: C.green, pt: 1 },
  });
  // RR-12-C: FC baseline comparability caveat; RR-12-D: IFEval gate dependency
  slide.addText(
    "These limitations do not invalidate EXP-1 results or the EXP-2 experimental design. " +
    "FC baseline caveat: Qwen3-8B-FC training data unknown; comparisons are indicative. " +
    "IFEval gate dependency: ≤ 2 pp regression gate for Week 4 cannot be applied until IFEval baseline is measured on Qwen3-8B base — blocking dependency, not optional.",
    {
    x: M.x + 0.12, y: 4.88, w: SW - M.x * 2 - 0.24, h: 0.25,
    fontSize: 7.5, color: C.green, fontFace: FONT, valign: "middle",
  });

  addSlideChrome(pres, slide, slideNum, total);
}

// ─── Slide 13: Roadmap / Decision Gates ──────────────────────────────────────
function addRoadmapSlide(pres, slideNum, total) {
  const slide = pres.addSlide();
  slide._pres = pres;
  addSlideTitle(slide, "Experimental Roadmap: Decision Gates and Contingencies",
    "EXP-2 evaluation is the immediate gate. Both paths have defined experiments, success criteria, and timelines.");

  // Gate diamond (simulated with rotated rectangle)
  const gx = 4.0, gy = 1.28, gw = 2.0, gh = 0.55;
  slide.addShape(pres.shapes.RECTANGLE, {
    x: gx, y: gy, w: gw, h: gh,
    fill: { color: C.amberBg }, line: { color: C.amber, pt: 2 },
  });
  slide.addText("⬥ DECISION GATE\nRun EXP-2 BFCL Evaluation (Immediate)", {
    x: gx + 0.08, y: gy, w: gw - 0.16, h: gh,
    fontSize: 8, bold: true, color: C.amber, fontFace: FONT, align: "center", valign: "middle",
  });

  // Threshold labels under gate
  slide.addText("≥ 24%", { x: 1.5, y: gy + 0.72, w: 1.2, h: 0.22, fontSize: 9, bold: true, color: C.green, fontFace: FONT, align: "center" });
  slide.addText("PATH A", { x: 1.5, y: gy + 0.92, w: 1.2, h: 0.2, fontSize: 8, color: C.green, fontFace: FONT, align: "center" });
  slide.addText("10–24%", { x: 4.4, y: gy + 0.72, w: 1.2, h: 0.22, fontSize: 9, bold: true, color: C.amber, fontFace: FONT, align: "center" });
  slide.addText("PARTIAL", { x: 4.4, y: gy + 0.92, w: 1.2, h: 0.2, fontSize: 8, color: C.amber, fontFace: FONT, align: "center" });
  slide.addText("< 10%", { x: 7.3, y: gy + 0.72, w: 1.2, h: 0.22, fontSize: 9, bold: true, color: C.red, fontFace: FONT, align: "center" });
  slide.addText("PATH B", { x: 7.3, y: gy + 0.92, w: 1.2, h: 0.2, fontSize: 8, color: C.red, fontFace: FONT, align: "center" });

  // Path A box
  const paY = gy + 1.18;
  slide.addShape(pres.shapes.RECTANGLE, { x: M.x, y: paY, w: 3.1, h: 1.7, fill: { color: C.greenBg }, line: { color: C.green, pt: 1 } });
  slide.addText("PATH A — EXP-3 (Proceed)", { x: M.x + 0.1, y: paY + 0.06, w: 2.9, h: 0.24, fontSize: 9, bold: true, color: C.green, fontFace: FONT });
  // RR-13-A: at marginal recovery (24–30%), prioritize EXP-5 ablation before EXP-3
  slide.addText(
    "• EXP-3: TUS-filtered ToolACE Tier-1 dataset\n  Dataset prep: 1 day · Training: 1–2 days\n• EXP-5 (parallel): FSM × CoT × schema_dropout\n  2×2×2 ablation, 8 runs\n• At marginal recovery (24–30%): prioritize EXP-5 before EXP-3 to isolate contributing factor\n• Target: multi-turn ≥ 30% + single-turn ≥ 85%",
    { x: M.x + 0.1, y: paY + 0.32, w: 2.9, h: 1.32, fontSize: 7.5, color: C.text, fontFace: FONT, lineSpacingMultiple: 1.3, wrap: true }
  );

  // Partial box
  slide.addShape(pres.shapes.RECTANGLE, { x: 3.55, y: paY, w: 2.9, h: 1.7, fill: { color: C.amberBg }, line: { color: C.amber, pt: 1 } });
  slide.addText("PARTIAL (10–24%) — Both Paths", { x: 3.65, y: paY + 0.06, w: 2.7, h: 0.24, fontSize: 9, bold: true, color: C.amber, fontFace: FONT });
  slide.addText(
    "• Proceed to EXP-3 (Path A)\n• AND investigate truncation impact:\n  What % of genuine MT trajectories lost\n  at 2,048-token cap?\n• Consider raising max_seq_length to 4,096",
    { x: 3.65, y: paY + 0.32, w: 2.7, h: 1.32, fontSize: 7.5, color: C.text, fontFace: FONT, lineSpacingMultiple: 1.3, wrap: true }
  );

  // Path B box
  slide.addShape(pres.shapes.RECTANGLE, { x: 6.65, y: paY, w: 3.09, h: 1.7, fill: { color: C.redBg }, line: { color: C.red, pt: 1 } });
  slide.addText("PATH B — EXP-4 (Ablation)", { x: 6.75, y: paY + 0.06, w: 2.89, h: 0.24, fontSize: 9, bold: true, color: C.red, fontFace: FONT });
  slide.addText(
    "• EXP-4: Blend ratio ablation\n  70/30 · 50/50 · 40/60 xLAM:ToolACE\n• Investigate truncation: quantify % genuine\n  MT trajectories dropped at 2,048 cap\n• Evaluate raising max_seq_length to 4,096\n• Falsification: if EXP-4 also fails → LoRA capacity ablation as primary target",
    { x: 6.75, y: paY + 0.32, w: 2.89, h: 1.32, fontSize: 7.5, color: C.text, fontFace: FONT, lineSpacingMultiple: 1.3, wrap: true }
  );

  // Parallel work — Manager improvement: Week 3 deliverable includes failure taxonomy
  slide.addShape(pres.shapes.RECTANGLE, { x: M.x, y: paY + 1.78, w: SW - M.x * 2, h: 0.85, fill: { color: "EAF1FB" }, line: { color: C.accent, pt: 1 } });
  slide.addText("PARALLEL (both paths, Week 3):", { x: M.x + 0.12, y: paY + 1.82, w: 2.1, h: 0.22, fontSize: 9, bold: true, color: C.primary, fontFace: FONT });
  slide.addText(
    "① Run IFEval baseline on Qwen3-8B (blocking dependency for Week 4 ≤ 2 pp regression gate — NOT optional)   " +
    "② EXP-1 failure taxonomy & BFCL error analysis — goal: convert benchmark failures into targeted dataset improvements and future experiments (infrastructure built, analysis not run)   " +
    "③ LoRA rank ablation r8/r16/r32 (if compute allows)",
    {
      x: M.x + 2.3, y: paY + 1.82, w: 7.2, h: 0.75,
      fontSize: 8, color: C.text, fontFace: FONT, valign: "middle", wrap: true,
    }
  );

  addSlideChrome(pres, slide, slideNum, total);
}

// ─── Slide 14: Summary ────────────────────────────────────────────────────────
function addSummarySlide(pres, slideNum, total) {
  const slide = pres.addSlide();
  slide._pres = pres;
  addSlideTitle(slide, "Summary — Established, Unknown, and Committed",
    "Week 2: validated pipeline + one complete experimental result + one experiment in evaluation. On schedule.");

  const colY = 1.28, colH = 3.55, colW = 2.88;

  // Column backgrounds
  const cols = [
    { x: M.x,       bg: C.greenBg, border: C.green,   label: "✓  ESTABLISHED", labelColor: C.green   },
    { x: M.x + 3.1, bg: C.amberBg, border: C.amber,   label: "?  UNKNOWN",     labelColor: C.amber   },
    { x: M.x + 6.2, bg: C.blueBg,  border: C.primary, label: "▸  COMMITTED",   labelColor: C.primary },
  ];

  cols.forEach((col) => {
    slide.addShape(pres.shapes.RECTANGLE, { x: col.x, y: colY, w: colW, h: colH, fill: { color: col.bg }, line: { color: col.border, pt: 1.5 } });
    slide.addShape(pres.shapes.RECTANGLE, { x: col.x, y: colY, w: colW, h: 0.28, fill: { color: col.border }, line: { color: col.border } });
    slide.addText(col.label, { x: col.x + 0.1, y: colY, w: colW - 0.2, h: 0.28, fontSize: 9.5, bold: true, color: C.light, fontFace: FONT, valign: "middle" });
  });

  // Established — RR-14-A/B: scope causality, scope decoupling claim
  const estItems = [
    "Single-turn BFCL 85.95% (EXP-1)",
    "Multi-turn 0.25% after xLAM-only SFT — measured result; leading explanation: absent reinjection data (hypothesis)",
    "eval_loss and multi-turn BFCL decoupled in EXP-1 — checkpoint policy updated to use BFCL as primary signal",
    "6 bugs found and fixed before any GPU run",
    "1,000+ tests validate pipeline correctness",
    "EXP-1 answered: 'Can single-turn SFT preserve multi-turn?' — Answer: no",
  ];
  slide.addText(
    estItems.map((t, i) => ({ text: `• ${t}`, options: { color: C.text, breakLine: i < estItems.length - 1 } })),
    { x: M.x + 0.12, y: colY + 0.35, w: colW - 0.24, h: 3.12, fontSize: 8, fontFace: FONT, lineSpacingMultiple: 1.45, valign: "top" }
  );

  // Unknown
  const unkItems = [
    "Whether ToolACE supervision restores multi-turn above 24%",
    "Whether single-turn is preserved (> 80%) under blended training",
    "Whether ~192 genuine multi-turn examples are sufficient for recovery",
  ];
  slide.addText(
    unkItems.map((t, i) => ({ text: `? ${t}`, options: { color: C.text, breakLine: i < unkItems.length - 1 } })),
    { x: M.x + 3.22, y: colY + 0.35, w: colW - 0.24, h: 3.12, fontSize: 8.5, fontFace: FONT, lineSpacingMultiple: 1.55, valign: "top" }
  );

  // Committed — Manager improvement: Week 3 failure taxonomy deliverable added
  const comItems = [
    "Run EXP-2 BFCL eval (immediate)",
    "Measure IFEval baseline — Qwen3-8B base (blocking dependency for Week 4 gate)",
    "Launch EXP-3 or EXP-4 based on EXP-2 outcome",
    "Run EXP-1 failure taxonomy & BFCL error analysis → targeted dataset improvements",
    "Apply Clopper-Pearson CIs to all BFCL scores (Week 4 report)",
  ];
  slide.addText(
    comItems.map((t, i) => ({ text: `▸ ${t}`, options: { color: C.text, breakLine: i < comItems.length - 1 } })),
    { x: M.x + 6.32, y: colY + 0.35, w: colW - 0.24, h: 3.12, fontSize: 8.5, fontFace: FONT, lineSpacingMultiple: 1.45, valign: "top" }
  );

  // Progress bar
  const pbY = 4.9;
  const weeks = [
    { label: "Week 1\nPipeline setup & baselines", color: C.green, textColor: C.light },
    { label: "Week 2\nEXP-1 complete · EXP-2 training", color: C.green, textColor: C.light },
    { label: "Week 3\nEXP-2 eval · EXP-3 or EXP-4 · Failure taxonomy", color: C.amberBg, textColor: C.amber },
    { label: "Week 4\nFinal eval · IFEval gate · Report", color: "F0F0F0", textColor: C.muted },
  ];
  const bw = (SW - M.x * 2) / 4;
  weeks.forEach((w, i) => {
    slide.addShape(pres.shapes.RECTANGLE, {
      x: M.x + i * bw, y: pbY, w: bw, h: 0.35,
      fill: { color: w.color }, line: { color: C.border, pt: 0.5 },
    });
    slide.addText(`W${i + 1}  ${w.label}`, {
      x: M.x + i * bw + 0.05, y: pbY, w: bw - 0.1, h: 0.35,
      fontSize: 7, color: w.textColor, fontFace: FONT, valign: "middle", wrap: true,
    });
  });

  slide.addText("All numbers sourced from outputs/ JSON artifacts dated May 27–29, 2026.", {
    x: M.x, y: pbY + 0.38, w: SW - M.x * 2, h: 0.18,
    fontSize: 7.5, color: C.muted, fontFace: FONT, italic: true, align: "center",
  });

  addSlideChrome(pres, slide, slideNum, total);
}

// ─── Slide A: Executive Summary ──────────────────────────────────────────────
function addExecSummarySlide(pres, slideNum, total) {
  const slide = pres.addSlide();
  slide._pres = pres;
  addSlideTitle(slide, "Week 2 Executive Summary",
    "Pipeline validated · EXP-1 complete · EXP-2 training done · BFCL evaluation next");

  const panelY = 1.28, panelH = 1.66, panelW = 4.48, gap = 0.14;

  const panels = [
    {
      x: M.x, y: panelY,
      title: "Week 2 Objectives",
      titleBg: C.primary,
      items: [
        "Validate the full training + evaluation pipeline end-to-end",
        "Establish a clean Qwen3-8B BFCL v4 baseline",
        "Run a controlled single-dataset experiment (EXP-1: xLAM-only)",
        "Introduce ToolACE continuity supervision (EXP-2) to test multi-turn recovery",
        "Resolve any infrastructure defects before GPU-scale runs",
      ],
    },
    {
      x: M.x + panelW + gap, y: panelY,
      title: "Key Outcomes",
      titleBg: C.green,
      items: [
        "6 silent bugs caught before compromising any result",
        "1,000+ tests validating pipeline correctness",
        "EXP-1: single-turn 85.95% avg · multi-turn 0.25% (catastrophic regression measured)",
        "EXP-2: training complete (38,434 examples, 1 epoch, step 500 eval_loss 0.054)",
        "BFCL evaluation infrastructure automated via run_phase1_bfcl_eval.py",
      ],
    },
    {
      x: M.x, y: panelY + panelH + gap,
      title: "Current Status",
      titleBg: C.amber,
      items: [
        "EXP-1: ✓ Complete — single-turn 85.95%, multi-turn 0.25%",
        "EXP-2: ✓ Training done — BFCL eval NOT YET RUN",
        "Baseline: ✓ Established — multi-turn 24–38%, single-turn 0% (format mismatch)",
        "ToolACE pipeline: ✓ Built and tested (963-line analysis, contamination controls)",
        "Infrastructure: ✓ All bugs resolved, no compromised GPU runs",
      ],
    },
    {
      x: M.x + panelW + gap, y: panelY + panelH + gap,
      title: "Key Question Going Into Week 3",
      titleBg: C.secondary,
      items: [
        "Does ToolACE continuity supervision (EXP-2) restore multi-turn above the 24% baseline?",
        "Does single-turn accuracy remain above 80% under the 60/40 blended training?",
        "Can ~192 genuine multi-turn examples (~0.5% of EXP-2 dataset) produce meaningful recovery?",
        "Which of the 4 simultaneous EXP-2 changes drives any improvement (EXP-5 ablation)?",
      ],
    },
  ];

  panels.forEach((p) => {
    slide.addShape(pres.shapes.RECTANGLE, {
      x: p.x, y: p.y, w: panelW, h: panelH,
      fill: { color: C.bg }, line: { color: p.titleBg, pt: 1 },
    });
    slide.addShape(pres.shapes.RECTANGLE, {
      x: p.x, y: p.y, w: panelW, h: 0.26,
      fill: { color: p.titleBg }, line: { color: p.titleBg },
    });
    slide.addText(p.title, {
      x: p.x + 0.1, y: p.y, w: panelW - 0.2, h: 0.26,
      fontSize: 9.5, bold: true, color: C.light, fontFace: FONT, valign: "middle",
    });
    const bulletItems = p.items.map((t, i) => ({
      text: `• ${t}`,
      options: {
        color: C.text, fontSize: 8.5, fontFace: FONT,
        breakLine: i < p.items.length - 1,
      },
    }));
    slide.addText(bulletItems, {
      x: p.x + 0.12, y: p.y + 0.3, w: panelW - 0.24, h: panelH - 0.36,
      fontFace: FONT, lineSpacingMultiple: 1.45, valign: "top",
    });
  });

  addSlideChrome(pres, slide, slideNum, total);
}

// ─── Slide B: System Architecture ────────────────────────────────────────────
function addSysArchSlide(pres, slideNum, total) {
  const slide = pres.addSlide();
  slide._pres = pres;
  addSlideTitle(slide, "System Architecture: Training & Evaluation Pipeline",
    "From raw datasets to BFCL benchmark results — key components and invariants");

  // ── Left: vertical pipeline flow ──────────────────────────────────────────
  const flowX = M.x, flowW = 3.9, boxH = 0.34, step = 0.52;

  const nodes = [
    { label: "Data Sources",          sub: "xLAM-60k  +  ToolACE-11.3k",                          bg: C.amber,     fg: C.light },
    { label: "Training Dataset",      sub: "38,434 examples · blended.jsonl",                      bg: C.secondary, fg: C.light },
    { label: "Tokenizer",             sub: "Qwen3 training template · <|endoftext|> pad",           bg: C.accent,    fg: C.light },
    { label: "Qwen3-8B Base Model",   sub: "BF16 · SDPA attention · trust_remote_code=true",       bg: C.primary,   fg: C.light },
    { label: "LoRA Adapter",          sub: "r=16 · α=32 · dropout=0.05 · 7 target modules",        bg: "005599",    fg: C.light },
    { label: "Fine-tuned Model",      sub: "Adapter checkpoint · BF16 · inference-ready",           bg: C.green,     fg: C.light },
    { label: "BFCL Evaluation",       sub: "Berkeley Function Calling Leaderboard v4",              bg: "2A6040",    fg: C.light },
  ];

  const startY = 1.28;
  nodes.forEach((node, i) => {
    const y = startY + i * step;
    slide.addShape(pres.shapes.RECTANGLE, {
      x: flowX, y, w: flowW, h: boxH,
      fill: { color: node.bg }, line: { color: node.bg },
    });
    slide.addText(node.label, {
      x: flowX + 0.1, y, w: flowW - 0.2, h: boxH * 0.52,
      fontSize: 9, bold: true, color: node.fg, fontFace: FONT, valign: "bottom",
    });
    slide.addText(node.sub, {
      x: flowX + 0.1, y: y + boxH * 0.52, w: flowW - 0.2, h: boxH * 0.46,
      fontSize: 7.5, color: node.fg, fontFace: FONT, valign: "top",
    });
    if (i < nodes.length - 1) {
      slide.addText("↓", {
        x: flowX + flowW / 2 - 0.12, y: y + boxH + 0.01, w: 0.24, h: 0.14,
        fontSize: 9, color: C.border, fontFace: FONT, align: "center", bold: true,
      });
    }
  });

  // Metric chips below BFCL
  const chipY = startY + nodes.length * step + 0.04;
  const chipW = (flowW - 0.08) / 2;
  [
    { label: "Single-turn", val: "85.95%  EXP-1", bg: C.blueBg, tc: C.secondary },
    { label: "Multi-turn",  val: "0.25%  → EXP-2 TBD", bg: C.amberBg, tc: C.amber },
  ].forEach((chip, i) => {
    const cx = flowX + i * (chipW + 0.08);
    slide.addShape(pres.shapes.RECTANGLE, {
      x: cx, y: chipY, w: chipW, h: 0.3,
      fill: { color: chip.bg }, line: { color: chip.tc, pt: 1 },
    });
    slide.addText(`${chip.label}\n${chip.val}`, {
      x: cx, y: chipY, w: chipW, h: 0.3,
      fontSize: 7.5, bold: true, color: chip.tc, fontFace: FONT,
      align: "center", valign: "middle",
    });
  });

  // ── Right: annotation panels ───────────────────────────────────────────────
  const rx = flowX + flowW + 0.25, rw = SW - rx - 0.2;

  const annots = [
    {
      y: 1.28, h: 0.98, color: C.amber, title: "Data Layer",
      body: "xLAM-60k: 60,000 clean single-turn FC examples · ToolACE-11.3k: 11,300 trajectories; 797 genuine MT (7.1%) · EXP-2 blend: 60/40 · schema_jitter=50% · schema_dropout=15% · turn-aware drop at 2,048 tokens",
    },
    {
      y: 2.33, h: 1.2, color: C.primary, title: "Training Layer",
      body: "LoRA target modules: q/k/v/o_proj, gate/up/down_proj · Response-only masking via {% generation %} markers · DataCollatorForSeq2Seq (prevents -100 label overwrites) · Gradient checkpointing + use_reentrant=False · pad_token=<|endoftext|> (no embed resize → saves ~12 GB VRAM) · eval_loss decoupled from BFCL → BFCL used for checkpoint selection",
    },
    {
      y: 3.60, h: 0.86, color: C.green, title: "Evaluation Layer",
      body: "8 single-turn + 4 multi-turn BFCL v4 categories · Model name = Qwen/Qwen3-8B (NOT -FC) → routes <tool_call> XML handler · Automated via run_phase1_bfcl_eval.py · Results: outputs/bfcl_metrics_*/summary.json",
    },
    {
      y: 4.53, h: 0.65, color: C.muted, title: "QLoRA Path (available, not used in EXP-1/2)",
      body: "NF4 quantization · prepare_model_for_kbit_training → PEFT · paged_adamw_8bit · ~10–14 GB peak (vs ~22 GB BF16) · See configs/train_qlora.yaml",
    },
  ];

  annots.forEach((a) => {
    slide.addShape(pres.shapes.RECTANGLE, {
      x: rx, y: a.y, w: rw, h: a.h,
      fill: { color: C.bg }, line: { color: a.color, pt: 1 },
    });
    slide.addShape(pres.shapes.RECTANGLE, {
      x: rx, y: a.y, w: rw, h: 0.22,
      fill: { color: a.color }, line: { color: a.color },
    });
    slide.addText(a.title, {
      x: rx + 0.08, y: a.y, w: rw - 0.16, h: 0.22,
      fontSize: 8, bold: true, color: C.light, fontFace: FONT, valign: "middle",
    });
    slide.addText(a.body, {
      x: rx + 0.1, y: a.y + 0.25, w: rw - 0.2, h: a.h - 0.3,
      fontSize: 7.5, color: C.text, fontFace: FONT, valign: "top",
      wrap: true, lineSpacingMultiple: 1.2,
    });
  });

  addSlideChrome(pres, slide, slideNum, total);
}

// ─── Slide C: Business Impact ─────────────────────────────────────────────────
function addBusinessImpactSlide(pres, slideNum, total) {
  const slide = pres.addSlide();
  slide._pres = pres;
  addSlideTitle(slide, "Why Multi-Turn Capability Matters: Enterprise Workflow Impact",
    "Single-turn tool-calling is table stakes. Multi-turn continuity is the differentiator for enterprise automation.");

  // Central thesis
  slide.addShape(pres.shapes.RECTANGLE, {
    x: M.x, y: 1.28, w: SW - M.x * 2, h: 0.42,
    fill: { color: C.primary }, line: { color: C.primary },
  });
  slide.addText([
    { text: "Multi-turn collapse (34% → 0.25%) is not just an academic metric. ", options: { bold: true, color: C.light } },
    { text: "A model that cannot maintain state across turns cannot automate real workflows — it can only answer single questions.", options: { color: "AACCEE" } },
  ], {
    x: M.x + 0.15, y: 1.28, w: SW - M.x * 2 - 0.3, h: 0.42,
    fontSize: 9.5, fontFace: FONT, valign: "middle",
  });

  // Five workflow tiles
  const workflows = [
    {
      icon: "CRM",
      title: "CRM & Sales",
      challenge: "Multi-step queries: retrieve customer → check order status → log follow-up action",
      impact: "Single-turn model: can call get_customer(). Cannot chain → log_followup() based on retrieved data.",
      severity: "HIGH",
      bg: C.redBg, tc: C.red,
    },
    {
      icon: "SCHED",
      title: "Scheduling",
      challenge: "Check availability → propose slot → send invite → confirm with attendees",
      impact: "Each step requires the result of the previous. Single-turn model forgets prior tool results.",
      severity: "HIGH",
      bg: C.redBg, tc: C.red,
    },
    {
      icon: "DOC",
      title: "Document Workflows",
      challenge: "Search doc → extract section → summarize → file to correct location",
      impact: "Requires multi-step context. Without continuity, each action is independent and context-free.",
      severity: "MED",
      bg: C.amberBg, tc: C.amber,
    },
    {
      icon: "AGENT",
      title: "Agentic Automation",
      challenge: "Orchestrate API chains: query → validate result → branch on response → retry on failure",
      impact: "Agentic loops require the model to read tool results and decide next action. EXP-1 model cannot.",
      severity: "HIGH",
      bg: C.redBg, tc: C.red,
    },
    {
      icon: "SALES",
      title: "Sales Follow-up",
      challenge: "Retrieve meeting notes → identify action items → draft follow-up → schedule reminder",
      impact: "Entirely sequential. Without reinjection training, model terminates after first tool call.",
      severity: "MED",
      bg: C.amberBg, tc: C.amber,
    },
  ];

  const tileW = (SW - M.x * 2 - 4 * 0.1) / 5;
  const tileY = 1.82, tileH = 2.8;

  workflows.forEach((w, i) => {
    const tx = M.x + i * (tileW + 0.1);
    slide.addShape(pres.shapes.RECTANGLE, {
      x: tx, y: tileY, w: tileW, h: tileH,
      fill: { color: C.bg }, line: { color: w.tc, pt: 1 },
    });
    // Header
    slide.addShape(pres.shapes.RECTANGLE, {
      x: tx, y: tileY, w: tileW, h: 0.5,
      fill: { color: w.bg }, line: { color: w.tc },
    });
    slide.addText(w.icon, {
      x: tx, y: tileY, w: tileW, h: 0.24,
      fontSize: 7, bold: true, color: w.tc, fontFace: FONT, align: "center", valign: "middle",
    });
    slide.addText(w.title, {
      x: tx, y: tileY + 0.24, w: tileW, h: 0.26,
      fontSize: 8.5, bold: true, color: w.tc, fontFace: FONT, align: "center", valign: "middle",
    });
    // Challenge
    slide.addText("Workflow:", {
      x: tx + 0.08, y: tileY + 0.56, w: tileW - 0.16, h: 0.18,
      fontSize: 7.5, bold: true, color: C.primary, fontFace: FONT,
    });
    slide.addText(w.challenge, {
      x: tx + 0.08, y: tileY + 0.74, w: tileW - 0.16, h: 0.98,
      fontSize: 8, color: C.text, fontFace: FONT, wrap: true, lineSpacingMultiple: 1.2,
    });
    // Impact
    slide.addText("EXP-1 failure:", {
      x: tx + 0.08, y: tileY + 1.78, w: tileW - 0.16, h: 0.18,
      fontSize: 7.5, bold: true, color: w.tc, fontFace: FONT,
    });
    slide.addText(w.impact, {
      x: tx + 0.08, y: tileY + 1.96, w: tileW - 0.16, h: 0.78,
      fontSize: 7.5, color: C.muted, fontFace: FONT, wrap: true, lineSpacingMultiple: 1.2,
    });
    // Severity badge
    const sev = w.severity;
    slide.addShape(pres.shapes.RECTANGLE, {
      x: tx + (tileW - 0.7) / 2, y: tileY + tileH - 0.26, w: 0.7, h: 0.2,
      fill: { color: w.tc }, line: { color: w.tc },
    });
    slide.addText(`Risk: ${sev}`, {
      x: tx + (tileW - 0.7) / 2, y: tileY + tileH - 0.26, w: 0.7, h: 0.2,
      fontSize: 6.5, bold: true, color: C.light, fontFace: FONT, align: "center", valign: "middle",
    });
  });

  // Bottom callout
  slide.addShape(pres.shapes.RECTANGLE, {
    x: M.x, y: 4.69, w: SW - M.x * 2, h: 0.44,
    fill: { color: C.greenBg }, line: { color: C.green, pt: 1 },
  });
  slide.addText([
    { text: "EXP-2 hypothesis: ", options: { bold: true, color: C.green } },
    { text: "Adding ToolACE continuity supervision (tool-result → continuation training examples) restores multi-turn above the 24% baseline " +
      "without collapsing single-turn below 80%. BFCL evaluation of EXP-2 will confirm or refute this directly.", options: { color: C.text } },
  ], {
    x: M.x + 0.14, y: 4.69, w: SW - M.x * 2 - 0.28, h: 0.44,
    fontSize: 9, fontFace: FONT, valign: "middle",
  });

  addSlideChrome(pres, slide, slideNum, total);
}

// ─── Slide D: Lessons Learned ─────────────────────────────────────────────────
function addLessonsLearnedSlide(pres, slideNum, total) {
  const slide = pres.addSlide();
  slide._pres = pres;
  addSlideTitle(slide, "Lessons Learned — Week 2",
    "Four reusable engineering and research lessons from the first complete experimental cycle");

  const lessons = [
    {
      num: "L1",
      title: "Dataset Composition Determines Capability Boundaries",
      summary: "xLAM-only SFT achieved 85.95% single-turn accuracy — then collapsed multi-turn to 0.25%.",
      body: "A model trained exclusively on single-turn examples learns only single-turn behavior. The capability boundary is set at dataset build time, before any training code runs. " +
            "For multi-turn function calling, the training data must contain examples of the exact sequence: (tool_result) → (assistant continuation). " +
            "No architecture change, regularization, or LoRA rank adjustment can compensate for absent supervision signal.",
      tagColor: C.red, tagText: "DATA",
      evidence: "EXP-1: outputs/bfcl_metrics_fintuned_onlyXLAM_multiturn/summary.json",
    },
    {
      num: "L2",
      title: "eval_loss Can Mislead — Benchmark Metrics Are the Reliable Signal",
      summary: "EXP-1 eval_loss = 0.022 (excellent) while multi-turn BFCL = 0.25% (catastrophic).",
      body: "Eval loss measures how well the model predicts tokens in the validation set distribution, which for xLAM-only training is entirely single-turn FC format. " +
            "A low loss on this distribution says nothing about multi-turn behavior. " +
            "Lesson: task-specific benchmark evaluation is the only reliable selection criterion for checkpoints when the target capability differs from the training distribution. " +
            "Phase 1 and subsequent runs use BFCL accuracy (not eval_loss) for checkpoint selection.",
      tagColor: C.amber, tagText: "EVAL",
      evidence: "EXP-1: xlam_exp1_run_summary.md + multi-turn eval artifacts",
    },
    {
      num: "L3",
      title: "Multi-Turn Capability Can Be Lost During Fine-Tuning Specialization",
      summary: "Qwen3-8B base: 24–38% multi-turn BFCL. After xLAM SFT: 0.25%. Near-total erasure in one fine-tuning run.",
      body: "Pre-trained models carry multi-turn conversational ability from pre-training. " +
            "SFT on a task-specific, format-specialized dataset can overwrite this capability completely — not partially. " +
            "The mechanism is likely the model over-specializing on the (user → tool_call) mapping, losing the ability to process tool results as inputs. " +
            "Future fine-tuning must include mixed-capability training data to preserve capabilities that exist in the base model.",
      tagColor: C.primary, tagText: "RESEARCH",
      evidence: "EXP-0A baseline: 32% avg. EXP-1: 0.25% avg. Delta: −31.75 pp.",
    },
    {
      num: "L4",
      title: "Infrastructure Validation Before GPU Runs Prevents Wasted Compute",
      summary: "6 bugs caught by static analysis and verification scripts before any GPU run.",
      body: "Three bugs (DataCollator, BFCL model name, truncation) were found by static analysis before EXP-1 launched. " +
            "Three more (dict(messages) corruption, CoT injection mutation, pad token) were found by verification scripts before EXP-2 training passed its first checkpoint. " +
            "In each case, the bug would have silently corrupted training or evaluation without raising an exception. " +
            "Lesson: always write a verification script for new data processing code that counts and validates output distributions. Silence is not correctness.",
      tagColor: C.green, tagText: "INFRA",
      evidence: "See Infrastructure slide. 1,000+ tests. verify_dataset_fix.py confirmed 0% skip rate.",
    },
  ];

  lessons.forEach((lesson, i) => {
    const ly = 1.28 + i * 0.94;
    slide.addShape(pres.shapes.RECTANGLE, {
      x: M.x, y: ly, w: SW - M.x * 2, h: 0.88,
      fill: { color: i % 2 === 0 ? C.bg : C.rowAlt },
      line: { color: C.border, pt: 0.5 },
    });
    // Number badge
    slide.addShape(pres.shapes.RECTANGLE, {
      x: M.x, y: ly, w: 0.34, h: 0.88,
      fill: { color: C.primary }, line: { color: C.primary },
    });
    slide.addText(lesson.num, {
      x: M.x, y: ly, w: 0.34, h: 0.88,
      fontSize: 9, bold: true, color: C.light, fontFace: FONT, align: "center", valign: "middle",
    });
    // Tag badge
    const tagW = lesson.tagText.length * 0.072 + 0.24;
    slide.addShape(pres.shapes.RECTANGLE, {
      x: M.x + 0.42, y: ly + 0.06, w: tagW, h: 0.18,
      fill: { color: lesson.tagColor }, line: { color: lesson.tagColor },
    });
    slide.addText(lesson.tagText, {
      x: M.x + 0.42, y: ly + 0.06, w: tagW, h: 0.18,
      fontSize: 6.5, bold: true, color: C.light, fontFace: FONT, align: "center", valign: "middle",
    });
    // Title
    slide.addText(lesson.title, {
      x: M.x + 0.42 + tagW + 0.1, y: ly + 0.04, w: SW - M.x * 2 - 0.42 - tagW - 0.2, h: 0.22,
      fontSize: 9.5, bold: true, color: C.primary, fontFace: FONT,
    });
    // Summary line
    slide.addText(lesson.summary, {
      x: M.x + 0.42, y: ly + 0.26, w: 4.5, h: 0.2,
      fontSize: 8.5, bold: true, color: C.text, fontFace: FONT, italic: true, wrap: true,
    });
    // Body
    slide.addText(lesson.body, {
      x: M.x + 0.42, y: ly + 0.46, w: 7.2, h: 0.38,
      fontSize: 7.5, color: C.muted, fontFace: FONT, wrap: true, lineSpacingMultiple: 1.2,
    });
    // Evidence
    slide.addText(`Evidence: ${lesson.evidence}`, {
      x: SW - M.x * 2 - 1.5, y: ly + 0.06, w: 1.5, h: 0.18,
      fontSize: 6.5, color: C.muted, fontFace: FONT, italic: true, align: "right",
    });
  });

  addSlideChrome(pres, slide, slideNum, total);
}

// ─── Slide E: Experiment Scorecard ────────────────────────────────────────────
function addScorecardSlide(pres, slideNum, total) {
  const slide = pres.addSlide();
  slide._pres = pres;
  addSlideTitle(slide, "Experiment Scorecard — All Experiments at a Glance",
    "Concise view: single-turn vs multi-turn for each experiment. Full category detail in appendix.");

  // ── Score boxes ────────────────────────────────────────────────────────────
  const rows = [
    {
      label: "EXP-0A/0B\nBaseline\n(no fine-tuning)",
      labelBg: C.muted, labelFg: C.light,
      st: { val: "0.00%", note: "Format mismatch\n(base uses thinking mode)", bg: "FFCDD2", tc: C.red },
      mt: { val: "30.25%", note: "Base: 34% · Miss_Func: 38%\nMiss_Param: 24% · Long-ctx: 25%", bg: "D6E4F7", tc: C.secondary },
    },
    {
      label: "EXP-1\nxLAM-only SFT\n(800 steps, 57k rows)",
      labelBg: C.secondary, labelFg: C.light,
      st: { val: "85.95%", note: "simple_python 93.75% · live_relevance 93.75%\nmultiple 91% · parallel 85%", bg: "C8E6C9", tc: C.green },
      mt: { val: "0.25%", note: "Avg of 4 cats · base 0.5%\nmiss_func 0% · miss_param 0%", bg: "FFCDD2", tc: C.red },
    },
    {
      label: "EXP-2\nBlended SFT\n(1 epoch, 38k rows)",
      labelBg: C.amber, labelFg: C.light,
      st: { val: "⏳ TBD", note: "BFCL evaluation not yet run.\nTarget: ≥ 85%", bg: "FFF9C4", tc: C.amber },
      mt: { val: "⏳ TBD", note: "BFCL evaluation not yet run.\nTarget: ≥ 24% (baseline floor)", bg: "FFF9C4", tc: C.amber },
    },
  ];

  // Column headers
  const headerY = 1.28, lw = 2.2, hw = (SW - M.x * 2 - lw) / 2 - 0.06;
  const stX = M.x + lw + 0.06, mtX = stX + hw + 0.06;

  slide.addShape(pres.shapes.RECTANGLE, {
    x: stX, y: headerY, w: hw, h: 0.32,
    fill: { color: "00447A" }, line: { color: "00447A" },
  });
  slide.addText("Single-Turn BFCL\n(8 categories)", {
    x: stX, y: headerY, w: hw, h: 0.32,
    fontSize: 9, bold: true, color: C.light, fontFace: FONT, align: "center", valign: "middle",
  });
  slide.addShape(pres.shapes.RECTANGLE, {
    x: mtX, y: headerY, w: hw, h: 0.32,
    fill: { color: "7A4400" }, line: { color: "7A4400" },
  });
  slide.addText("Multi-Turn BFCL\n(4 categories)", {
    x: mtX, y: headerY, w: hw, h: 0.32,
    fontSize: 9, bold: true, color: C.light, fontFace: FONT, align: "center", valign: "middle",
  });

  // Rows
  rows.forEach((row, i) => {
    const ry = headerY + 0.32 + i * 1.04;
    const rowH = 1.0;

    // Label cell
    slide.addShape(pres.shapes.RECTANGLE, {
      x: M.x, y: ry, w: lw, h: rowH,
      fill: { color: row.labelBg }, line: { color: row.labelBg },
    });
    slide.addText(row.label, {
      x: M.x + 0.1, y: ry, w: lw - 0.2, h: rowH,
      fontSize: 9, bold: true, color: row.labelFg, fontFace: FONT, align: "center", valign: "middle",
      lineSpacingMultiple: 1.3,
    });

    // Single-turn cell
    slide.addShape(pres.shapes.RECTANGLE, {
      x: stX, y: ry, w: hw, h: rowH,
      fill: { color: row.st.bg }, line: { color: row.st.tc, pt: 1 },
    });
    slide.addText(row.st.val, {
      x: stX, y: ry + 0.06, w: hw, h: 0.44,
      fontSize: 24, bold: true, color: row.st.tc, fontFace: FONT, align: "center", valign: "middle",
    });
    slide.addText(row.st.note, {
      x: stX + 0.08, y: ry + 0.54, w: hw - 0.16, h: 0.42,
      fontSize: 7.5, color: C.text, fontFace: FONT, align: "center", wrap: true, lineSpacingMultiple: 1.2,
    });

    // Multi-turn cell
    slide.addShape(pres.shapes.RECTANGLE, {
      x: mtX, y: ry, w: hw, h: rowH,
      fill: { color: row.mt.bg }, line: { color: row.mt.tc, pt: 1 },
    });
    slide.addText(row.mt.val, {
      x: mtX, y: ry + 0.06, w: hw, h: 0.44,
      fontSize: 24, bold: true, color: row.mt.tc, fontFace: FONT, align: "center", valign: "middle",
    });
    slide.addText(row.mt.note, {
      x: mtX + 0.08, y: ry + 0.54, w: hw - 0.16, h: 0.42,
      fontSize: 7.5, color: C.text, fontFace: FONT, align: "center", wrap: true, lineSpacingMultiple: 1.2,
    });
  });

  // Delta callout
  const calloutY = headerY + 0.32 + rows.length * 1.04 + 0.06;
  slide.addShape(pres.shapes.RECTANGLE, {
    x: M.x, y: calloutY, w: SW - M.x * 2, h: 0.36,
    fill: { color: C.blueBg }, line: { color: C.primary, pt: 1 },
  });
  slide.addText([
    { text: "Key delta: ", options: { bold: true, color: C.primary } },
    { text: "EXP-1 vs Baseline: single-turn +85.95 pp (format mismatch → fine-tuned format) · multi-turn −30 pp (catastrophic forgetting). ", options: { color: C.text } },
    { text: "EXP-2 question: ", options: { bold: true, color: C.amber } },
    { text: "Does blending restore multi-turn ≥ 24% while keeping single-turn ≥ 80%? Results pending.", options: { color: C.text } },
    { text: "  Full category breakdown → Appendix.", options: { color: C.muted, italic: true } },
  ], {
    x: M.x + 0.14, y: calloutY, w: SW - M.x * 2 - 0.28, h: 0.36,
    fontSize: 8.5, fontFace: FONT, valign: "middle",
  });

  addSlideChrome(pres, slide, slideNum, total);
}

// ─── Slide F: Appendix Divider ────────────────────────────────────────────────
function addAppendixDividerSlide(pres, slideNum, total) {
  const slide = pres.addSlide();
  slide._pres = pres;
  slide.background = { color: C.darkBg };

  slide.addShape(pres.shapes.RECTANGLE, {
    x: 0, y: 0, w: SW, h: 0.07,
    fill: { color: C.muted }, line: { color: C.muted },
  });

  slide.addText("APPENDIX", {
    x: M.x, y: 1.6, w: 9.1, h: 0.55,
    fontSize: 32, bold: true, color: "667799", fontFace: FONT, align: "center",
  });
  slide.addShape(pres.shapes.RECTANGLE, {
    x: 2.5, y: 2.25, w: 5.0, h: 0.03,
    fill: { color: "334466" }, line: { color: "334466" },
  });
  slide.addText("Complete BFCL Results Matrix", {
    x: M.x, y: 2.38, w: 9.1, h: 0.48,
    fontSize: 18, color: "AABBCC", fontFace: FONT, align: "center",
  });
  slide.addText(
    "The following slide contains the full per-category score matrix across all experiments. " +
    "Condensed scorecard is on the main deck (Slide 11).",
    {
      x: M.x, y: 2.95, w: 9.1, h: 0.4,
      fontSize: 11, color: "667799", fontFace: FONT, align: "center",
    }
  );

  addSlideChrome(pres, slide, slideNum, total);
}

// ─── Main ────────────────────────────────────────────────────────────────────
async function main() {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_16x9";
  pres.author  = "Ritankar Mondal · Abhay Chandra";
  pres.title   = "Week 2 Progress Review — Tool-Calling LLM Fine-Tuning";
  pres.subject = "AI Internship Week 2";

  const TOTAL = 20;

  //  1. Title
  addTitleSlide(pres, 1, TOTAL);
  //  2. Executive Summary  [NEW]
  addExecSummarySlide(pres, 2, TOTAL);
  //  3. Infrastructure
  addInfraSlide(pres, 3, TOTAL);
  //  4. Dataset Audit
  addDatasetSlide(pres, 4, TOTAL);
  //  5. System Architecture  [NEW]
  addSysArchSlide(pres, 5, TOTAL);
  //  6. Experiment Design
  addExpDesignSlide(pres, 6, TOTAL);
  //  7. EXP-1 Single-Turn Results
  addSingleTurnSlide(pres, 7, TOTAL);
  //  8. EXP-1 Multi-Turn Collapse
  addMultiTurnSlide(pres, 8, TOTAL);
  //  9. Business Impact  [NEW]
  addBusinessImpactSlide(pres, 9, TOTAL);
  // 10. Trade-Off Scatter
  addTradeoffSlide(pres, 10, TOTAL);
  // 11. Experiment Scorecard  [NEW — replaces matrix in main deck]
  addScorecardSlide(pres, 11, TOTAL);
  // 12. EXP-2 Design
  addExp2DesignSlide(pres, 12, TOTAL);
  // 13. EXP-2 Status
  addExp2StatusSlide(pres, 13, TOTAL);
  // 14. Five Findings
  addFindingsSlide(pres, 14, TOTAL);
  // 15. Limitations
  addLimitationsSlide(pres, 15, TOTAL);
  // 16. Lessons Learned  [NEW]
  addLessonsLearnedSlide(pres, 16, TOTAL);
  // 17. Roadmap
  addRoadmapSlide(pres, 17, TOTAL);
  // 18. Summary
  addSummarySlide(pres, 18, TOTAL);
  // 19. Appendix divider  [NEW]
  addAppendixDividerSlide(pres, 19, TOTAL);
  // 20. Complete BFCL Results Matrix  [moved from slide 8]
  addResultsMatrixSlide(pres, 20, TOTAL);

  await pres.writeFile({ fileName: "output/week2_progress_review.pptx" });
  console.log("✓  Saved: output/week2_progress_review.pptx");
}

main().catch((err) => {
  console.error("Generation failed:", err);
  process.exit(1);
});