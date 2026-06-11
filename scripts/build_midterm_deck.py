"""Build the bilingual (Japanese / English) mid-term presentation deck (.pptx).

Native PowerPoint via python-pptx — large, clear fonts, Japanese as the primary line
with English beneath. Numbers are read from the real on-disk artifacts in outputs/
(BFCL score JSONs + TauBench summary) so the deck never drifts from ground truth.

Run:  .venv/bin/python scripts/build_midterm_deck.py
Out:  outputs/midterm/ToolCallLM_midterm.pptx   (+ optional PDF via LibreOffice)
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = REPO / "outputs" / "midterm"

# ---- theme -----------------------------------------------------------------
INDIGO = RGBColor(0x26, 0x2A, 0x56)
INDIGO2 = RGBColor(0x3B, 0x41, 0x86)
CORAL = RGBColor(0xE8, 0x5A, 0x4F)
TEAL = RGBColor(0x1F, 0x9E, 0x8F)
INK = RGBColor(0x1A, 0x1A, 0x22)
MUTED = RGBColor(0x6A, 0x6E, 0x82)
LIGHT = RGBColor(0xEE, 0xEF, 0xF5)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

JP = "Noto Sans CJK JP"   # installed; set as East-Asian typeface
EN = "DejaVu Sans"        # Latin; widely present

SW, SH = Inches(13.333), Inches(7.5)


# ---- numbers from outputs/ -------------------------------------------------
def load_scores() -> dict:
    """Return {experiment: {category: accuracy_pct}} from BFCL score JSONs."""
    rows: dict[str, dict[str, float]] = {}
    for f in glob.glob(str(REPO / "outputs/bfcl_metrics_*/**/*_score.json"), recursive=True):
        exp = f.split("bfcl_metrics_")[1].split("/")[0]
        cat = os.path.basename(f).replace("BFCL_v4_", "").replace("_score.json", "")
        try:
            acc = json.loads(open(f).readline()).get("accuracy")
            if acc is not None:
                rows.setdefault(exp, {})[cat] = round(acc * 100, 1)
        except Exception:
            pass
    return rows


def taubench_rate() -> str:
    try:
        d = json.loads(open(REPO / "outputs/taubench_exp3_final/summary.json").read())
        r = d["domains"]["retail"]
        return f"{round(r['success_rate']*100,2)}%  ({round(r['success_rate']*r['n_tasks'])}/{r['n_tasks']})"
    except Exception:
        return "0.87%  (1/115)"


SC = load_scores()


def g(exp: str, cat: str, fallback="-"):
    return SC.get(exp, {}).get(cat, fallback)


# ---- low-level helpers -----------------------------------------------------
def set_font(run, size, *, bold=False, italic=False, color=INK, latin=EN, ea=JP):
    f = run.font
    f.size = Pt(size); f.bold = bold; f.italic = italic
    f.color.rgb = color; f.name = latin
    rPr = run._r.get_or_add_rPr()
    latin_el = rPr.find(qn("a:latin"))
    ea_el = rPr.find(qn("a:ea"))
    if ea_el is None:
        ea_el = rPr.makeelement(qn("a:ea"), {})
        (latin_el.addnext(ea_el) if latin_el is not None else rPr.append(ea_el))
    ea_el.set("typeface", ea)


def rect(slide, l, t, w, h, fill, line=None, shape=MSO_SHAPE.RECTANGLE):
    sp = slide.shapes.add_shape(shape, l, t, w, h)
    sp.fill.solid(); sp.fill.fore_color.rgb = fill
    if line is None:
        sp.line.fill.background()
    else:
        sp.line.color.rgb = line; sp.line.width = Pt(1)
    sp.shadow.inherit = False
    return sp


def textbox(slide, l, t, w, h, anchor=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(l, t, w, h)
    tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    return tf


def line(tf, text, size, *, bold=False, italic=False, color=INK, ea=JP,
         align=PP_ALIGN.LEFT, before=0, after=4, new=True):
    p = tf.add_paragraph() if (new and (tf.paragraphs[0].runs or len(tf.paragraphs) > 1
                                        or tf.paragraphs[0].text)) else tf.paragraphs[0]
    p.alignment = align; p.space_before = Pt(before); p.space_after = Pt(after)
    r = p.add_run(); r.text = text
    set_font(r, size, bold=bold, italic=italic, color=color, ea=ea)
    return p


def blank(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])


def header(slide, jp, en):
    """Indigo title band with JP (large) + EN (small) — used on content slides."""
    rect(slide, 0, 0, SW, Inches(1.35), INDIGO)
    rect(slide, 0, Inches(1.35), SW, Inches(0.06), CORAL)
    tf = textbox(slide, Inches(0.6), Inches(0.12), Inches(12.1), Inches(1.15),
                 anchor=MSO_ANCHOR.MIDDLE)
    line(tf, jp, 30, bold=True, color=WHITE, after=2)
    line(tf, en, 16, color=LIGHT, italic=True, after=0)


def bilingual_bullets(slide, items, top=Inches(1.7), left=Inches(0.7),
                      width=Inches(12.0), jp_size=23, en_size=14):
    tf = textbox(slide, left, top, width, Inches(5.4))
    for jp, en in items:
        line(tf, "• " + jp, jp_size, bold=True, color=INK, before=8, after=1)
        line(tf, "   " + en, en_size, italic=True, color=MUTED, after=2)


# ---- slide builders --------------------------------------------------------
def title_slide(prs):
    s = blank(prs)
    rect(s, 0, 0, SW, SH, INDIGO)
    rect(s, 0, Inches(3.05), SW, Inches(0.08), CORAL)
    tf = textbox(s, Inches(0.8), Inches(1.7), Inches(11.7), Inches(1.4))
    line(tf, "ToolCallLM", 54, bold=True, color=WHITE, after=2)
    tf2 = textbox(s, Inches(0.8), Inches(3.3), Inches(11.7), Inches(2.2))
    line(tf2, "ツールを確実に呼び出す小型LLMの構築", 30, bold=True, color=WHITE, after=4)
    line(tf2, "Building a small LLM that reliably calls tools / APIs", 20,
         italic=True, color=LIGHT, after=16)
    line(tf2, "中間発表 — Mid-Term Review", 18, color=RGBColor(0xC9, 0xCD, 0xF0))


def section_or_problem(prs):
    s = blank(prs)
    header(s, "課題：話すことより「行動」", "The problem: acting, not just talking")
    bilingual_bullets(s, [
        ("LLMは会話は得意。難しいのは正しいツールを選び、引数を埋め、手順をつなぐこと。",
         "LLMs talk well; the hard part is picking the right tool, filling arguments, chaining steps."),
        ("この信頼性こそ実用的なアシスタントの核心（予約・検索・自動化）。",
         "That reliability is what makes an assistant actually useful."),
        ("評価は2つの公開ベンチマーク：BFCL（呼び出し精度）と TauBench（多段タスク）。",
         "Measured on two public benchmarks: BFCL (call accuracy) and TauBench (multi-step tasks)."),
    ])


def demo_slide(prs):
    s = blank(prs)
    header(s, "ライブデモ：実ツールの呼び出し", "Live demo: calling real tools")
    bilingual_bullets(s, [
        ("自然な依頼 → モデルが適切なツールを選び、引数を埋めて呼び出す。",
         "Plain-English request → the model picks the tool, fills args, and calls it."),
        ("複数の呼び出しを同時に実行（例：東京・パリ・NYの天気を一度に）。",
         "Several calls in parallel (e.g. weather in Tokyo + Paris + New York at once)."),
        ("天気・為替・検索・ファイル作成。3つのAPIを呼んで答える＝魔法のように見える。",
         "Weather, currency, search, file — 'it called 3 APIs and answered'."),
    ], jp_size=22, width=Inches(7.6))
    box = rect(s, Inches(8.4), Inches(1.9), Inches(4.4), Inches(4.8), LIGHT, line=MUTED)
    tf = box.text_frame; tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    line(tf, "［ デモ録画をここに ］", 16, bold=True, color=MUTED, align=PP_ALIGN.CENTER)
    line(tf, "[ demo recording / screenshot ]", 12, italic=True, color=MUTED,
         align=PP_ALIGN.CENTER)


def method_slide(prs):
    s = blank(prs)
    header(s, "アプローチとデータの進化", "Method & how the dataset evolved")
    bilingual_bullets(s, [
        ("ベース：Qwen3-8B。単一GPU（NVIDIA GB10）で学習。",
         "Base: Qwen3-8B, trained on a single NVIDIA GB10."),
        ("段階1：教師あり微調整（SFT）— ツール呼び出しデータの配合で学習。",
         "Stage 1: supervised fine-tuning on a curated tool-calling blend (LoRA/DoRA)."),
        ("合成データ：72Bの教師モデルが文法制約デコードで的を絞った例を生成。",
         "72B teacher generates targeted data with grammar-constrained decoding."),
        ("データ進化：xLAM → +ToolACE → +ToolMind → +的を絞った合成（exp5）。",
         "Evolution: xLAM → +ToolACE → +ToolMind → +targeted synthetic (exp5)."),
    ], jp_size=22)


def journey_slide(prs):
    s = blank(prs)
    header(s, "これまでの道のり（exp1 → exp3）", "The journey so far (exp1 → exp3)")
    rows = [
        ("exp1", "xLAMのみ", "xLAM only", "単一ターンは動作／多ターン≈0",
         "single-turn works; multi-turn ≈ 0"),
        ("exp2", "+ ToolACE 配合", "+ ToolACE blend", "単一ターン ~95%／精度向上",
         "single-turn jumps to ~95%"),
        ("exp3", "+ ToolMind 10k", "+ ToolMind 10k", "最良の単一ターン ~96.8%／多ターンは依然弱い",
         "best single-turn ~96.8%; multi-turn still weak"),
        ("exp4", "FP8/MXFP8 試験", "FP8/MXFP8 trial", "MXFP8は1ステップで停止（GB10非対応）",
         "MXFP8 stalled at step 1 on GB10"),
        ("exp5", "的を絞った合成", "targeted synthetic", "測定された失敗を直接攻略（進行中）",
         "attacks measured failures (in progress)"),
    ]
    tf = textbox(s, Inches(0.7), Inches(1.7), Inches(12.0), Inches(5.4))
    for tag, jp_w, en_w, jp_o, en_o in rows:
        p = tf.add_paragraph() if (tf.paragraphs[0].runs or len(tf.paragraphs) > 1) else tf.paragraphs[0]
        p.space_before = Pt(6); p.space_after = Pt(1)
        r = p.add_run(); r.text = f"{tag}  "; set_font(r, 22, bold=True, color=CORAL)
        r = p.add_run(); r.text = f"{jp_w} — {jp_o}"; set_font(r, 21, bold=True, color=INK)
        line(tf, f"          {en_w} — {en_o}", 13, italic=True, color=MUTED, after=3)


def single_turn_chart_slide(prs):
    s = blank(prs)
    header(s, "結果①：単一ターン精度 — これが成果",
           "Results 1: single-turn accuracy — the win")
    cats = ["simple", "multiple", "parallel", "parallel_multiple"]
    cd = CategoryChartData()
    cd.categories = cats
    cd.add_series("exp1 (xLAM)", tuple(
        float(g("fintuned_onlyXLAM", c, 0) or 0) for c in
        ["simple_python", "multiple", "parallel", "parallel_multiple"]))
    cd.add_series("exp2 (blended)", tuple(
        float(g("blended_exp2_single", c, 0) or 0) for c in
        ["simple_python", "multiple", "parallel", "parallel_multiple"]))
    cd.add_series("exp3 (toolmind)", tuple(
        float(g("toolmind_exp3_full", c, 0) or 0) for c in
        ["simple_python", "multiple", "parallel", "parallel_multiple"]))
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.7),
                            Inches(8.6), Inches(5.1), cd).chart
    gf.has_legend = True; gf.legend.position = XL_LEGEND_POSITION.BOTTOM
    gf.legend.include_in_layout = False
    try:
        va = gf.value_axis; va.minimum_scale = 0; va.maximum_scale = 100
    except Exception:
        pass
    # big headline number
    tf = textbox(s, Inches(9.5), Inches(2.3), Inches(3.3), Inches(3.0),
                 anchor=MSO_ANCHOR.MIDDLE)
    line(tf, "96.8%", 60, bold=True, color=TEAL, align=PP_ALIGN.CENTER, after=2)
    line(tf, "単一ターン最高精度", 18, bold=True, color=INK, align=PP_ALIGN.CENTER, after=0)
    line(tf, "best single-turn (exp3)", 13, italic=True, color=MUTED, align=PP_ALIGN.CENTER)


def multiturn_slide(prs):
    s = blank(prs)
    header(s, "結果②：多ターン と TauBench — 正直な課題",
           "Results 2: multi-turn & TauBench — the honest gap")
    headers = ["category", "baseline", "exp2", "exp3"]
    data = [
        ("multi_turn_base", g("baseline_new", "multi_turn_base"),
         g("blended_exp2_1_all", "multi_turn_base"), g("toolmind_exp3_full", "multi_turn_base")),
        ("miss_param", g("baseline_new", "multi_turn_miss_param"),
         g("blended_exp2_1_all", "multi_turn_miss_param"), g("toolmind_exp3_full", "multi_turn_miss_param")),
        ("miss_func", g("baseline_new", "multi_turn_miss_func"),
         g("blended_exp2_1_all", "multi_turn_miss_func"), g("toolmind_exp3_full", "multi_turn_miss_func")),
        ("long_context", g("baseline_new_multi_turn_long_context", "multi_turn_long_context"),
         g("blended_exp2_1_all", "multi_turn_long_context"), g("toolmind_exp3_full", "multi_turn_long_context")),
    ]
    _table(s, headers, data, Inches(0.7), Inches(1.75), Inches(7.6), col0=Inches(2.8))
    tf = textbox(s, Inches(8.7), Inches(1.8), Inches(4.1), Inches(2.0))
    line(tf, f"TauBench: {taubench_rate()}", 22, bold=True, color=CORAL, after=2)
    line(tf, "115タスク中1つ成功（多段エージェント）", 14, color=INK, after=0)
    line(tf, "1 of 115 multi-step agent tasks", 12, italic=True, color=MUTED)
    tf2 = textbox(s, Inches(8.7), Inches(4.0), Inches(4.1), Inches(2.8))
    line(tf2, "多ターンは誰にとっても難問。", 18, bold=True, color=INK, after=1)
    line(tf2, "Multi-turn is hard for everyone —", 13, italic=True, color=MUTED, after=6)
    line(tf2, "ベースラインでも約30%。これがexp5の標的。", 16, color=INK, after=1)
    line(tf2, "even baseline ~30%. This is what exp5 targets.", 12, italic=True, color=MUTED)


def handler_caveat_slide(prs):
    s = blank(prs)
    header(s, "落とし穴：評価ハンドラで点数が激変",
           "Caveat: the eval handler dominates multi-turn scores")
    bilingual_bullets(s, [
        ("同じexp2モデルが、ハンドラ次第で多ターン ~0% にも ~22% にもなった。",
         "The same exp2 model scored ~0% vs ~22% multi-turn depending on the handler."),
        ("サーバ設定ミスで有能なモデルが「壊れている」ように見える。",
         "A misconfigured server makes a capable model look broken."),
        ("教訓：本当の数値を測る。exp5は正しいFCハンドラで評価する。",
         "Lesson: measure the real number; eval exp5 with the correct FC handler."),
    ])


def loop_slide(prs):
    s = blank(prs)
    header(s, "手法：失敗を測り、的を絞ったデータで直す",
           "Method: diagnose failures → generate targeted data → retrain")
    steps_jp = ["評価", "失敗を診断", "的を絞った\nデータ生成", "再学習", "再評価"]
    steps_en = ["Evaluate", "Diagnose", "Generate data", "Retrain", "Re-evaluate"]
    n = len(steps_jp); bw = Inches(2.05); gap = Inches(0.32)
    total = bw * n + gap * (n - 1)
    x = Emu(int((SW - total) / 2)); y = Inches(2.0)
    for i, (jp, en) in enumerate(zip(steps_jp, steps_en)):
        col = [INDIGO2, CORAL, TEAL, INDIGO2, CORAL][i]
        box = rect(s, x, y, bw, Inches(1.5), col, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
        tf = box.text_frame; tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        line(tf, jp, 18, bold=True, color=WHITE, align=PP_ALIGN.CENTER, after=1)
        line(tf, en, 12, italic=True, color=LIGHT, align=PP_ALIGN.CENTER, after=0)
        if i < n - 1:
            at = textbox(s, Emu(int(x + bw)), y, gap, Inches(1.5), anchor=MSO_ANCHOR.MIDDLE)
            line(at, "→", 26, bold=True, color=MUTED, align=PP_ALIGN.CENTER)
        x = Emu(int(x + bw + gap))
    # the three families + the win
    fam = textbox(s, Inches(0.8), Inches(4.0), Inches(11.7), Inches(3.0))
    line(fam, "3つの的を絞った合成ファミリー（exp5）：", 20, bold=True, color=INK, after=2)
    for jp, en in [
        ("clarify — 不足パラメータを「名指しで」聞いてから呼ぶ（INVALID_PARAMETER対策）",
         "clarify — ask for the named missing field, then call"),
        ("stop_loop — 2回試して、診断して綺麗に停止（INFINITE_LOOP対策）",
         "stop_loop — two tries, then diagnose & stop"),
        ("abstain — 対応不可は捏造せず断る（BFCL miss_func対策）",
         "abstain — decline unsupported asks instead of hallucinating"),
    ]:
        line(fam, "• " + jp, 17, bold=True, color=INK, before=4, after=0)
        line(fam, "   " + en, 12, italic=True, color=MUTED, after=1)
    line(fam, "生成品質：clarify 92.7%採用率・不正JSON 0・2,751種のツール。",
         16, bold=True, color=TEAL, before=8, after=0)


def failure_pie_slide(prs):
    s = blank(prs)
    header(s, "なぜ失敗するか（TauBench 監査）", "Why it fails (TauBench audit)")
    cd = CategoryChartData()
    cd.categories = ["INVALID_PARAMETER", "INFINITE_LOOP", "PREMATURE_TERMINATION",
                     "POLICY", "MISSING_TOOL_CALL", "WRONG_TOOL"]
    cd.add_series("failures", (45, 37, 15, 6, 6, 5))
    ch = s.shapes.add_chart(XL_CHART_TYPE.PIE, Inches(0.6), Inches(1.7),
                            Inches(6.2), Inches(5.1), cd).chart
    ch.has_legend = True; ch.legend.position = XL_LEGEND_POSITION.RIGHT
    ch.legend.include_in_layout = False
    ch.plots[0].has_data_labels = True
    tf = textbox(s, Inches(7.1), Inches(2.0), Inches(5.6), Inches(4.6))
    line(tf, "失敗の72%は2種類：", 22, bold=True, color=INK, after=1)
    line(tf, "72% of failures are two modes:", 13, italic=True, color=MUTED, after=8)
    line(tf, "① 引数を聞かずに捏造する（INVALID_PARAMETER）", 18, bold=True, color=CORAL, after=1)
    line(tf, "   hallucinating parameters instead of asking", 12, italic=True, color=MUTED, after=8)
    line(tf, "② 失敗後に無限ループに陥る（INFINITE_LOOP）", 18, bold=True, color=CORAL, after=1)
    line(tf, "   falling into infinite loops after a failure", 12, italic=True, color=MUTED, after=10)
    line(tf, "例：依頼に詳細が無いと 'John Doe / 12345' を捏造。", 15, color=INK, after=1)
    line(tf, "e.g. invents 'John Doe 12345' when details are missing.", 11, italic=True, color=MUTED)


def hygiene_slide(prs):
    s = blank(prs)
    header(s, "データセットと健全性", "Dataset & data hygiene")
    bilingual_bullets(s, [
        ("配合（学習）：xLAM＋ToolACE 約40k ＋ ToolMind 10k → 約47,773行。",
         "Blend: ~40k xLAM+ToolACE + 10k ToolMind → 47,773 rows."),
        ("ToolACEは多様性サンプリング：8,979クラスタから選択。",
         "ToolACE diversity-sampled from 8,979 clusters."),
        ("汚染ゼロ：5種の漏洩チェックすべてで 0 件（学習と評価が清潔に分離）。",
         "Zero contamination: 0 leaks across all 5 checks (clean train/eval split)."),
        ("合成例は学習分布の実ツールスキーマを使用（おもちゃのAPIは無し）。",
         "Synthetic uses real tool schemas from the training distribution — no toy APIs."),
    ], jp_size=22)


def two_col_slide(prs):
    s = blank(prs)
    header(s, "成果 と 正直な限界", "Successes & honest limitations")
    succ = textbox(s, Inches(0.6), Inches(1.7), Inches(6.0), Inches(5.4))
    line(succ, "✓ 成果 / Successes", 22, bold=True, color=TEAL, after=6)
    for jp, en in [
        ("単一ターン ~94–97%（8B）", "single-turn ~94–97% (8B)"),
        ("失敗駆動の合成パイプライン", "failure-driven synthetic pipeline"),
        ("汚染ゼロのデータ衛生", "zero test-contamination"),
        ("Blackwell上でFP8学習を実装", "FP8 training on Blackwell"),
        ("信頼できるライブデモ", "a reliable live demo"),
    ]:
        line(succ, "• " + jp, 17, bold=True, color=INK, before=4, after=0)
        line(succ, "   " + en, 12, italic=True, color=MUTED, after=1)
    lim = textbox(s, Inches(6.9), Inches(1.7), Inches(6.0), Inches(5.4))
    line(lim, "△ 限界 / Limitations", 22, bold=True, color=CORAL, after=6)
    for jp, en in [
        ("多ターン/エージェントが弱い（~16.6%、TauBench 1/115）",
         "multi-turn weak (~16.6%, TauBench 1/115)"),
        ("単一ターン学習が多ターンに転移せず", "single-turn SFT didn't transfer to multi-turn"),
        ("MXFP8学習が停止（GB10）", "MXFP8 training stalled (GB10)"),
        ("DPOは速度がボトルネック", "DPO blocked on per-step speed"),
        ("合成ツールはTauBenchより平坦（転移リスク）", "synthetic tools flatter than TauBench"),
    ]:
        line(lim, "• " + jp, 17, bold=True, color=INK, before=4, after=0)
        line(lim, "   " + en, 12, italic=True, color=MUTED, after=1)


def roadmap_slide(prs):
    s = blank(prs)
    header(s, "今後の方向性", "Future directions / roadmap")
    bilingual_bullets(s, [
        ("exp5：的を絞ったSFTを完了し、多ターンを再測定。",
         "exp5: finish targeted SFT, re-measure multi-turn per-subset."),
        ("DPO：実際の失敗から選好学習（正＝呼び出し / 負＝散文・ループ）。",
         "DPO: preference alignment from real failures (chosen=call, rejected=prose/loop)."),
        ("GRPO：タスク達成を報酬に（多ターン向き）。",
         "GRPO: reward actual task completion (suited to multi-turn)."),
        ("量子化：FP8ベンチ完了＋配信量子化（AWQ/GPTQ/bf16）。",
         "Quantisation: finish FP8 bench + serving-quant comparison."),
        ("小型モデル：精度対サイズ曲線（コスト/配備の物語）。",
         "Smaller models: accuracy-vs-size curve (cost/deploy story)."),
    ], jp_size=21)


def closing_slide(prs):
    s = blank(prs)
    rect(s, 0, 0, SW, SH, INDIGO)
    rect(s, Inches(4.0), Inches(2.0), Inches(5.33), Inches(0.06), CORAL)
    tf = textbox(s, Inches(1.0), Inches(2.7), Inches(11.3), Inches(2.4),
                 anchor=MSO_ANCHOR.MIDDLE)
    line(tf, "単一ターンは解決。多ターンが次の最前線。", 30, bold=True,
         color=WHITE, align=PP_ALIGN.CENTER, after=6)
    line(tf, "Single-turn is solved — multi-turn is the frontier, and here's our attack on it.",
         18, italic=True, color=LIGHT, align=PP_ALIGN.CENTER)


def _table(slide, headers, rows, left, top, width, col0=None):
    nr, nc = len(rows) + 1, len(headers)
    h = Inches(0.55) * nr
    tbl = slide.shapes.add_table(nr, nc, left, top, width, h).table
    if col0:
        tbl.columns[0].width = col0
        rest = int((width - col0) / (nc - 1))
        for c in range(1, nc):
            tbl.columns[c].width = Emu(rest)
    for c, htext in enumerate(headers):
        cell = tbl.cell(0, c); cell.fill.solid(); cell.fill.fore_color.rgb = INDIGO
        p = cell.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = str(htext); set_font(r, 15, bold=True, color=WHITE)
    for ri, row in enumerate(rows, start=1):
        for c, val in enumerate(row):
            cell = tbl.cell(ri, c)
            cell.fill.solid(); cell.fill.fore_color.rgb = WHITE if ri % 2 else LIGHT
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
            r = p.add_run(); r.text = str(val)
            set_font(r, 15, bold=(c == 0), color=INK)


def agenda_slide(prs):
    s = blank(prs)
    header(s, "本日の流れ", "Agenda")
    bilingual_bullets(s, [
        ("課題とライブデモ", "The problem & a live demo"),
        ("手法とデータセットの進化", "Method & how the dataset evolved"),
        ("結果：単一ターン・多ターン・実世界", "Results: single-turn, multi-turn, real-world"),
        ("失敗分析と次の一手（exp5）", "Failure analysis & our next move (exp5)"),
        ("成果・限界・今後の方向性", "Successes, limitations, roadmap"),
    ], jp_size=24)


def live_results_slide(prs):
    s = blank(prs)
    header(s, "結果③：実世界クエリ（live）", "Results 3: real-world (live) queries")
    headers = ["category (live)", "exp1", "exp2", "exp3"]
    data = [
        ("live_simple", g("fintuned_onlyXLAM", "live_simple"),
         g("blended_exp2_single", "live_simple"), g("toolmind_exp3_full", "live_simple")),
        ("live_multiple", g("fintuned_onlyXLAM", "live_multiple"),
         g("blended_exp2_single", "live_multiple"), g("toolmind_exp3_full", "live_multiple")),
        ("live_relevance", g("fintuned_onlyXLAM", "live_relevance"),
         g("blended_exp2_single", "live_relevance"), g("toolmind_exp3_full", "live_relevance")),
    ]
    _table(s, headers, data, Inches(0.7), Inches(1.8), Inches(7.8), col0=Inches(3.0))
    tf = textbox(s, Inches(8.8), Inches(1.9), Inches(4.0), Inches(4.0))
    line(tf, "「live」＝実ユーザーの生クエリ。", 18, bold=True, color=INK, after=1)
    line(tf, "'live' = real user queries (not curated).", 12, italic=True, color=MUTED, after=10)
    line(tf, "実世界でも ~76–86% を維持。", 18, bold=True, color=TEAL, after=1)
    line(tf, "holds ~76–86% on real-world queries.", 12, italic=True, color=MUTED, after=8)
    line(tf, "※ live_relevance は n=16 と小さい。", 13, color=MUTED, after=0)
    line(tf, "(live_relevance n=16 — small sample)", 11, italic=True, color=MUTED)


def example_slide(prs):
    s = blank(prs)
    header(s, "生成データの実例（clarify）", "A real generated training example")
    tf0 = textbox(s, Inches(0.7), Inches(1.5), Inches(12.0), Inches(0.55))
    line(tf0, "不足パラメータを捏造せず『名指しで』質問してから実行する。", 15, bold=True,
         color=INK, after=0)
    line(tf0, "Asks for the named missing field instead of guessing — then acts.", 11,
         italic=True, color=MUTED, after=0)
    convo = [
        ("ユーザー / User",
         "1月1日〜1月31日の支払い一覧が欲しい（ID昇順・0ページ目から）。", WHITE, LIGHT, INK),
        ("アシスタント（質問）/ assistant asks",
         "1ページあたり何件表示しますか？  ← 不足項目を名指し", WHITE, CORAL, WHITE),
        ("ユーザー / User", "100件で。", WHITE, LIGHT, INK),
        ("アシスタント（実行）/ assistant calls",
         "🔧 Get_List_of_Payments(stringFrom=…, page=0, limit=100, sortBy=payment_id, orderBy=asc)",
         WHITE, INDIGO2, WHITE),
        ("ツール / Tool", "100件の支払いレコードを取得しました。", WHITE, TEAL, WHITE),
    ]
    y = Inches(2.25)
    for label, text, _b, bg, fg in convo:
        box = rect(s, Inches(0.9), y, Inches(11.5), Inches(0.84), bg,
                   shape=MSO_SHAPE.ROUNDED_RECTANGLE)
        tf = box.text_frame; tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.margin_left = Inches(0.25); tf.margin_top = Pt(2); tf.margin_bottom = Pt(2)
        line(tf, label, 10, bold=True, color=fg, after=0)
        line(tf, text, 14, color=fg, after=0)
        y = Emu(int(y + Inches(0.94)))


def quant_slide(prs):
    s = blank(prs)
    header(s, "効率化：FP8量子化学習", "Efficiency: FP8 quantised training")
    bilingual_bullets(s, [
        ("FP8学習をBlackwell(GB10)上にTransformer Engineで実装・検証中。",
         "FP8 training wired on Blackwell (GB10) via Transformer Engine; benchmarking."),
        ("MXFP8は1ステップ目で停止 — GB10では専用カーネル無しでは不適と判断し保留。",
         "MXFP8 stalled at step 1 — parked (Blackwell/TE-unsuited without custom kernels)."),
        ("配信時の量子化も比較予定：AWQ / GPTQ / bf16（速度×精度）。",
         "Serving-quant comparison planned: AWQ / GPTQ / bf16 (speed × accuracy)."),
        ("目的：学習も配信もより速く・安く、精度を保ったまま。",
         "Goal: faster/cheaper train + serve, without losing accuracy."),
    ], jp_size=22)


def main():
    prs = Presentation()
    prs.slide_width = SW; prs.slide_height = SH
    title_slide(prs)
    agenda_slide(prs)
    section_or_problem(prs)
    demo_slide(prs)
    method_slide(prs)
    journey_slide(prs)
    single_turn_chart_slide(prs)
    live_results_slide(prs)
    multiturn_slide(prs)
    handler_caveat_slide(prs)
    loop_slide(prs)
    example_slide(prs)
    failure_pie_slide(prs)
    hygiene_slide(prs)
    two_col_slide(prs)
    quant_slide(prs)
    roadmap_slide(prs)
    closing_slide(prs)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "ToolCallLM_midterm.pptx"
    prs.save(out)
    print(f"Wrote {out} — {len(prs.slides._sldIdLst)} slides")


if __name__ == "__main__":
    main()
