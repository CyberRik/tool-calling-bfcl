"""Generate synthetic DPO preference pairs for the Otsuka Shokai AI Sales Copilot.

We surveyed only 2 veteran B2B salespeople across 7 common field situations.
This script augments their tacit judgment ("暗黙知") into many realistic,
Otsuka-specific Japanese preference pairs for DPO:

  - `chosen`   : the veteran's relationship-driven, risk-aware advice (with the
                 strategic *reasoning*, not just the action).
  - `rejected` : the naive / generic-AI mistake (chase with more email, drop the
                 price first, bypass the IT dept, badmouth a competitor, …).

Each generated pair is anchored to ONE of the 7 seed principles and flavored
with ONE rotating Otsuka solution context (ERP/SMILE V, security, M365/AWS,
CAD, hardware, …) so the set stays diverse rather than collapsing onto a single
template.

Output is a single valid JSON array (no markdown fences), TRL-DPO ready:
    [{"prompt": "...", "chosen": "...", "rejected": "..."}, ...]

Usage (run from repo root). The 72B teacher needs the GB10 parent venv — see the
"Synthetic data gen env" note (parent venv for ninja/awq_marlin, enforce_eager):
    python synthetic_data_gen/generate_otsuka_sales_dpo.py \\
        --num-examples 50 \\
        --output data/otsuka_sales/otsuka_sales_dpo_generated.json \\
        --model /home/team-a/Desktop/qwen2.5-72b-instruct-awq \\
        --enforce-eager
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Seed knowledge: the 7 veteran principles
# ---------------------------------------------------------------------------
# Each entry pins down (a) the field situation, (b) the veteran "chosen" logic,
# and (c) the rookie/generic "rejected" anti-pattern. Rotating across all 7
# guarantees even coverage; the teacher invents fresh scenarios within each.

PRINCIPLES: list[dict] = [
    {
        "id": "silent_client",
        "scenario": "初回接触は好感触だったのに、その後のフォローアップメールに返信が途絶えた見込み客への対応。",
        "chosen_logic": "メールでの追客を止め、担当者に直接電話して案件の確度・決定時期・ネックを会話で正確に把握する（白黒をつける）。曖昧さはテキストの往復ではなく会話で素早く解消する。",
        "rejected_pattern": "焦らず数日待ってから、導入事例などを添えた3通目のフォローアップメールを送り、相手の返信を待つ。",
    },
    {
        "id": "price_objection",
        "scenario": "提案内容には満足だが、初期費用やライセンス費用が高いと言われ、現状維持に傾いている顧客。",
        "chosen_logic": "値引きや機能縮小は最終手段。まずROI（費用対効果）で価値を守り、導入を見送ること自体が毎月いくらのコスト・リスクを生むかを具体的な金額・工数で示す。",
        "rejected_pattern": "すぐに値引きを提示する、またはライセンス数や機能を絞ったスモールスタート（縮小プラン）を第一手として提案する。",
    },
    {
        "id": "budget_timing",
        "scenario": "提案は良いが「新年度・来期の予算が下りてから契約したい」と先延ばしにされた決算期前後の案件。",
        "chosen_logic": "顧客のタイミングは尊重しつつ、稼働時期から逆算した導入スケジュールで「今動く必要性」を説明する。必要なら現条件確保のための内諾を交渉する。ただし予算が実際に下りる確度は必ず見極める。",
        "rejected_pattern": "顧客の言う通り予算が下りるまで何もせず静観し、新年度に入ってから改めて見積を出せばよいと待つ。",
    },
    {
        "id": "it_resistance",
        "scenario": "部門長（決裁者）は前向きだが、社内のIT・システム担当者が移行作業や運用負荷を理由に難色を示し案件が停滞。",
        "chosen_logic": "IT担当者を絶対に飛ばさない。決裁者で押し切る前に、移行負荷を下げる具体策や技術ミーティングでIT側の不安を正面から解消する。IT軽視は実装失敗と長期取引の毀損につながる。",
        "rejected_pattern": "決裁者へのアプローチに集中し、「IT側の負担を上回るビジネス上のメリット」を強調してトップダウンで押し切らせる。",
    },
    {
        "id": "discovery_first",
        "scenario": "事前情報が乏しく現在のIT環境が不明な企業への初回訪問の準備。",
        "chosen_logic": "提案スライドを見せる前に、関係構築とヒアリング（ディスカバリー）を最優先する。初対面でいきなり環境を問い詰めず、業務・困りごと・関心事の会話から自然に現状を把握する。",
        "rejected_pattern": "同業の一般的なベストプラクティス提案書を持参し、初回からスライドを見せて反応を見ながらその場で修正していく。",
    },
    {
        "id": "competitor",
        "scenario": "顧客は前向きだが、競合他社からより低価格なソリューションも提案されている状況。",
        "chosen_logic": "競合の悪口は絶対に言わない（逆効果）。まず顧客の選定基準（決定基準）を引き出し、その基準に対して自社の長期的信頼性・サポート体制・独自機能という付加価値がどう合致するかを示す。",
        "rejected_pattern": "競合の弱点（実績不足・サポートの弱さなど）を調査して顧客に直接懸念点として提示し、不安を煽る。",
    },
    {
        "id": "decision_maker",
        "scenario": "商談相手は決定権がありそうだが「上に確認が必要」と漏らし、真の決裁者が別にいると分かった状況。",
        "chosen_logic": "champion（現担当者）の面子を守る。いきなり決裁者の同席を求めると担当者が「蔑ろにされた」と感じる。まず担当者を立てて味方にし、社内向け資料作成の協力や意思決定プロセス・懸念のヒアリングを通じて、担当者からの協力的な引き合わせを引き出す。",
        "rejected_pattern": "効率を優先し、次回ミーティングに真の決裁者を必ず同席させるよう即座に依頼して直接プレゼンの場を作る。",
    },
]

# Rotating Otsuka solution + customer-persona contexts for diversity.
OTSUKA_CONTEXTS: list[str] = [
    "中堅製造業向けの基幹システム（ERP「SMILE V」）のリプレース",
    "卸売業向けのEDR／統合脅威管理（UTM）などセキュリティソリューション",
    "建設業向けのMicrosoft 365への移行・グループウェア刷新",
    "設計事務所・製造業向けのCADソフトの導入・刷新",
    "医療法人向けのネットワーク基盤の刷新・セキュリティ強化",
    "地方の中堅企業向けのPC・複合機（MFP）のまとめ更改／リース",
    "IT企業・情報システム子会社向けのAWSへのサーバ移行・クラウド化",
]

# The full seed-principle charter, embedded so the teacher stays on-policy.
SEED_CHARTER = """\
あなたは大塚商会のトップ営業（ベテラン）の判断基準を体現するデータ生成器です。
以下の行動原則（ベテランの暗黙知）に厳密に従って `chosen` を作成してください。
1. 曖昧さは直接潰す：客が沈黙したら、メールを重ねず電話で確度・状況を即確認する。
2. 値引きは最終手段：価格懸念に対し、最初から割引や縮小提案をせず、まずROI・価値を守る。
3. 情シスを尊重する（最重要）：決裁者がYesでもIT/システム担当を飛ばさない。IT軽視は導入失敗と関係破綻を招く。
4. 競合の作法：競合を貶めない。客の決定基準を客観的に明確化し、自社の付加価値で勝負する。
5. championの面子を守る：決裁者へ急に接触すると現担当者が「蔑ろにされた」と感じる。関係を作り、協力的な紹介を引き出す。
6. ヒアリング優先：初回はスライドを見せるより、相手の業務環境の傾聴・理解を優先する。
すべて日本語で、日本の商習慣（根回し・顔を立てる・敬語・稟議や階層的承認）を反映すること。"""


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

def _build_prompt(principle: dict, context: str) -> str:
    return f"""\
{SEED_CHARTER}

# タスク
若手営業がAI営業コパイロットに相談する、リアルなB2B営業の状況を1つ作り、
ベテランの助言（chosen）と、ありがちな新人／汎用AIの誤った助言（rejected）の
preference pair を1組生成してください。

# このペアの条件
- 状況の型（必ずこの原則に沿わせる）：{principle['scenario']}
- chosen が体現すべき判断：{principle['chosen_logic']}
- rejected が体現すべき誤り：{principle['rejected_pattern']}
- 商材・顧客の文脈（必ずこの文脈で具体化する）：{context}

# 生成ルール
- 毎回、固有名詞を伏せた具体的で新しい状況を作る（テンプレの使い回し禁止）。
- prompt は若手が状況を説明して助言を求める一人称の質問にする。冒頭に【状況】を付ける。
- chosen は必ず「行動」だけでなく「なぜそうするのか」の戦略的理由まで含める。
- rejected はもっともらしいが原則に反する助言にする（露骨に悪文にしない）。
- chosen と rejected は明確に異なる方針であること。
- すべて自然な日本語の敬体で書く。

# 出力
マークダウンや前置きを一切付けず、次の単一のJSONオブジェクトのみを出力すること：
{{
  "prompt": "<【状況】で始まる若手の相談>",
  "chosen": "<ベテランの助言＋戦略的理由>",
  "rejected": "<新人／汎用AIの誤った助言>"
}}
記載のキー以外を追加しないこと。"""


# ---------------------------------------------------------------------------
# Output parsing (borrowed from generate_synthetic_negatives_72b.py)
# ---------------------------------------------------------------------------

def _extract_json(text: str) -> dict | None:
    text = text.strip()
    if "```" in text:
        text = "\n".join(
            line for line in text.splitlines()
            if not line.strip().startswith("```")
        ).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for i, ch in enumerate(text[start:], start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start: i + 1])
                except json.JSONDecodeError:
                    return None
    return None


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _validate(obj: dict) -> str | None:
    """Return None if valid, or an error string describing the problem."""
    if not isinstance(obj, dict):
        return "not a JSON object"
    for key in ("prompt", "chosen", "rejected"):
        val = obj.get(key)
        if not isinstance(val, str) or not val.strip():
            return f"missing or empty field: {key}"
    if set(obj.keys()) - {"prompt", "chosen", "rejected"}:
        return "extra keys beyond prompt/chosen/rejected"
    if obj["chosen"].strip() == obj["rejected"].strip():
        return "chosen and rejected are identical"
    return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-examples", type=int, default=50,
                        help="Number of preference pairs to generate.")
    parser.add_argument(
        "--output", type=Path,
        default=REPO_ROOT / "data/otsuka_sales/otsuka_sales_dpo_generated.json",
        help="Output JSON array file (overwritten if it exists).",
    )
    parser.add_argument(
        "--model", type=str,
        default="/home/team-a/Desktop/qwen2.5-72b-instruct-awq",
        help="Path to the teacher model.",
    )
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--seed", type=int, default=42)
    # --- vLLM / GB10 (DGX Spark) tuning knobs ---------------------------------
    parser.add_argument("--quantization", type=str, default="awq_marlin",
                        help="awq_marlin is faster than plain awq on this model.")
    parser.add_argument("--max-model-len", type=int, default=4096,
                        help="Cap context to raise batched concurrency; these "
                             "prompts are short.")
    parser.add_argument("--max-num-seqs", type=int, default=64,
                        help="Concurrent sequences vLLM batches per step.")
    parser.add_argument("--enforce-eager", action="store_true",
                        help="Skip the ~5 min CUDA-graph capture (use for small "
                             "dev/test runs; omit for large batches).")
    parser.add_argument("--max-tokens", type=int, default=1024,
                        help="Max output tokens (chosen+rejected can be long).")
    args = parser.parse_args()

    rng = random.Random(args.seed)

    # Even coverage: cycle through the 7 principles; rotate contexts so the same
    # principle lands in a different Otsuka context each time it recurs.
    principles = [PRINCIPLES[i % len(PRINCIPLES)] for i in range(args.num_examples)]
    contexts = [OTSUKA_CONTEXTS[i % len(OTSUKA_CONTEXTS)] for i in range(args.num_examples)]
    rng.shuffle(contexts)
    prompts = [_build_prompt(p, c) for p, c in zip(principles, contexts)]

    from vllm import LLM, SamplingParams
    print(f"Loading teacher: {args.model}")
    llm = LLM(
        model=args.model,
        quantization=args.quantization,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        enforce_eager=args.enforce_eager,
        seed=args.seed,
    )
    # Higher temperature for scenario diversity; the schema is simple enough.
    sampling_params = SamplingParams(temperature=0.9, top_p=0.95,
                                     max_tokens=args.max_tokens)

    print(f"Generating {args.num_examples} preference pairs …")
    outputs = llm.generate(prompts, sampling_params)

    pairs: list[dict] = []
    seen_prompts: set[str] = set()
    rejected = 0
    reject_reasons: dict[str, int] = {}

    for principle, out in zip(principles, outputs):
        obj = _extract_json(out.outputs[0].text)
        if obj is None:
            rejected += 1
            reject_reasons["json_parse_failed"] = reject_reasons.get("json_parse_failed", 0) + 1
            continue
        err = _validate(obj)
        if err:
            rejected += 1
            reject_reasons[err[:80]] = reject_reasons.get(err[:80], 0) + 1
            continue
        # Drop near-duplicate prompts so the teacher can't collapse onto one.
        key = obj["prompt"].strip()
        if key in seen_prompts:
            rejected += 1
            reject_reasons["duplicate_prompt"] = reject_reasons.get("duplicate_prompt", 0) + 1
            continue
        seen_prompts.add(key)
        # Keep only the three TRL-DPO fields (order: prompt, chosen, rejected).
        pairs.append({"prompt": obj["prompt"], "chosen": obj["chosen"],
                      "rejected": obj["rejected"]})

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(pairs, fh, ensure_ascii=False, indent=2)

    print(f"\nDone: {len(pairs)} written, {rejected} rejected")
    if reject_reasons:
        print("Rejection breakdown:")
        for reason, count in sorted(reject_reasons.items(), key=lambda kv: -kv[1]):
            print(f"  {count:4d}  {reason}")
    print(f"\nOutput: {args.output}")


if __name__ == "__main__":
    main()
