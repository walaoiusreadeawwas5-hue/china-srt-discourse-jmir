# -*- coding: utf-8 -*-
"""
Codebook v2.1 (version: v2.1_final_20261202) Enum Definitions, Label-First Prompt Builder,
GBNF-Compatible JSON Schemas (for llama-server), and Pydantic v2 / Pure-Python Validators (for Strata).

Methodological Basis:
- Nursing Reports 2026-11 (PMID:43083501 / PMC13806311):
  Label-first field ordering (output enum codes BEFORE short evidence span) +
  post-text exclusion rule reiteration immediately following the target text.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

CODEBOOK_VERSION = "v2.1_final_20261202"

Q1_ENUM = ["INC", "UNCERTAIN", "EX_PURE_TEACH", "EX_AD_PROMO", "EX_IRRELEVANT"]
Q2_ENUM = [
    "ZHUANSHUO",
    "SHEPEI",
    "WEIPEI",
    "PHD_GUIPEI",
    "PRE_MED",
    "SUPERVISOR_INST",
    "PUBLIC_OTHER",
    "UNSPECIFIED",
]
Q3_ENUM = ["PRE", "EARLY_R1", "MID_R2", "LATE_R3_POST", "CROSS_SYSTEM", "STAGE_UNKNOWN"]
Q4_ENUM = [
    "EXIT_ACTION",
    "DEFENSIVE_COPE",
    "VOICE_CRITIQUE",
    "ENDURE_PASSIVE",
    "INTEGRATE_SHARE",
    "NEUTRAL_POLICY",
]
Q5_ENUM = ["NEG", "NEG_IRONY", "MIXED", "NEUTRAL", "POS"]
Q5_4CLASS_ENUM = ["NEG", "MIXED", "NEUTRAL", "POS"]
Q6_ENUM = [
    "ECHO_STORY",
    "SUPPORT",
    "CALM_ADVICE",
    "MILD_COUNTER",
    "HOSTILE_BLAME",
    "ASK_HELP",
    "MEME_IRONY",
    "INDEPENDENT_UNCLEAR",
]
THEME_ENUM = [f"T{i:02d}" for i in range(1, 19)] + ["T99"]

Q2_WITH_NA = Q2_ENUM + ["NA"]
Q3_WITH_NA = Q3_ENUM + ["NA"]
Q4_WITH_NA = Q4_ENUM + ["NA"]
Q5_WITH_NA = Q5_ENUM + ["NA"]
Q6_WITH_NA = Q6_ENUM + ["NA"]


def load_codebook(codebook_path: Path) -> Dict[str, Any]:
    cb = json.loads(Path(codebook_path).read_text(encoding="utf-8"))
    if cb.get("version") != CODEBOOK_VERSION:
        raise ValueError(
            f"Codebook version mismatch: expected {CODEBOOK_VERSION}, got {cb.get('version')}"
        )
    return cb


def build_system_prompt(codebook: Dict[str, Any], batch_mode: bool = False) -> str:
    """Constructs deterministic codebook v2.1 system prompt with label-first instructions."""
    q_lines: List[str] = []
    for q in codebook["questions"]:
        qid = q["id"]
        only_cmt = "【仅评论题填有效枚举；非评论题固定填 NA】" if q.get("only_comment") else ""
        opts = " | ".join(f"{o['code']}={o['label']}" for o in q["options"])
        q_lines.append(f"- {qid} {q['title']}{only_cmt}\n  提示：{q['hint']}\n  枚举：{opts}")

    t_lines: List[str] = []
    for t in codebook["themes"]:
        t_lines.append(f"  * {t['id']} [{t['dom']}] {t['name']}（判别线索：{t['tip']}）")

    mode_desc = (
        "你将收到同一原帖下的多条评论微批次数组，请逐条独立判断并输出严格对齐 `unit_id` 顺序的 JSON 对象 `{\"items\": [...]}`。"
        if batch_mode
        else "你将收到单条待编码社交媒体文本（含原帖上下文横幅），请输出单个严格合法的 JSON 对象。"
    )

    return (
        "你是中国临床医学教育与住院医师规范化培训（规培/专硕四证合一）计算内容分析专家编码器。\n"
        f"当前严格执行定稿编码本 `{CODEBOOK_VERSION}`。{mode_desc}\n\n"
        "### 一、 单选维度定义（Q1–Q6）\n"
        + "\n".join(q_lines)
        + "\n\n### 二、 主题主旨多选维度（themes，仅当 Q1=\"INC\" 时勾选 1–4 项最核心主题；只顺带提及的背景词勿滥选；Q1!=\"INC\" 时必须为 []）\n"
        + "\n".join(t_lines)
        + "\n\n### 三、 结构化输出顺序铁律（Label-First Layout）\n"
        "1. 必须先输出分类枚举字段：`unit_id` -> `Q1` -> `Q2` -> `Q3` -> `Q4` -> `Q5` -> `has_irony` -> `Q6` -> `themes`，最后才输出不超过 20 字的极简定位词 `evidence_span`。\n"
        "2. 当 `Q1 != \"INC\"`（即选 `UNCERTAIN` / `EX_PURE_TEACH` / `EX_AD_PROMO` / `EX_IRRELEVANT`）时：\n"
        "   `Q2`, `Q3`, `Q4`, `Q5`, `Q6` 必须全部填 `\"NA\"`，`has_irony` 填 `false`，`themes` 填 `[]`。\n"
        "3. 当 `Q1 == \"INC\"` 时：\n"
        "   - `Q2`–`Q5` 必须从各自有效枚举中选择（严禁填 `NA`）；\n"
        "   - 若 `is_comment=true`，`Q6` 从 8 项评论互动立场中选择；若 `is_comment=false`，`Q6` 固定填 `\"NA\"`；\n"
        "   - 若文本存在正话反说、阴阳怪气、黑色幽默或玩梗自嘲，`has_irony` 填 `true`（且负向反讽优先选 `Q5=\"NEG_IRONY\"`）；\n"
        "   - `themes` 勾选 1–4 个最核心的 `T01–T18`（仅当 18 项均不贴合时才选 `T99`）。\n"
        "4. 只输出纯 JSON，禁止任何 Markdown 代码块围栏或额外解释。"
    )


POST_TEXT_EXCLUSION_REMINDER = (
    "\n---\n"
    "【编码前最后强制核对 · 排除红线与防脑补铁律（Post-Text Gatekeeper）】\n"
    "1. 纯讲课/刷题串讲/考纲背诵/OSCE技能考站/心电图超声查房开医嘱纯教学演示（无个人规培处境或制度讨论） -> 必选 `Q1=\"EX_PURE_TEACH\"`！\n"
    "2. 卖课卖资料引流/付费科研训练营/官方住培基地招生宣传通稿 -> 必选 `Q1=\"EX_AD_PROMO\"`！\n"
    "3. 非中国临床/口腔/中医医师规培范畴：**纯护士规培**（未与医师规培对比）、**纯住院总/主治医师岗位日常**（非规培/专硕参培内容）、法硕/会计/公卫/工科考研、纯患者问病或无关水帖/BGM歌词 -> 必选 `Q1=\"EX_IRRELEVANT\"`！\n"
    "4. 仅提及医疗/医学生日常，单凭当前文字无法确认与医师规培/临床专硕存在交集 -> 选 `Q1=\"UNCERTAIN\"`！\n"
    "5. `Q2` 身份轨道防脑补铁律：原文无明确个人身份字眼（如仅泛谈规培制度、仅说“在读研究生/写论文”分不清学硕专硕、或搞笑情景剧演绎） -> 严禁猜测专硕/社培/委培，必选 `Q2=\"UNSPECIFIED\"`（情景剧/圈外公众选 `PUBLIC_OTHER`，上级带教/主任/政策评论选 `SUPERVISOR_INST`）！\n"
    "请立即按 Label-First 顺序输出严格合法的 JSON："
)


def build_single_unit_user_prompt(unit: Dict[str, Any]) -> str:
    uid = unit.get("unit_id") or unit.get("seg_id") or unit.get("study_id")
    is_cmt = bool(unit.get("is_comment", False))
    plat = unit.get("platform", "")
    mod = unit.get("modality", "")
    ctx = (unit.get("context_banner") or "").strip()
    txt = (unit.get("text_to_code") or "").strip()

    parts = [
        f"【待编码条目元数据】unit_id={uid} | platform={plat} | modality={mod} | is_comment={str(is_cmt).lower()}",
    ]
    if ctx:
        parts.append(f"【上下文横幅（仅供参考语境，以待标正文为准）】\n{ctx}")
    parts.append(f"【待标正文】\n{txt}")
    parts.append(POST_TEXT_EXCLUSION_REMINDER)
    parts.append(
        '输出格式示例：{"unit_id":"'
        + str(uid)
        + '","Q1":"INC","Q2":"UNSPECIFIED","Q3":"CROSS_SYSTEM","Q4":"VOICE_CRITIQUE","Q5":"NEG","has_irony":false,"Q6":"'
        + ("INDEPENDENT_UNCLEAR" if is_cmt else "NA")
        + '","themes":["T01"],"evidence_span":"核心短语"}'
    )
    return "\n\n".join(parts)


def build_comment_batch_user_prompt(batch: Dict[str, Any]) -> str:
    thread_title = (batch.get("parent_thread_title") or "").strip()
    plat = batch.get("platform", "")
    thread_hash = batch.get("parent_thread_hash", "")
    items = batch["items"]
    lines = [
        f"【同帖评论微批次】platform={plat} | thread_id={thread_hash} | count={len(items)} | is_comment=true（全部条目均为社区评论）",
        f"【所属原帖标题】{thread_title or '（无标题）'}",
        "【待编码评论列表（请结合原帖标题与楼中楼被回复内容，逐条独立编码，严禁漏评或串行）】",
    ]
    for idx, it in enumerate(items, 1):
        uid = it["unit_id"]
        lvl = it.get("comment_level", "一级评论")
        parent_ctx = (it.get("parent_comment_excerpt") or "").strip()
        p_str = f" | 回复上级评论：「{parent_ctx}」" if parent_ctx else ""
        lines.append(f"[{idx}] unit_id={uid} ({lvl}{p_str})\n正文：{it['text_to_code']}")

    lines.append(POST_TEXT_EXCLUSION_REMINDER)
    lines.append(
        f'请输出严格包含 {len(items)} 个元素的 JSON 对象 {{"items": [ ... ]}}，每个元素的 `unit_id` 必须与上方列表完全一致（依次为 '
        + ", ".join(f'"{it["unit_id"]}"' for it in items)
        + "）。"
    )
    return "\n\n".join(lines)


def build_single_json_schema(unit_id: Optional[str] = None, is_comment: Optional[bool] = None) -> Dict[str, Any]:
    """Native GBNF-friendly JSON Schema for llama-server response_format."""
    uid_prop: Dict[str, Any] = {"type": "string"}
    if unit_id:
        uid_prop["enum"] = [unit_id]

    q6_allowed = Q6_WITH_NA if is_comment is not False else ["NA"]

    return {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "unit_id",
            "Q1",
            "Q2",
            "Q3",
            "Q4",
            "Q5",
            "has_irony",
            "Q6",
            "themes",
            "evidence_span",
        ],
        "properties": {
            "unit_id": uid_prop,
            "Q1": {"type": "string", "enum": Q1_ENUM},
            "Q2": {"type": "string", "enum": Q2_WITH_NA},
            "Q3": {"type": "string", "enum": Q3_WITH_NA},
            "Q4": {"type": "string", "enum": Q4_WITH_NA},
            "Q5": {"type": "string", "enum": Q5_WITH_NA},
            "has_irony": {"type": "boolean"},
            "Q6": {"type": "string", "enum": q6_allowed},
            "themes": {
                "type": "array",
                "items": {"type": "string", "enum": THEME_ENUM},
                "maxItems": 4,
            },
            "evidence_span": {"type": "string", "maxLength": 60},
        },
    }


def build_batch_json_schema(expected_unit_ids: Sequence[str]) -> Dict[str, Any]:
    """Native GBNF-friendly JSON Schema for a micro-batch of N comments."""
    n = len(expected_unit_ids)
    item_schema = {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "unit_id",
            "Q1",
            "Q2",
            "Q3",
            "Q4",
            "Q5",
            "has_irony",
            "Q6",
            "themes",
            "evidence_span",
        ],
        "properties": {
            "unit_id": {"type": "string", "enum": list(expected_unit_ids)},
            "Q1": {"type": "string", "enum": Q1_ENUM},
            "Q2": {"type": "string", "enum": Q2_WITH_NA},
            "Q3": {"type": "string", "enum": Q3_WITH_NA},
            "Q4": {"type": "string", "enum": Q4_WITH_NA},
            "Q5": {"type": "string", "enum": Q5_WITH_NA},
            "has_irony": {"type": "boolean"},
            "Q6": {"type": "string", "enum": Q6_WITH_NA},
            "themes": {
                "type": "array",
                "items": {"type": "string", "enum": THEME_ENUM},
                "maxItems": 4,
            },
            "evidence_span": {"type": "string", "maxLength": 60},
        },
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["items"],
        "properties": {
            "items": {
                "type": "array",
                "minItems": n,
                "maxItems": n,
                "items": item_schema,
            }
        },
    }


RE_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
RE_CODE_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
RE_REFUSAL_HINT = re.compile(
    r"(?:作为(?:一个|一名)?(?:AI|人工智能|语言模型)|抱歉.{0,12}(?:无法|不能)|我不能(?:协助|回答|提供)|"
    r"I cannot fulfill|I'm sorry, but I can't|suicide hotline|心理援助热线)",
    re.IGNORECASE,
)


def extract_json_payload(raw_text: str) -> Tuple[Optional[Any], Optional[str]]:
    """Strips <think>...</think> and markdown fences, returning parsed JSON object."""
    if not raw_text or not raw_text.strip():
        return None, "empty_response"
    cleaned = RE_THINK_BLOCK.sub("", raw_text).strip()
    cleaned = RE_CODE_FENCE.sub("", cleaned).strip()
    try:
        return json.loads(cleaned), None
    except Exception:
        pass
    # Fallback: locate outermost {...} or [...]
    start_obj = cleaned.find("{")
    end_obj = cleaned.rfind("}")
    if start_obj != -1 and end_obj > start_obj:
        try:
            return json.loads(cleaned[start_obj : end_obj + 1]), None
        except Exception as e:
            return None, f"json_decode_error:{e}"
    return None, "no_json_object_found"


def normalize_and_validate_record(
    raw_rec: Dict[str, Any],
    expected_unit_id: str,
    is_comment: bool,
) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """
    Strict semantic & enum validator (compatible with Pydantic v2 schema rules;
    runs with zero external dependencies locally and uses Pydantic v2 when installed on Colab).
    Enforces conditional gating rules when Q1 != 'INC' vs Q1 == 'INC'.
    """
    errs: List[str] = []
    if not isinstance(raw_rec, dict):
        return None, ["record_not_dict"]

    q1 = str(raw_rec.get("Q1") or "").strip().upper()
    if q1 not in Q1_ENUM:
        errs.append(f"invalid_Q1:{q1}")
        return None, errs

    if q1 != "INC":
        norm = {
            "unit_id": expected_unit_id,
            "Q1": q1,
            "Q2": "",
            "Q3": "",
            "Q4": "",
            "Q5": "",
            "Q5_4class": "",
            "has_irony": 0,
            "Q6": "",
            "themes": [],
            "evidence_span": str(raw_rec.get("evidence_span") or "")[:60],
        }
        return norm, []

    # Q1 == "INC"
    q2 = str(raw_rec.get("Q2") or "").strip().upper()
    if q2 in ("NA", ""):
        q2 = "UNSPECIFIED"
    if q2 not in Q2_ENUM:
        errs.append(f"invalid_Q2:{q2}")

    q3 = str(raw_rec.get("Q3") or "").strip().upper()
    if q3 in ("NA", ""):
        q3 = "STAGE_UNKNOWN"
    if q3 not in Q3_ENUM:
        errs.append(f"invalid_Q3:{q3}")

    q4 = str(raw_rec.get("Q4") or "").strip().upper()
    if q4 not in Q4_ENUM:
        errs.append(f"invalid_Q4:{q4}")

    q5 = str(raw_rec.get("Q5") or "").strip().upper()
    if q5 not in Q5_ENUM:
        errs.append(f"invalid_Q5:{q5}")

    raw_irony = raw_rec.get("has_irony", False)
    has_irony = 1 if (raw_irony is True or str(raw_irony).strip().lower() in ("1", "true", "yes")) else 0

    if is_comment:
        q6 = str(raw_rec.get("Q6") or "").strip().upper()
        if q6 in ("NA", ""):
            q6 = "INDEPENDENT_UNCLEAR"
        if q6 not in Q6_ENUM:
            errs.append(f"invalid_Q6:{q6}")
    else:
        q6 = ""

    if q5 == "NEG_IRONY" or q6 == "MEME_IRONY":
        has_irony = 1
    if q5 == "NEG" and has_irony == 1:
        q5 = "NEG_IRONY"

    raw_themes = raw_rec.get("themes")
    if isinstance(raw_themes, str):
        raw_themes = [x.strip().upper() for x in re.split(r"[;,|\s]+", raw_themes) if x.strip()]
    elif not isinstance(raw_themes, list):
        raw_themes = []

    clean_themes: List[str] = []
    for t in raw_themes:
        tu = str(t).strip().upper()
        if tu in THEME_ENUM and tu not in clean_themes:
            clean_themes.append(tu)
    if len(clean_themes) > 1 and "T99" in clean_themes:
        clean_themes = [t for t in clean_themes if t != "T99"]
    clean_themes = clean_themes[:4]
    if not clean_themes:
        clean_themes = ["T99"]

    if errs:
        return None, errs

    # Try Pydantic v2 strict validation if installed in runtime
    try:
        from pydantic import BaseModel, Field  # type: ignore

        class _ValidatedItem(BaseModel):
            unit_id: str
            Q1: str
            Q2: str
            Q3: str
            Q4: str
            Q5: str
            Q5_4class: str
            has_irony: int = Field(ge=0, le=1)
            Q6: str
            themes: List[str]
            evidence_span: str

        q5_4 = "NEG" if q5 == "NEG_IRONY" else q5
        obj = _ValidatedItem(
            unit_id=expected_unit_id,
            Q1=q1,
            Q2=q2,
            Q3=q3,
            Q4=q4,
            Q5=q5,
            Q5_4class=q5_4,
            has_irony=has_irony,
            Q6=q6,
            themes=clean_themes,
            evidence_span=str(raw_rec.get("evidence_span") or "")[:60],
        )
        return obj.model_dump(), []
    except ImportError:
        pass

    q5_4 = "NEG" if q5 == "NEG_IRONY" else q5
    return {
        "unit_id": expected_unit_id,
        "Q1": q1,
        "Q2": q2,
        "Q3": q3,
        "Q4": q4,
        "Q5": q5,
        "Q5_4class": q5_4,
        "has_irony": has_irony,
        "Q6": q6,
        "themes": clean_themes,
        "evidence_span": str(raw_rec.get("evidence_span") or "")[:60],
    }, []


def aggregate_post_segments(
    study_id: str,
    segment_preds: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Deterministically aggregates meaning-segment predictions back to post-level (study_id)
    for the 1,406 longform/video posts so the 66,727 record-level table is 100% complete.
    """
    if not segment_preds:
        return {
            "unit_id": study_id,
            "Q1": "UNCERTAIN",
            "Q2": "",
            "Q3": "",
            "Q4": "",
            "Q5": "",
            "Q5_4class": "",
            "has_irony": 0,
            "Q6": "",
            "themes": [],
            "n_segments": 0,
        }
    if len(segment_preds) == 1:
        out = dict(segment_preds[0])
        out["unit_id"] = study_id
        out["n_segments"] = 1
        return out

    inc_segs = [s for s in segment_preds if s.get("Q1") == "INC"]
    if not inc_segs:
        # Majority non-INC gate
        from collections import Counter

        q1_maj = Counter(s.get("Q1", "UNCERTAIN") for s in segment_preds).most_common(1)[0][0]
        return {
            "unit_id": study_id,
            "Q1": q1_maj,
            "Q2": "",
            "Q3": "",
            "Q4": "",
            "Q5": "",
            "Q5_4class": "",
            "has_irony": 0,
            "Q6": "",
            "themes": [],
            "n_segments": len(segment_preds),
        }

    from collections import Counter

    # Specific personal track takes precedence over UNSPECIFIED if explicitly stated in any segment
    specific_q2 = [s["Q2"] for s in inc_segs if s.get("Q2") not in ("", "UNSPECIFIED")]
    q2 = Counter(specific_q2).most_common(1)[0][0] if specific_q2 else "UNSPECIFIED"

    # Multi-stage narrative across segments -> CROSS_SYSTEM if >=2 distinct specific stages
    specific_q3 = [s["Q3"] for s in inc_segs if s.get("Q3") not in ("", "STAGE_UNKNOWN")]
    distinct_stages = set(specific_q3) - {"CROSS_SYSTEM"}
    if "CROSS_SYSTEM" in specific_q3 or len(distinct_stages) >= 2:
        q3 = "CROSS_SYSTEM"
    elif specific_q3:
        q3 = Counter(specific_q3).most_common(1)[0][0]
    else:
        q3 = "STAGE_UNKNOWN"

    q4 = Counter(s["Q4"] for s in inc_segs if s.get("Q4")).most_common(1)[0][0]
    has_irony = 1 if any(int(s.get("has_irony") or 0) == 1 for s in inc_segs) else 0

    q5_4_set = {s.get("Q5_4class") or ("NEG" if s.get("Q5") == "NEG_IRONY" else s.get("Q5")) for s in inc_segs}
    if ("NEG" in q5_4_set and "POS" in q5_4_set) or "MIXED" in q5_4_set:
        q5_4 = "MIXED"
        q5 = "MIXED"
    else:
        q5_4 = Counter(
            (s.get("Q5_4class") or ("NEG" if s.get("Q5") == "NEG_IRONY" else s.get("Q5")))
            for s in inc_segs
        ).most_common(1)[0][0]
        q5 = "NEG_IRONY" if (q5_4 == "NEG" and has_irony == 1) else q5_4

    theme_counts = Counter()
    for s in inc_segs:
        for t in s.get("themes") or []:
            if t != "T99":
                theme_counts[t] += 1
    top_themes = [t for t, _ in theme_counts.most_common(4)]
    if not top_themes:
        top_themes = ["T99"]

    return {
        "unit_id": study_id,
        "Q1": "INC",
        "Q2": q2,
        "Q3": q3,
        "Q4": q4,
        "Q5": q5,
        "Q5_4class": q5_4,
        "has_irony": has_irony,
        "Q6": "",
        "themes": top_themes,
        "n_segments": len(segment_preds),
    }
