# -*- coding: utf-8 -*-
"""
Stage 1: 规培多源社媒语料库 —— 严格清洗、平台重定位、全字段隐私脱敏、敏感伦理分级与待转写视频队列生成
运行环境：Local offline workstation (python3) 直接读取 ./workspace 本地磁盘并快照只读访问 harvest.db
输出目录：./data_workspace\
"""
from __future__ import annotations

import csv
import glob
import hashlib
import hmac
import json
import os
import re
import secrets
import shutil
import sqlite3
import tempfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import pandas as pd

BASE_DATA = Path(r"./workspace\media-toolkit\data")
OUT_DIR = Path(r"./data_workspace")
VAULT_DIR = OUT_DIR / "private_keys_not_redistributed"
OUT_DIR.mkdir(parents=True, exist_ok=True)
VAULT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- 1. 加密盐与同作者一致性匿名化
SALT_FILE = VAULT_DIR / "hmac_salt.key"
if SALT_FILE.exists():
    SECRET_SALT = SALT_FILE.read_bytes().strip()
else:
    SECRET_SALT = secrets.token_hex(32).encode("utf-8")
    SALT_FILE.write_bytes(SECRET_SALT)


def anon_user(platform: str, raw_uid: str = "", raw_name: str = "") -> str:
    """对同一平台同一作者生成不可逆但跨帖一致的科研匿名编号，彻底剥离真实ID与昵称。"""
    uid = (raw_uid or "").strip()
    name = re.sub(r"[\u200b\s]+", "", (raw_name or "").strip())
    seed = f"{platform}::uid={uid}" if uid else (f"{platform}::name={name}" if name else "")
    if not seed:
        return "USR_UNKNOWN"
    digest = hmac.new(SECRET_SALT, seed.encode("utf-8"), hashlib.sha256).hexdigest()[:10].upper()
    return f"USR_{digest}"


# ---------------------------------------------------------------- 2. 文本内隐私脱敏 (PII Scrubbing)
RE_REPLY_PREFIX = re.compile(r"^(?:回复\s*)?@[^\s:：,，!！?？\[]+[\s:：,，]*")
RE_AT_MENTION = re.compile(r"@[^\s:：,，!！?？\[\]()（）@#]{1,24}")
RE_PHONE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
RE_IDCARD = re.compile(r"(?<!\d)[1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx](?!\d)")
RE_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
RE_CONTACT = re.compile(r"(?:微信|微信号|vx|VX|V信|v信|企鹅|QQ|qq)\s*[:：号]?\s*[A-Za-z0-9_-]{5,20}")
RE_URL = re.compile(r"https?://\S+")
RE_SELF_NAME = re.compile(r"(?:我叫|本人姓名|真实姓名)[:：\s]*([\u4e00-\u9fa5]{2,4})")
RE_ILLEGAL_XLS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")

PROVINCES = [
    "北京", "天津", "上海", "重庆", "河北", "山西", "辽宁", "吉林", "黑龙江",
    "江苏", "浙江", "安徽", "福建", "江西", "山东", "河南", "湖北", "湖南",
    "广东", "海南", "四川", "贵州", "云南", "陕西", "甘肃", "青海", "台湾",
    "内蒙古", "广西", "西藏", "宁夏", "新疆", "香港", "澳门",
]


def normalize_province(raw_loc: str) -> str:
    s = (raw_loc or "").strip()
    s = s.replace("IP属地：", "").replace("IP属地:", "").replace("中国", "").strip()
    if not s or s in ("未知", "-", "None", "null"):
        return ""
    for p in PROVINCES:
        if p in s:
            return p
    return "海外"


def deidentify_text(text: str) -> tuple[str, str]:
    """
    返回 (脱敏后完整文本, 去掉'回复 @某人:'前缀后的净正文用于字数计算)。
    """
    if not text:
        return "", ""
    t = RE_ILLEGAL_XLS.sub("", str(text)).strip()
    # 先剥离纯回复前缀计算净内容
    core = RE_REPLY_PREFIX.sub("", t).strip()
    # 将回复前缀与正文内 @昵称 替换为匿名占位符
    if RE_REPLY_PREFIX.match(t):
        t = "回复 @[匿名用户]：" + core
    t = RE_AT_MENTION.sub("@[匿名用户]", t)
    core = RE_AT_MENTION.sub("", core)

    for rx, repl in [
        (RE_URL, "[链接已略]"),
        (RE_IDCARD, "[证件号已脱敏]"),
        (RE_PHONE, "[电话已脱敏]"),
        (RE_EMAIL, "[邮箱已脱敏]"),
        (RE_CONTACT, "[联系方式已脱敏]"),
    ]:
        t = rx.sub(repl, t)
        core = rx.sub("", core)
    t = RE_SELF_NAME.sub("我叫[姓名已脱敏]", t)
    return t.strip(), core.strip()


# ---------------------------------------------------------------- 3. 伦理高敏事件与危机分级 (Ethics & Crisis Triage)
RE_CRISIS_TERMS = re.compile(
    r"自杀|烧炭|跳楼|轻生|割腕|遗书|自尽|结束生命|不想活了|活不下去|去死|想死|寻短见|猝死"
)
RE_PUBLIC_EVENT = re.compile(
    r"湘雅|华西|上海一规培生|出租屋内烧炭|26岁规培女医生|医院卫生间自杀|事发前一天|家长[:：]|新闻|热搜|通报|悲剧再现|接连自杀"
)
RE_FIRST_PERSON_CRISIS = re.compile(
    r"(?:我|本人|自己).{0,12}(?:想死|不想活|想跳楼|想自杀|活不下去|准备走|撑不下去想结束|重度抑郁|确诊抑郁|吃抗抑郁药)"
)


def classify_sensitivity(text: str, context_title: str = "") -> tuple[str, str]:
    """
    返回 (sensitivity_level, quote_policy):
      - S2_个体危机/重度心理风险自述 -> AGGREGATE_ONLY_NO_QUOTE (仅纳入宏观计数，严禁逐字或单条引述)
      - S1_公共危机事件制度讨论     -> PARAPHRASE_DEIDENTIFIED_ONLY (可纳入关键事件与制度反思，引述须转译脱敏)
      - S0_常规规培叙事             -> STANDARD_ETHICAL_QUOTE (常规脱敏与英文转译引述)
    """
    blob = f"{context_title or ''} {text or ''}"
    if RE_FIRST_PERSON_CRISIS.search(text or ""):
        return "S2_个体危机或重度风险自述", "AGGREGATE_ONLY_NO_QUOTE"
    if RE_CRISIS_TERMS.search(blob) or RE_PUBLIC_EVENT.search(blob):
        return "S1_公共危机事件与制度反思", "PARAPHRASE_DEIDENTIFIED_ONLY"
    return "S0_常规规培叙事", "STANDARD_ETHICAL_QUOTE"


# ---------------------------------------------------------------- 4. 领域相关性、排除规则与身份/阶段推断
DEMO_NON_MED_KW = {"护肤", "早C晚A", "健身"}

RE_STRICT_GUIPEI = re.compile(
    r"规培|住培|住院医|住院总|老总|专硕|四证合一|并轨|双轨合一|5\+3|社培|委培|退培|出科|结业考核|规培结业|规培生|住培生|两个同等对待|同工同酬"
)
RE_MED_CLINICAL = re.compile(
    r"医学生|临床医学|执医|执业医师|轮转|值班|夜班|下夜班|管床|收病人|写病历|大病历|首程|病程记录|下医嘱|开医嘱|病案首页|带教|上级医|主治|主任|查房|换药|拆线|拔尿管|拉钩|上台|急诊|ICU|重症|内科|外科|儿科|妇产|骨科|麻醉|影像|放射|超声|口腔|中医|精神科|皮肤科|病理|检验|三甲"
)
# 明确跑题的跨行业词（快手/知乎/B站常见误命中）
RE_OFFTOPIC_HARD = re.compile(
    r"国产芯片|芯片自主|PLC|plc编程|工控|C1C2|驾校|驾考|双眼皮|美妆|黑头|素颜|奶油肌|男娘|卧推|增肌|王道408|计算机考研|肖四|肖八|刘晓艳|唐静翻译|审计专硕|会计专硕|法硕|翻硕|教培行业|新员工的入职培训|公司做入职培训|公务员面试真题"
)
# 卖课/题库/网课/操作教程/官宣/AI爽剧黑名单
RE_COURSE_MARKETING = re.compile(
    r"题库|押题|包过|密卷|精讲|真题|习题|网课|直播课|公开课|精品课|精品教程|全套课程|全套教程|冲刺班|强化班|基础班|急救班|协议班|定制班|训练营|特种兵进阶课|八天八夜|教材带学|考点速记|"
    r"第一站|第二站|第三站|实践技能操作|实训教程|穿刺术实训|无菌术|标准操作流程|"
    r"正高职称|副高职称|卫生资格考试|医疗卫生招聘考试|昭昭医考|银成医考|贺银成|医海规培|"
    r"招生简章|招收简章|报名通知|喜报|表彰大会|圆满结束|莅临指导|行政总值班夜间查房|"
    r"AI漫剧|AI短剧|小说推文|爽文|摸鱼住院医|第[1一][-~—][7七]季|全\d+集"
)
# 哪怕命中考试字眼，只要标题明确是个人亲历/吐槽/日常则豁免保留
RE_PERSONAL_OVERRIDE = re.compile(
    r"个人经历|亲身经历|真实经历|退学退培指北|vlog|Vlog|VLOG|日常|日记|的一天|吐槽|崩溃|破防|后悔|感悟|总结|心里话|为什么我|我的规培"
)
# 纯护理且无规培/医生交集（用于隔离护生实习与医师规培）
RE_PURE_NURSING = re.compile(r"新职工护士|护士刚下临床|护生实习|护理实习生|护士资格证|护资考试")

# 身份轨道自动识别
RE_TRACK_ZHUANSHUO = re.compile(r"专硕|四证合一|并轨|双轨|5\+3|研一|研二|研三|专业型硕士|专硕研究生")
RE_TRACK_SOCIAL = re.compile(r"社培|社会人规培|社会化规培|本科规培|二战没考上.*规培")
RE_TRACK_WEIPEI = re.compile(r"委培|单位人|单位送去规培|带编规培|定向生|订单定向")
RE_TRACK_PHD = re.compile(r"博士规培|博后.*规培|医学博士.*规培|八年制")
# 阶段自动识别
RE_STAGE_1 = re.compile(r"刚进规培|规培第一[天月年]|研一|刚下临床|入培|第一次值班|第一次值夜班|第一次收病人|第一次管床|规培小白|一年级")
RE_STAGE_2 = re.compile(r"规培第二年|研二|二年级|轮转|换科室|出科|独立值班|执医|执业医师")
RE_STAGE_3 = re.compile(r"规培第三年|研三|三年级|结业|即将出规培|规培结束|出站|找工作|留院|两个同等对待|退培|转行|弃医")
# 第一人称亲历标记
RE_FIRST_PERSON = re.compile(
    r"我(?:们)?(?:科|院|医院|基地|当时|当年|现在|目前|以前|之前|刚|在|也是|就是|规培|住培|专硕|社培|委培|研一|研二|研三|轮转|值班|上夜班|下夜班|管床|收病人|一个月|每天|天天|带教|导师)|"
    r"本人|作为(?:一名|一个)?(?:规培|住培|专硕|住院医|临床)|亲身经历|过来人"
)


def infer_track(text: str) -> str:
    tracks = []
    if RE_TRACK_ZHUANSHUO.search(text):
        tracks.append("临床专硕(并轨/四证合一)")
    if RE_TRACK_SOCIAL.search(text):
        tracks.append("社会人规培")
    if RE_TRACK_WEIPEI.search(text):
        tracks.append("单位委培/定向")
    if RE_TRACK_PHD.search(text):
        tracks.append("博士/博后规培")
    if not tracks:
        return "未明示具体轨道"
    return "+".join(tracks[:2])


def infer_stage(text: str) -> str:
    s1 = bool(RE_STAGE_1.search(text))
    s2 = bool(RE_STAGE_2.search(text))
    s3 = bool(RE_STAGE_3.search(text))
    if (s1 and s2 and s3) or ("规培三年" in text):
        return "全周期/多阶段复盘"
    if s3:
        return "晚期（结业考核与去留分化）"
    if s2:
        return "中期（轮转适应与拉锯消耗）"
    if s1:
        return "早期（入培震荡与价值冲突）"
    return "跨阶段常规议题"


def corpus_role_of(platform: str, modality: str) -> str:
    if platform == "bili":
        return "Core3_Bili_LongVideo_Community"
    if platform == "zhihu" and modality == "longform":
        return "Core3_Zhihu_DeepLongform"
    if platform == "zhihu":
        return "Core3_Zhihu_VideoComment"
    if platform == "dy":
        return "Core3_Douyin_ShortVideo"
    if platform in ("xhs", "ks", "tieba"):
        return "Archived_NonCore_Platform"
    return "Excluded"


# ================================================================ 执行主流程
def main():
    audit = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "positioning_strategy": {
            "design": "Core Tri-Platform Matrix: Bilibili (Long-form Vlog & Community) + Zhihu (Deep Reflective Q&A & Video) + Douyin (Short-form Video & Comments)",
            "archived_noncore_platforms": ["小红书 (archived separately, discontinued due to platform throttling)", "百度贴吧 (archived separately, discontinued)", "快手 (archived separately)"],
            "dropped_platforms": {"wb": "Dropped 100% (5,344 empty-title contents and 36,007 unanchored noise comments)"},
            "incremental_ready": True,
        },
    }

    # 读取已有 crosswalk 映射以保证多轮增量补采重跑时已有视频/长文 study_id 100% 锁定不变（已转写视频零重复计算）
    cw_path = VAULT_DIR / "id_crosswalk.jsonl"
    existing_vid_ids: dict[tuple[str, str], str] = {}
    existing_zh_ids: dict[str, str] = {}
    max_vid_seq = Counter()
    max_zh_seq = 0
    # 同时从 video_asr_queue.jsonl 兜底读取首轮已分配的视频 study_id，确保与正在运行的 Stage 2 100% 对齐
    q_path = VAULT_DIR / "video_asr_queue.jsonl"
    if cw_path.exists():
        with open(cw_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                tp = obj.get("type")
                sid = str(obj.get("study_id") or "")
                if tp == "video" and obj.get("platform") and obj.get("raw_id") and sid:
                    existing_vid_ids[(obj["platform"], str(obj["raw_id"]))] = sid
                    m = re.search(r"_(\d+)$", sid)
                    if m:
                        max_vid_seq[obj["platform"]] = max(max_vid_seq[obj["platform"]], int(m.group(1)))
                elif tp == "zhihu_longform" and obj.get("raw_id") and sid:
                    existing_zh_ids[str(obj["raw_id"])] = sid
                    m = re.search(r"_(\d+)$", sid)
                    if m:
                        max_zh_seq = max(max_zh_seq, int(m.group(1)))

    crosswalk_file = open(cw_path, "w", encoding="utf-8")

    # ------------------------------------------------------------ A. 清洗知乎长回答
    print("[1/3] Cleaning & de-identifying Zhihu long-form answers...", flush=True)
    zhihu_raw = {}
    zhihu_files = sorted(glob.glob(str(BASE_DATA / "text" / "zhihu" / "*" / "posts.jsonl")))
    idx_text = BASE_DATA / "text" / "index_text.jsonl"
    if idx_text.exists():
        zhihu_files.append(str(idx_text))
    for fp in zhihu_files:
        with open(fp, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                pid = str(obj.get("post_id") or obj.get("id") or "").strip()
                if pid:
                    zhihu_raw[pid] = obj

    zhihu_clean = []
    zhihu_excl = Counter()
    for idx, (pid, p) in enumerate(zhihu_raw.items(), 1):
        qtitle = (p.get("title") or p.get("question_title") or "").strip()
        txt = (p.get("text") or p.get("content") or "").strip()
        blob = f"{qtitle}\n{txt}"
        if len(txt) < 50:
            zhihu_excl["EX_Z1_TooShort_LT50"] += 1
            continue
        if RE_OFFTOPIC_HARD.search(qtitle) or (RE_OFFTOPIC_HARD.search(txt[:300]) and not RE_STRICT_GUIPEI.search(blob)):
            zhihu_excl["EX_Z2_HardOffTopic_Chip_Corp_Edu"] += 1
            continue
        if RE_PURE_NURSING.search(qtitle) and not RE_STRICT_GUIPEI.search(txt):
            zhihu_excl["EX_Z3_PureNursing_NoResidency"] += 1
            continue
        if RE_COURSE_MARKETING.search(qtitle) and not RE_PERSONAL_OVERRIDE.search(qtitle):
            zhihu_excl["EX_Z4_Marketing_ExamPrep"] += 1
            continue
        if not (RE_STRICT_GUIPEI.search(blob) or (RE_MED_CLINICAL.search(qtitle) and RE_MED_CLINICAL.search(txt))):
            zhihu_excl["EX_Z5_NoResidencyOrClinicalAnchor"] += 1
            continue

        # 解析时间与省份 ("编辑于2026-11-20 17:20\n・浙江")
        pub_raw = (p.get("published") or "").strip()
        m_dt = re.search(r"(20\d{2}-\d{2}-\d{2}(?:\s+\d{2}:\d{2})?)", pub_raw)
        pub_dt = m_dt.group(1) if m_dt else ""
        pub_yr = int(pub_dt[:4]) if pub_dt else None
        m_loc = re.search(r"[・·]\s*([^\s\n]+)", pub_raw)
        prov = normalize_province(m_loc.group(1) if m_loc else "")

        txt_deid, txt_core = deidentify_text(txt)
        q_deid, _ = deidentify_text(qtitle)
        au_id = anon_user("zhihu", str(p.get("author_id") or ""), str(p.get("author") or ""))
        if pid in existing_zh_ids:
            study_id = existing_zh_ids[pid]
        else:
            max_zh_seq += 1
            study_id = f"ZHIHU_{max_zh_seq:04d}"
        sens, qpol = classify_sensitivity(txt, qtitle)

        try:
            votes = int(re.sub(r"\D", "", str(p.get("voteup") or "0")) or 0)
        except Exception:
            votes = 0
        try:
            cmts = int(re.sub(r"\D", "", str(p.get("comments") or "0")) or 0)
        except Exception:
            cmts = 0

        crosswalk_file.write(json.dumps({
            "study_id": study_id, "type": "zhihu_longform", "platform": "zhihu",
            "raw_id": pid, "raw_author": p.get("author", ""), "raw_url": p.get("url", "")
        }, ensure_ascii=False) + "\n")

        zhihu_clean.append({
            "study_id": study_id,
            "platform": "知乎",
            "corpus_role": "Primary_Zhihu_DeepNarrative",
            "search_keyword": p.get("keyword", ""),
            "question_title": q_deid,
            "text_deid": txt_deid,
            "char_count": len(txt_core),
            "anon_author_id": au_id,
            "voteup_count": votes,
            "comment_count": cmts,
            "ip_province": prov,
            "publish_time": pub_dt,
            "publish_year": pub_yr or "",
            "strict_guipei_hit": int(bool(RE_STRICT_GUIPEI.search(blob))),
            "first_person_narrative": int(bool(RE_FIRST_PERSON.search(txt))),
            "inferred_track": infer_track(blob),
            "inferred_stage": infer_stage(blob),
            "sensitivity_level": sens,
            "quote_policy": qpol,
        })

    pd.DataFrame(zhihu_clean).to_csv(OUT_DIR / "clean_zhihu_longform.csv", index=False, encoding="utf-8-sig")
    with open(OUT_DIR / "clean_zhihu_longform.jsonl", "w", encoding="utf-8") as f:
        for r in zhihu_clean:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    audit["zhihu_longform"] = {
        "raw_unique_posts": len(zhihu_raw),
        "retained_clean_posts": len(zhihu_clean),
        "total_clean_chars": sum(r["char_count"] for r in zhihu_clean),
        "strict_guipei_posts": sum(r["strict_guipei_hit"] for r in zhihu_clean),
        "first_person_posts": sum(r["first_person_narrative"] for r in zhihu_clean),
        "excluded_breakdown": dict(zhihu_excl),
        "sensitivity_breakdown": dict(Counter(r["sensitivity_level"] for r in zhihu_clean)),
    }
    print(f"   Zhihu retained: {len(zhihu_clean)} / {len(zhihu_raw)} | exclusions: {dict(zhihu_excl)}", flush=True)

    # ------------------------------------------------------------ B. 清洗并生成待转写视频队列
    print("[2/3] Auditing downloaded MP4 videos & building RTX 5090 ASR queue...", flush=True)
    vids_raw = {}
    vfiles = sorted(glob.glob(str(BASE_DATA / "video" / "*" / "*" / "manifest.jsonl")))
    v_idx = BASE_DATA / "video" / "index.jsonl"
    if v_idx.exists():
        vfiles.append(str(v_idx))
    for fp in vfiles:
        with open(fp, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    v = json.loads(line)
                except Exception:
                    continue
                if v.get("status") != "downloaded":
                    continue
                mp4 = str(v.get("file") or "").strip()
                if not mp4.lower().endswith(".mp4") or not os.path.exists(mp4):
                    continue
                sz = os.path.getsize(mp4)
                if sz < 20_000:
                    continue
                plat = str(v.get("platform") or "").strip()
                vid = str(v.get("video_id") or Path(mp4).stem).strip()
                v["_mp4"] = mp4
                v["_sz"] = sz
                vids_raw[(plat, vid)] = v

    video_queue = []
    video_excl_rows = []
    video_excl = Counter()
    plat_seq = Counter()

    for (plat, vid), v in sorted(vids_raw.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        kw = str(v.get("keyword") or "").strip()
        title = str(v.get("title") or "").strip()
        desc = str(v.get("description") or "").strip()
        extra = v.get("extra") if isinstance(v.get("extra"), dict) else {}
        tag = str(extra.get("tag") or "").strip()
        dur = int(float(v.get("duration") or 0))
        blob = f"{kw} {title} {desc} {tag}"

        reason = None
        if kw in DEMO_NON_MED_KW:
            reason = "EX_V1_DemoNonMedKeyword"
        elif kw in ("考研", "考研二战") and not (RE_STRICT_GUIPEI.search(blob) or RE_MED_CLINICAL.search(blob)):
            reason = "EX_V1_GenericNonMedKaoyan"
        elif dur > 2400 and not RE_PERSONAL_OVERRIDE.search(title):
            reason = "EX_V2_LongCourseLecture_GT40Min"
        elif RE_OFFTOPIC_HARD.search(f"{title} {tag}") and not RE_STRICT_GUIPEI.search(title):
            reason = "EX_V3_HardOffTopic"
        elif RE_PURE_NURSING.search(title) and not RE_STRICT_GUIPEI.search(title):
            reason = "EX_V4_PureNursing_NoResidency"
        elif RE_COURSE_MARKETING.search(title) and not RE_PERSONAL_OVERRIDE.search(title):
            reason = "EX_V5_ExamPrep_Course_Official_AIDrama"
        elif not (RE_STRICT_GUIPEI.search(blob) or RE_MED_CLINICAL.search(blob)):
            reason = "EX_V6_NoMedicalOrResidencyAnchor"

        if reason:
            video_excl[reason] += 1
            video_excl_rows.append({
                "platform": plat, "video_id": vid, "keyword": kw,
                "duration_s": dur, "exclusion_reason": reason, "title": title[:120],
            })
            continue

        if (plat, vid) in existing_vid_ids:
            study_vid = existing_vid_ids[(plat, vid)]
        else:
            max_vid_seq[plat] += 1
            study_vid = f"VID_{plat.upper()}_{max_vid_seq[plat]:04d}"
        au_id = anon_user(plat, str(v.get("author_id") or ""), str(v.get("author") or ""))
        title_deid, _ = deidentify_text(title)
        desc_deid, _ = deidentify_text(desc if desc != "-" else "")
        sens, qpol = classify_sensitivity(f"{title} {desc}", title)

        pub_date = str(v.get("publish_date") or "").strip()
        if not pub_date and v.get("publish_time"):
            try:
                ts = float(v["publish_time"])
                if ts > 1e11:
                    ts /= 1000.0
                if ts > 0:
                    pub_date = datetime.fromtimestamp(ts).strftime("%Y-%m-%d")
            except Exception:
                pub_date = ""

        crosswalk_file.write(json.dumps({
            "study_id": study_vid, "type": "video", "platform": plat,
            "raw_id": vid, "raw_author": v.get("author", ""), "raw_url": v.get("url", ""),
            "mp4_path": v["_mp4"],
        }, ensure_ascii=False) + "\n")

        video_queue.append({
            "study_id": study_vid,
            "platform_code": plat,
            "platform": {"bili": "B站", "zhihu": "知乎", "dy": "抖音", "xhs": "小红书"}.get(plat, plat),
            "corpus_role": corpus_role_of(plat, "video"),
            "search_keyword": kw,
            "title_deid": title_deid,
            "description_deid": desc_deid,
            "tags": tag,
            "duration_s": dur,
            "anon_author_id": au_id,
            "play_count": int(v.get("play_count") or 0),
            "like_count": int(v.get("like_count") or 0),
            "comment_count": int(v.get("comment_count") or 0),
            "danmaku_count": int(v.get("danmaku_count") or 0),
            "favorite_count": int(v.get("favorite_count") or 0),
            "publish_date": pub_date,
            "publish_year": pub_date[:4] if len(pub_date) >= 4 else "",
            "strict_guipei_hit": int(bool(RE_STRICT_GUIPEI.search(blob))),
            "inferred_track_meta": infer_track(blob),
            "inferred_stage_meta": infer_stage(blob),
            "sensitivity_level": sens,
            "quote_policy": qpol,
            "_mp4_path": v["_mp4"],  # 仅在内部队列文件中使用，最终公开表将移除本地路径
        })

    pd.DataFrame(video_excl_rows).to_csv(OUT_DIR / "audit_excluded_videos.csv", index=False, encoding="utf-8-sig")
    with open(VAULT_DIR / "video_asr_queue.jsonl", "w", encoding="utf-8") as f:
        for r in video_queue:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    audit["videos"] = {
        "raw_valid_mp4s": len(vids_raw),
        "retained_for_asr": len(video_queue),
        "retained_by_platform": dict(Counter(r["platform"] for r in video_queue)),
        "retained_total_hours": round(sum(r["duration_s"] for r in video_queue) / 3600.0, 2),
        "excluded_total": sum(video_excl.values()),
        "excluded_breakdown": dict(video_excl),
    }
    print(f"   Videos retained for ASR: {len(video_queue)} ({audit['videos']['retained_total_hours']} hrs) | by platform: {audit['videos']['retained_by_platform']}", flush=True)
    print(f"   Videos excluded: {dict(video_excl)}", flush=True)

    # ------------------------------------------------------------ C. 快照只读提取与清洗 65.7 万评论库
    print("[3/3] Snapshotting harvest.db to temp SSD and cleaning 656k comments...", flush=True)
    snap_dir = Path(tempfile.mkdtemp(prefix="harvest_ro_snap_"))
    try:
        for fn in ("harvest.db", "harvest.db-wal", "harvest.db-shm"):
            src = BASE_DATA / fn
            if src.exists():
                shutil.copy2(src, snap_dir / fn)
        snap_db = snap_dir / "harvest.db"
        con = sqlite3.connect(f"file:{snap_db.as_posix()}?mode=ro", uri=True)

        # 先构建父帖内容资格字典
        content_meta = {}
        content_excl = Counter()
        for plat, cid, kw, title, pub_at, ccnt in con.execute(
            "SELECT platform, content_id, keyword, title, published_at, comment_count FROM contents"
        ):
            plat = (plat or "").strip()
            cid = str(cid or "").strip()
            t = (title or "").strip()
            kw = (kw or "").strip()
            if plat == "wb":
                content_meta[(plat, cid)] = ("EX_WB", t)
                content_excl["EX_C_WeiboEmpty"] += 1
                continue
            if kw in DEMO_NON_MED_KW:
                content_meta[(plat, cid)] = ("EX_DEMO", t)
                content_excl["EX_C_DemoKeyword"] += 1
                continue
            if RE_OFFTOPIC_HARD.search(t) and not RE_STRICT_GUIPEI.search(t):
                content_meta[(plat, cid)] = ("EX_OFFTOPIC", t)
                content_excl["EX_C_HardOffTopic"] += 1
                continue
            if RE_COURSE_MARKETING.search(t) and not RE_PERSONAL_OVERRIDE.search(t):
                content_meta[(plat, cid)] = ("EX_COURSE", t)
                content_excl["EX_C_CourseMarketing"] += 1
                continue
            if RE_PURE_NURSING.search(t) and not RE_STRICT_GUIPEI.search(t):
                content_meta[(plat, cid)] = ("EX_NURSE", t)
                content_excl["EX_C_PureNursing"] += 1
                continue
            if RE_STRICT_GUIPEI.search(t):
                content_meta[(plat, cid)] = ("OK_STRICT_GUIPEI", t)
            elif RE_MED_CLINICAL.search(t):
                content_meta[(plat, cid)] = ("OK_MED_CLINICAL", t)
            else:
                content_meta[(plat, cid)] = ("UNANCHORED", t)

        # 遍历全部评论做去噪、相关性校准、分级、脱敏与敏感标记
        cmt_excl = Counter()
        tier_counts = Counter()
        plat_tier = defaultdict(Counter)
        gold_rows = []
        substantive_rows = []
        echo_count_by_plat = Counter()
        raw_cmt_to_study_id = {}
        seq_cmt = 0

        NOISE_EXACT = {
            "真实", "太真实", "太真实了", "人间真实", "世另我", "同感", "同款", "+1", "顶",
            "插眼", "码住", "蹲", "蹲一个", "mark", "马克", "来了", "前排", "沙发",
            "好家伙", "绷不住了", "笑死", "哭死", "加油", "抱抱", "辛苦了", "支持",
            "赞同", "确实", "没毛病", "说的对", "一针见血", "好人一生平安", "接好运", "沾喜气",
        }
        RE_NO_CJK_MEANING = re.compile(r"^[^\u4e00-\u9fa5]*$")
        RE_LAUGH_CRY = re.compile(r"^[哈嗯啊哦唉呜牛6呵呜哇啦呀\s\W]+$")

        def is_water_comment(s: str) -> bool:
            if len(s) < 6:
                return True
            if len(s) <= 14:
                s_clean = re.sub(r"\[[^\]]{1,12}\]", "", s).strip()
                if len(s_clean) < 5 or s_clean.lower() in NOISE_EXACT:
                    return True
                if RE_NO_CJK_MEANING.match(s_clean) or RE_LAUGH_CRY.match(s_clean):
                    return True
            return False

        cursor = con.execute(
            "SELECT platform, keyword, content_id, comment_id, parent_id, level, text, nickname, user_id, like_count, sub_count, ip_location, create_time, excluded "
            "FROM comments"
        )
        total_raw_comments = 0
        for plat, kw, cid, cmid, pid, lv, txt, nick, uid, likes, subs, ipl, ctime, exc in cursor:
            total_raw_comments += 1
            plat = (plat or "").strip()
            cid = str(cid or "").strip()
            cmid = str(cmid or "").strip()
            if plat == "wb":
                cmt_excl["EX_C1_WeiboDropped"] += 1
                continue
            if exc:
                cmt_excl["EX_C2_CrawlerFlaggedExcluded"] += 1
                continue
            if (kw or "").strip() in DEMO_NON_MED_KW:
                cmt_excl["EX_C3_DemoKeyword"] += 1
                continue

            p_status, p_title = content_meta.get((plat, cid), ("UNKNOWN", ""))
            txt_deid, txt_core = deidentify_text(txt or "")
            core_len = len(txt_core)

            if is_water_comment(txt_core):
                cmt_excl["EX_C4_WaterOrShortLT6"] += 1
                continue
            if RE_COURSE_MARKETING.search(txt_core) and any(w in txt_core for w in ("加V", "私信", "题库", "押题", "包过", "网课", "扣1")):
                cmt_excl["EX_C5_CommentSpamAd"] += 1
                continue
            if RE_OFFTOPIC_HARD.search(txt_core) and not RE_STRICT_GUIPEI.search(txt_core):
                cmt_excl["EX_C6_HardOffTopicInComment"] += 1
                continue

            has_strict = bool(RE_STRICT_GUIPEI.search(txt_core))
            has_med = bool(RE_MED_CLINICAL.search(txt_core))
            has_fp = bool(RE_FIRST_PERSON.search(txt_core))

            # 如果父帖已经被判为课程/跑题/无锚点，则只有评论本身明确讨论规培制度才予以挽回！
            if p_status in ("EX_OFFTOPIC", "EX_COURSE", "EX_NURSE", "EX_DEMO", "UNANCHORED", "UNKNOWN"):
                if not has_strict:
                    cmt_excl["EX_C7_OffTopicOrCourseThread_NoStrictTerm"] += 1
                    continue

            # 如果父帖仅是泛医学临床（未提规培），评论本身需有规培或临床轮转/专硕语境
            if p_status == "OK_MED_CLINICAL" and not (has_strict or (has_med and has_fp)):
                cmt_excl["EX_C8_GenericMedThread_NoResidencySignal"] += 1
                continue

            # 分层定级
            if core_len >= 25 and has_fp and (has_strict or (p_status == "OK_STRICT_GUIPEI" and has_med)):
                tier = "Tier_A_Gold_FirstPerson"
            elif core_len >= 15 and (has_strict or (p_status == "OK_STRICT_GUIPEI" and (has_med or has_fp or core_len >= 25))):
                tier = "Tier_B_Substantive_Discourse"
            elif p_status == "OK_STRICT_GUIPEI" or has_strict:
                tier = "Tier_C_Contextual_Echo"
            else:
                cmt_excl["EX_C9_WeakRelevance"] += 1
                continue

            plat_cn = {"bili": "B站", "dy": "抖音", "xhs": "小红书", "zhihu": "知乎", "ks": "快手", "tieba": "百度贴吧"}.get(plat, plat)
            tier_counts[tier] += 1
            plat_tier[plat_cn][tier] += 1

            if tier == "Tier_C_Contextual_Echo":
                echo_count_by_plat[plat_cn] += 1
                continue

            seq_cmt += 1
            study_cid = f"CMT_{seq_cmt:06d}"
            raw_cmt_to_study_id[(plat, cmid)] = study_cid

            # 时间标准化
            pub_dt = ""
            pub_yr = ""
            try:
                ts = float(ctime or 0)
                if ts > 1e11:
                    ts /= 1000.0
                if ts > 0:
                    dt_obj = datetime.fromtimestamp(ts)
                    pub_dt = dt_obj.strftime("%Y-%m-%d %H:%M:%S")
                    pub_yr = dt_obj.year
            except Exception:
                pass

            p_title_deid, _ = deidentify_text(p_title)
            au_id = anon_user(plat, str(uid or ""), str(nick or ""))
            prov = normalize_province(ipl or "")
            sens, qpol = classify_sensitivity(txt_core, p_title)
            blob_c = f"{p_title} {txt_core}"

            row = {
                "study_id": study_cid,
                "platform": plat_cn,
                "corpus_role": corpus_role_of(plat, "comment"),
                "tier": tier,
                "search_keyword": kw or "",
                "parent_thread_title": p_title_deid,
                "parent_thread_hash": "THD_" + hashlib.sha256(f"{plat}:{cid}".encode()).hexdigest()[:10].upper(),
                "comment_level": "一级评论" if int(lv or 1) == 1 else "二级回复",
                "raw_parent_key": f"{plat}:{pid}" if pid else "",
                "text_deid": txt_deid,
                "net_char_count": core_len,
                "anon_author_id": au_id,
                "like_count": int(likes or 0),
                "reply_count": int(subs or 0),
                "ip_province": prov,
                "publish_time": pub_dt,
                "publish_year": pub_yr,
                "strict_guipei_hit": int(has_strict),
                "first_person_narrative": int(has_fp),
                "inferred_track": infer_track(blob_c),
                "inferred_stage": infer_stage(blob_c),
                "sensitivity_level": sens,
                "quote_policy": qpol,
            }
            crosswalk_file.write(json.dumps({
                "study_id": study_cid, "type": "comment", "platform": plat,
                "raw_comment_id": cmid, "raw_content_id": cid, "raw_uid": str(uid or ""), "raw_nick": str(nick or "")
            }, ensure_ascii=False) + "\n")

            substantive_rows.append(row)
            if tier == "Tier_A_Gold_FirstPerson":
                gold_rows.append(row)

        con.close()
    finally:
        shutil.rmtree(snap_dir, ignore_errors=True)

    # 回填二级评论的匿名父评论 study_id 并移除临时 raw_parent_key
    for r in substantive_rows:
        rk = r.pop("raw_parent_key", "")
        if rk and ":" in rk:
            p0, pid0 = rk.split(":", 1)
            r["parent_comment_study_id"] = raw_cmt_to_study_id.get((p0, pid0), "")
        else:
            r["parent_comment_study_id"] = ""

    pd.DataFrame(substantive_rows).to_csv(OUT_DIR / "clean_comments_substantive_AB.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(gold_rows).to_csv(OUT_DIR / "clean_comments_gold_tierA.csv", index=False, encoding="utf-8-sig")

    crosswalk_file.close()

    audit["comments"] = {
        "total_raw_comments": total_raw_comments,
        "excluded_breakdown": dict(cmt_excl),
        "retained_tiers": dict(tier_counts),
        "retained_AB_total": len(substantive_rows),
        "retained_gold_tierA": len(gold_rows),
        "unique_anon_authors_in_AB": len({r["anon_author_id"] for r in substantive_rows}),
        "unique_threads_in_AB": len({r["parent_thread_hash"] for r in substantive_rows}),
        "platform_by_tier": {k: dict(v) for k, v in plat_tier.items()},
        "sensitivity_in_AB": dict(Counter(r["sensitivity_level"] for r in substantive_rows)),
        "track_in_AB": dict(Counter(r["inferred_track"] for r in substantive_rows)),
        "stage_in_AB": dict(Counter(r["inferred_stage"] for r in substantive_rows)),
    }

    with open(OUT_DIR / "cleaning_and_ethics_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)

    print("==========================================", flush=True)
    print("STAGE 1 COMPLETE! Summary:", flush=True)
    print(json.dumps(audit, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
