# -*- coding: utf-8 -*-
"""
Stage 2: RTX 5090 多线程预解码 + FunASR (Seaco-Paraformer + VAD + 标点 + 规培医学热词) 批量视频转写与实时脱敏管线
输入：./private_keys_not_redistributed\video_asr_queue.jsonl
输出：
  - ./data_workspace\clean_video_transcripts.jsonl (断点续跑增量落盘，完全脱敏)
  - ./data_workspace\clean_video_transcripts.csv   (汇总表，UTF-8-SIG)
  - ./private_keys_not_redistributed\raw_asr_backup.jsonl (内部原始备份)
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import pandas as pd

# 复用 Stage 1 的脱敏、身份/阶段推断与伦理敏感分级函数
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage1_clean_and_deid import (  # noqa: E402
    RE_COURSE_MARKETING,
    RE_FIRST_PERSON,
    RE_MED_CLINICAL,
    RE_PERSONAL_OVERRIDE,
    RE_STRICT_GUIPEI,
    classify_sensitivity,
    deidentify_text,
    infer_stage,
    infer_track,
)

FFMPEG = os.environ.get("FFMPEG_BIN", "ffmpeg")
OUT_DIR = Path(r"./data_workspace")
VAULT_DIR = OUT_DIR / "private_keys_not_redistributed"
QUEUE_FILE = VAULT_DIR / "video_asr_queue.jsonl"
CLEAN_JSONL = OUT_DIR / "clean_video_transcripts.jsonl"
RAW_BACKUP = VAULT_DIR / "raw_asr_backup.jsonl"
CLEAN_CSV = OUT_DIR / "clean_video_transcripts.csv"

HOTWORDS = (
    "规培 住培 规培生 住培生 住院医 住院医师规范化培训 专硕 临床专硕 四证合一 双轨合一 并轨 "
    "社培 社会人规培 委培 退培 执医 执业医师 执医证 规培证 出科 结业考核 住院总 老总 "
    "管床 收病人 写病历 写大病历 病史 首程 病程记录 下医嘱 开医嘱 病案首页 晨交班 早交班 大查房 "
    "带教 二线 二唤 主治 普外科 心内科 呼吸科 急诊科 骨科 妇产科 儿科 麻醉科 同工同酬 两个同等对待"
)


def extract_wav(item: dict, wav_dir: Path) -> tuple[dict, str | None, str]:
    mp4 = item.get("_mp4_path", "")
    sid = item["study_id"]
    if not mp4 or not os.path.exists(mp4):
        return item, None, "missing_mp4"
    out_wav = wav_dir / f"{sid}.wav"
    try:
        cp = subprocess.run(
            [FFMPEG, "-nostdin", "-y", "-i", mp4, "-vn", "-ac", "1", "-ar", "16000", "-f", "wav", str(out_wav)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=180,
        )
        if cp.returncode != 0 or not out_wav.exists() or out_wav.stat().st_size < 1000:
            return item, None, "no_audio_or_ffmpeg_err"
        return item, str(out_wav), "ok"
    except Exception as e:
        return item, None, f"exc:{e}"


def main():
    if not QUEUE_FILE.exists():
        print("ERROR: Queue file not found:", QUEUE_FILE, flush=True)
        sys.exit(1)

    queue = [json.loads(line) for line in open(QUEUE_FILE, encoding="utf-8") if line.strip()]
    done_ids = set()
    existing_rows = []
    if CLEAN_JSONL.exists():
        for line in open(CLEAN_JSONL, encoding="utf-8"):
            if line.strip():
                try:
                    obj = json.loads(line)
                    done_ids.add(obj["study_id"])
                    existing_rows.append(obj)
                except Exception:
                    pass

    todo = [x for x in queue if x["study_id"] not in done_ids]
    print(f"Total queued videos: {len(queue)} | Already done: {len(done_ids)} | Remaining: {len(todo)}", flush=True)

    if todo:
        import torch
        from funasr import AutoModel

        print("Loading FunASR Seaco-Paraformer + VAD + Punc on", torch.cuda.get_device_name(0), "...", flush=True)
        t_load = time.time()
        model = AutoModel(
            model="iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
            vad_model="iic/speech_fsmn_vad_zh-cn-16k-common-pytorch",
            punc_model="iic/punc_ct-transformer_zh-cn-common-vocab272727-pytorch",
            device="cuda:0",
            disable_update=True,
        )
        print(f"FunASR ready in {time.time()-t_load:.1f}s! Starting batch transcription...", flush=True)

        wav_dir = Path(tempfile.mkdtemp(prefix="guipei_asr_wav_"))
        f_clean = open(CLEAN_JSONL, "a", encoding="utf-8")
        f_raw = open(RAW_BACKUP, "a", encoding="utf-8")

        t_start = time.time()
        audio_sec_done = 0.0

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
                # 滑动窗口预提交音频解码，避免一次性塞爆临时盘同时让 GPU 零等待
                futures = []
                next_idx = 0
                PREFETCH = 16
                while next_idx < min(PREFETCH, len(todo)):
                    futures.append(pool.submit(extract_wav, todo[next_idx], wav_dir))
                    next_idx += 1

                for idx_done in range(len(todo)):
                    fut = futures.pop(0)
                    if next_idx < len(todo):
                        futures.append(pool.submit(extract_wav, todo[next_idx], wav_dir))
                        next_idx += 1

                    item, wav_path, st = fut.result()
                    raw_txt = ""
                    asr_status = st
                    if wav_path and os.path.exists(wav_path):
                        try:
                            res = model.generate(
                                input=wav_path,
                                batch_size_s=300,
                                hotword=HOTWORDS,
                                disable_pbar=True,
                            )
                            if res and isinstance(res, list):
                                raw_txt = " ".join(str(x.get("text", "")).strip() for x in res if x.get("text")).strip()
                            asr_status = "transcribed" if len(raw_txt) >= 15 else "low_speech_or_bgm"
                        except Exception as e:
                            asr_status = f"asr_err:{str(e)[:80]}"
                        finally:
                            try:
                                os.remove(wav_path)
                            except OSError:
                                pass

                    txt_deid, txt_core = deidentify_text(raw_txt)
                    dur = max(int(item.get("duration_s") or 0), 1)
                    audio_sec_done += dur
                    cps = round(len(txt_core) / dur, 2)

                    full_blob = f"{item.get('title_deid','')} {item.get('description_deid','')} {txt_core}"
                    # 转写后二次质检：识别标题没写“课程”但实际口播全是讲题/网课/无关的视频
                    is_lecture = bool(
                        len(txt_core) > 200
                        and re.search(r"这道题选|正确答案是|来看下一道题|考点总结|同学们翻开教材|考试大纲要求", txt_core)
                        and not RE_PERSONAL_OVERRIDE.search(item.get("title_deid", ""))
                    )
                    has_residency = bool(RE_STRICT_GUIPEI.search(full_blob) or RE_MED_CLINICAL.search(full_blob))
                    if is_lecture:
                        usable_class = "Excluded_PostASR_ExamLecture"
                    elif not has_residency:
                        usable_class = "Excluded_PostASR_OffTopic"
                    elif len(txt_core) >= 30:
                        usable_class = "Usable_Spoken_Narrative"
                    elif len(item.get("title_deid", "")) + len(item.get("description_deid", "")) >= 20:
                        usable_class = "Usable_VisualCaption_ShortVideo"
                    else:
                        usable_class = "LowText_BGM_Only"

                    sens, qpol = classify_sensitivity(full_blob, item.get("title_deid", ""))
                    out_row = {k: v for k, v in item.items() if not k.startswith("_")}
                    out_row.update({
                        "asr_status": asr_status,
                        "usable_class": usable_class,
                        "transcript_deid": txt_deid,
                        "transcript_char_count": len(txt_core),
                        "speech_chars_per_sec": cps,
                        "combined_narrative_deid": (
                            f"【标题】{item.get('title_deid','')}\n"
                            + (f"【简介】{item.get('description_deid','')}\n" if item.get("description_deid") else "")
                            + (f"【口播转写】{txt_deid}" if txt_deid else "")
                        ).strip(),
                        "strict_guipei_hit": int(bool(RE_STRICT_GUIPEI.search(full_blob))),
                        "first_person_narrative": int(bool(RE_FIRST_PERSON.search(full_blob))),
                        "inferred_track": infer_track(full_blob),
                        "inferred_stage": infer_stage(full_blob),
                        "sensitivity_level": sens,
                        "quote_policy": qpol,
                    })

                    f_clean.write(json.dumps(out_row, ensure_ascii=False) + "\n")
                    f_clean.flush()
                    f_raw.write(json.dumps({"study_id": item["study_id"], "transcript_raw": raw_txt}, ensure_ascii=False) + "\n")
                    f_raw.flush()
                    existing_rows.append(out_row)

                    if (idx_done + 1) % 10 == 0 or (idx_done + 1) == len(todo):
                        elapsed = time.time() - t_start
                        rt_factor = audio_sec_done / max(elapsed, 0.1)
                        rem_videos = len(todo) - (idx_done + 1)
                        avg_s_per_vid = elapsed / (idx_done + 1)
                        eta_min = (rem_videos * avg_s_per_vid) / 60.0
                        print(
                            f"[{idx_done+1}/{len(todo)}] {item['study_id']} ({item['platform']}) | "
                            f"dur={dur}s chars={len(txt_core)} class={usable_class} | "
                            f"speed={rt_factor:.1f}x RT | elapsed={elapsed/60:.1f}m ETA={eta_min:.1f}m",
                            flush=True,
                        )
        finally:
            f_clean.close()
            f_raw.close()
            shutil.rmtree(wav_dir, ignore_errors=True)

    # 导出最终脱敏 CSV 与转写统计摘要
    df = pd.DataFrame(existing_rows)
    df.to_csv(CLEAN_CSV, index=False, encoding="utf-8-sig")

    summary = {
        "total_processed_videos": len(existing_rows),
        "usable_class_breakdown": dict(Counter(r["usable_class"] for r in existing_rows)),
        "usable_by_platform": {
            p: dict(Counter(r["usable_class"] for r in existing_rows if r["platform"] == p))
            for p in ("B站", "知乎", "抖音", "小红书")
        },
        "total_transcript_chars": sum(r["transcript_char_count"] for r in existing_rows if r["usable_class"].startswith("Usable")),
        "sensitivity_breakdown": dict(Counter(r["sensitivity_level"] for r in existing_rows if r["usable_class"].startswith("Usable"))),
        "track_breakdown": dict(Counter(r["inferred_track"] for r in existing_rows if r["usable_class"].startswith("Usable"))),
        "stage_breakdown": dict(Counter(r["inferred_stage"] for r in existing_rows if r["usable_class"].startswith("Usable"))),
    }
    with open(OUT_DIR / "video_asr_audit.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("==========================================", flush=True)
    print("STAGE 2 VIDEO ASR COMPLETE! Summary:", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
