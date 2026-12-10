"""
VoiceStudio-Colab 原生瀏覽器互動元件（零隧道、相容免費版 Colab）
===================================================================
採用 Colab 原生 `ipywidgets` ＋ `IPython.display.Audio`（絕不開 gradio.live 外部隧道），
提供：
1. 成果總覽卡片（總時長、響度 LUFS、耗時、檔案位置）。
2. 全片成品線上播放 ＋ 逐句文稿／品質守衛徽章／獨立單句播放器。
3. 輸入欲重抽句號（如 `2,5`）一鍵觸發 `--reroll` 單句重抽並無縫重組全片與 SRT。
4. 一鍵打包下載 ZIP（含 `_成品.wav` ＋ `_字幕草稿.srt`）並自動同步回 Google Drive `04_outputs/`。
"""

from __future__ import annotations

import html
import re
import shutil
import zipfile
from pathlib import Path
from typing import Callable, Optional, Set, Tuple

from voice_studio.batch_tts import BatchResult
from voice_studio.paths import is_colab_env


def parse_reroll_spec(spec: str) -> Set[int]:
    """容錯解析使用者輸入的重抽句號字串（例：'2, 5, 7'、'2、5'、'2 5'）為正整數集合。"""
    if not spec or not spec.strip():
        return set()
    nums: Set[int] = set()
    for tok in re.split(r"[\s,，、;；]+", spec.strip()):
        if not tok:
            continue
        if not tok.isdigit():
            raise ValueError(f"無效的句子編號「{tok}」，請輸入純數字並以逗號分隔（例如：2,5）")
        val = int(tok)
        if val <= 0:
            raise ValueError(f"句子編號須為正整數，收到：{val}")
        nums.add(val)
    return nums


def export_result_bundle(
    result: BatchResult,
    drive_outputs_root: Optional[Path] = None,
) -> Tuple[Path, Optional[Path]]:
    """
    將成品 WAV 與 SRT 字幕打包為單一 ZIP 檔；
    若提供 `drive_outputs_root` 且與本地輸出目錄不同，自動同步成品 WAV、SRT 與 ZIP 回 Google Drive。
    回傳：(local_zip_path, drive_output_dir_or_none)
    """
    if result.dry_run or result.master_wav_path is None or not result.master_wav_path.exists():
        raise FileNotFoundError("尚無可打包的成品 WAV 音檔（請確認未處於 Dry-Run 模式）")

    zip_path = result.output_dir / f"{result.job_name}_配音成品包.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(result.master_wav_path, arcname=result.master_wav_path.name)
        if result.srt_path and result.srt_path.exists():
            zf.write(result.srt_path, arcname=result.srt_path.name)

    drive_dest: Optional[Path] = None
    if drive_outputs_root is not None:
        drive_dest = Path(drive_outputs_root) / result.job_name
        if drive_dest.resolve() != result.output_dir.resolve():
            drive_dest.mkdir(parents=True, exist_ok=True)
            shutil.copy2(result.master_wav_path, drive_dest / result.master_wav_path.name)
            if result.srt_path and result.srt_path.exists():
                shutil.copy2(result.srt_path, drive_dest / result.srt_path.name)
            shutil.copy2(zip_path, drive_dest / zip_path.name)

    return zip_path, drive_dest


def _render_plain_text_fallback(result: BatchResult, zip_path: Optional[Path], drive_dest: Optional[Path]) -> None:
    """非 Notebook 環境下的純文字降級摘要輸出。"""
    print("\n================ 配音成果摘要 ================")
    print(f"任務：{result.job_name} | 總長：{result.total_duration_sec:.2f}s | {result.output_lufs:.2f} LUFS")
    if result.master_wav_path:
        print(f"全片 WAV：{result.master_wav_path}")
    if result.srt_path:
        print(f"SRT 字幕：{result.srt_path}")
    if zip_path:
        print(f"成品 ZIP：{zip_path}")
    if drive_dest:
        print(f"已同步至 Drive：{drive_dest}")
    for seg in result.segments:
        if seg.kind == "speech":
            tag = "[沿用]" if seg.reused else "[新產]"
            print(f"  [{seg.index:03d}] {tag} {seg.profile} | {seg.duration_sec:4.2f}s | {seg.raw_text}{seg.retry_note}")
    print("==============================================")


def render_batch_result_panel(
    result: BatchResult,
    reroll_fn: Optional[Callable[[Set[int]], BatchResult]] = None,
    drive_outputs_root: Optional[Path] = None,
) -> None:
    """
    在 Google Colab / Jupyter Notebook 渲染高質感原生互動面板：
    - 全片播放器 ＋ 一鍵下載 ZIP 並同步 Drive
    - 單句重抽（--reroll）輸入框與即時刷新按鈕
    - 逐句清單與獨立播放器（方便聽出哪一句需要重抽）
    """
    if result.dry_run:
        print("[Dry-Run 模式] 以上為分句與讀音替換預覽；請關閉 DRY_RUN 後重新執行 Step 3 進行真實配音。")
        return

    zip_path, drive_dest = export_result_bundle(result, drive_outputs_root=drive_outputs_root)

    try:
        import ipywidgets as widgets
        from IPython.display import Audio, HTML, clear_output, display
    except ImportError:
        _render_plain_text_fallback(result, zip_path, drive_dest)
        return

    container = widgets.Output()

    def _draw(cur_res: BatchResult, cur_zip: Path, cur_drive: Optional[Path]) -> None:
        with container:
            clear_output(wait=True)
            drive_info = (
                f"<div style='margin-top:4px;font-size:12px;color:#0F766E;'>"
                f"☁️ 已自動備份至個人 Google Drive：<code>{html.escape(str(cur_drive))}</code></div>"
                if cur_drive
                else ""
            )
            summary_html = f"""
            <div style="border:1px solid #CBD5E1;border-left:5px solid #2563EB;border-radius:10px;
                        padding:12px 16px;background:#F8FAFC;font-family:sans-serif;margin-bottom:10px;">
              <div style="font-size:16px;font-weight:700;color:#0F172A;margin-bottom:6px;">
                🎙️ 配音完成：{html.escape(cur_res.job_name)}
              </div>
              <div style="display:flex;gap:18px;flex-wrap:wrap;font-size:13px;color:#334155;">
                <span><b>全片時長</b>：{cur_res.total_duration_sec:.2f} 秒</span>
                <span><b>廣播響度</b>：{cur_res.output_lufs:.2f} LUFS</span>
                <span><b>取樣率</b>：{cur_res.sample_rate} Hz</span>
                <span><b>合成耗時</b>：{cur_res.elapsed_sec:.1f} 秒</span>
                <span><b>總句數</b>：{sum(1 for s in cur_res.segments if s.kind == 'speech')} 句</span>
              </div>
              {drive_info}
            </div>
            """
            display(HTML(summary_html))

            # 全片播放器
            display(HTML("<div style='font-weight:700;margin:6px 0 4px 0;color:#1E3A8A;'>▶ 全片母帶成品試聽（-16 LUFS）</div>"))
            assert cur_res.master_wav_path is not None
            display(Audio(filename=str(cur_res.master_wav_path), autoplay=False))

            # 操作按鈕列：下載 ZIP ＋ 單句重抽
            status_out = widgets.Output()

            btn_download = widgets.Button(
                description="📦 一鍵下載成品包 (WAV + SRT)",
                button_style="success",
                layout=widgets.Layout(width="250px", height="36px"),
            )

            def _on_download(_btn) -> None:
                with status_out:
                    clear_output(wait=True)
                    if is_colab_env():
                        from google.colab import files  # type: ignore

                        print(f"正在啟動瀏覽器下載：{cur_zip.name} ...")
                        files.download(str(cur_zip))
                    else:
                        print(f"成品包已儲存於本機：{cur_zip}")

            btn_download.on_click(_on_download)

            controls = [btn_download]

            if reroll_fn is not None:
                reroll_input = widgets.Text(
                    value="",
                    placeholder="輸入要重抽的句號，例如：2,5",
                    description="單句重抽：",
                    layout=widgets.Layout(width="320px", height="36px"),
                )
                btn_reroll = widgets.Button(
                    description="🔄 重抽並重組全片",
                    button_style="primary",
                    layout=widgets.Layout(width="170px", height="36px"),
                )

                def _on_reroll(_btn) -> None:
                    with status_out:
                        clear_output(wait=True)
                        try:
                            targets = parse_reroll_spec(reroll_input.value)
                            if not targets:
                                print("⚠️ 請先在左側輸入框填寫至少一個句子編號（例如：2,5）")
                                return
                            print(f"🔄 正在重抽第 {sorted(targets)} 句並重新執行 -16 LUFS 母帶合併與 SRT 對齊...")
                            new_res = reroll_fn(targets)
                            new_zip, new_drive = export_result_bundle(new_res, drive_outputs_root=drive_outputs_root)
                            _draw(new_res, new_zip, new_drive)
                        except Exception as exc:
                            print(f"❌ 重抽失敗：{exc}")

                btn_reroll.on_click(_on_reroll)
                controls.extend([reroll_input, btn_reroll])

            display(widgets.HBox(controls, layout=widgets.Layout(gap="10px", margin="10px 0")))
            display(status_out)

            # 逐句播放與核對區
            display(
                HTML(
                    "<div style='font-weight:700;margin:14px 0 6px 0;color:#0F172A;'>"
                    "🎧 逐句試聽與校對（若某句語氣不滿意，記下編號填入上方單句重抽）</div>"
                )
            )
            for seg in cur_res.segments:
                if seg.kind != "speech" or seg.wav_path is None or not seg.wav_path.exists():
                    continue
                badge = (
                    "<span style='background:#E2E8F0;color:#475569;padding:1px 6px;border-radius:4px;font-size:11px;'>沿用</span>"
                    if seg.reused
                    else "<span style='background:#DCFCE7;color:#166534;padding:1px 6px;border-radius:4px;font-size:11px;'>新生成</span>"
                )
                note_html = (
                    f" <span style='color:#B45309;font-size:12px;'>{html.escape(seg.retry_note)}</span>"
                    if seg.retry_note
                    else ""
                )
                row_html = (
                    f"<div style='margin-top:8px;padding:6px 10px;border-left:3px solid #94A3B8;"
                    f"background:#FFFFFF;font-size:13px;'>"
                    f"<b>[{seg.index:03d}]</b> {badge} "
                    f"<span style='color:#2563EB;font-weight:600;'>[{html.escape(seg.profile)} | {seg.speed:.2f}x | {seg.duration_sec:.2f}s]</span> "
                    f"{html.escape(seg.raw_text)}{note_html}</div>"
                )
                display(HTML(row_html))
                display(Audio(filename=str(seg.wav_path), autoplay=False))

    display(container)
    _draw(result, zip_path, drive_dest)


def render_prep_summary_card(summary) -> None:
    """在 Colab / Jupyter 渲染錄音健康度紅黃綠燈體檢儀表板（無 ipywidgets 時自動純文字降級）。"""
    color_map = {
        "OK": ("#15803D", "#F0FDF4", "🟢 綠燈・聲學品質優良"),
        "WARN": ("#B45309", "#FFFBEB", "🟡 黃燈・可訓練（已套用溫和降噪）"),
        "FAIL": ("#B91C1C", "#FEF2F2", "🔴 紅燈・建議改善錄音品質"),
    }
    fg, bg, label = color_map.get(summary.overall_status, ("#334155", "#F8FAFC", summary.overall_status))

    try:
        from IPython.display import HTML, display
    except ImportError:
        print(f"\n[{label}] 檔案數={summary.total_files} | 有效發聲={summary.total_speech_minutes:.1f} 分鐘")
        for rec in summary.recommendations:
            print(f"  - {rec}")
        return

    rec_items = "".join(f"<li>{html.escape(r)}</li>" for r in summary.recommendations)
    card_html = f"""
    <div style="border:1px solid {fg};border-left:5px solid {fg};border-radius:10px;
                padding:12px 16px;background:{bg};font-family:sans-serif;margin:8px 0;">
      <div style="font-size:15px;font-weight:700;color:{fg};margin-bottom:6px;">
        🩺 錄音母帶健康度體檢：{label}
      </div>
      <div style="display:flex;gap:18px;flex-wrap:wrap;font-size:13px;color:#1E293B;margin-bottom:6px;">
        <span><b>音檔數</b>：{summary.total_files} 支</span>
        <span><b>總有效發聲</b>：{summary.total_speech_minutes:.1f} 分鐘</span>
        <span><b>底噪中位數</b>：{summary.median_floor_before_db:.1f} dB → <b>{summary.median_floor_after_db:.1f} dB</b></span>
      </div>
      <ul style="margin:4px 0 0 18px;font-size:12.5px;color:#334155;">{rec_items}</ul>
    </div>
    """
    display(HTML(card_html))


def render_ref_audio_preview_panel(selected_refs: dict) -> None:
    """在 Colab 渲染自動推薦的 4 支黃金參考音試聽清單。"""
    try:
        from IPython.display import Audio, HTML, display
    except ImportError:
        for tone, info in selected_refs.items():
            print(f"  [{tone}] {info['ref_audio_filename']} ({info['duration_sec']}s) | {info['prompt_text']}")
        return

    display(
        HTML(
            "<div style='font-weight:700;font-size:15px;margin:10px 0 6px 0;color:#1E3A8A;'>"
            "🌟 自動推薦之 4 組黃金參考音試聽（已同步至 Google Drive ref_audios/）</div>"
        )
    )
    for tone, info in selected_refs.items():
        row = (
            f"<div style='margin-top:8px;padding:6px 10px;border-left:4px solid #0D9488;"
            f"background:#F0FDFA;font-size:13px;'>"
            f"<b>【{html.escape(str(tone))}】</b> "
            f"<span style='color:#475569;'>({info['duration_sec']:.2f}s | 底噪 {info['floor_db']:.1f} dB | 分數 {info['score']:.1f})</span><br>"
            f"{html.escape(str(info['prompt_text']))}</div>"
        )
        display(HTML(row))
        display(Audio(filename=str(info["ref_audio_path"]), autoplay=False))

