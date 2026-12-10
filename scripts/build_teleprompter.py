"""
從《docs/universal_script_zh_tw.md》自動建置單檔免安裝線上提詞機網頁（GitHub Pages 直接託管）：
  輸入：docs/universal_script_zh_tw.md
  輸出：docs/index.html

執行方式：
  python scripts/build_teleprompter.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
MASTER_MD = ROOT / "docs" / "universal_script_zh_tw.md"
OUT_HTML = ROOT / "docs" / "index.html"

COLAB_TRAIN_URL = (
    "https://colab.research.google.com/github/brentbiotech/voice-studio-colab/blob/main/"
    "notebooks/01_%E8%81%B2%E9%9F%B3%E5%BB%BA%E6%A8%A1%E5%B7%A5%E4%BD%9C%E5%AE%A4_Colab.ipynb"
)
COLAB_TTS_URL = (
    "https://colab.research.google.com/github/brentbiotech/voice-studio-colab/blob/main/"
    "notebooks/02_%E4%B8%AD%E8%8B%B1%E6%89%B9%E6%AC%A1%E9%85%8D%E9%9F%B3%E5%B7%A5%E4%BD%9C%E5%AE%A4_Colab.ipynb"
)
GITHUB_REPO_URL = "https://github.com/brentbiotech/voice-studio-colab"


def strip_md_inline(s: str) -> str:
    s = re.sub(r"\*\*(.+?)\*\*", r"\1", s)
    s = re.sub(r"\*(.+?)\*", r"\1", s)
    s = re.sub(r"`(.+?)`", r"\1", s)
    return s.strip()


def parse_universal_md(path: Path) -> List[Dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    sections = re.split(r"(?m)^##\s+(Unit\s+\d+｜.+)$", text)
    units: List[Dict[str, Any]] = []

    for idx in range(1, len(sections), 2):
        header = strip_md_inline(sections[idx])
        body = re.split(r"(?m)^##\s+", sections[idx + 1])[0]
        m = re.match(r"Unit\s+(\d+)｜(.+)", header)
        if not m:
            continue
        unit_num = int(m.group(1))
        title = m.group(2).strip()
        is_free = "自由口說" in title

        tips: List[str] = []
        filename = f"unit{unit_num:02d}{'_free' if is_free else ''}.wav"
        lines_out: List[Dict[str, Any]] = []

        for raw in body.splitlines():
            line = raw.strip()
            if not line or line == "---":
                continue
            if line.startswith(">"):
                content = strip_md_inline(line.lstrip(">").strip())
                fm = re.search(r"(unit\d+(?:_free)?\.wav)", content)
                if fm:
                    filename = fm.group(1)
                if "錄音提示" in content:
                    tips.append(re.sub(r"^錄音提示[：:]\s*", "", content))
                continue

            sm = re.match(r"^\d+\.\s+(.+)$", line)
            if sm:
                raw_sent = sm.group(1).strip()
                ref_type = ""
                rm = re.search(r"`?★\s*參考音[：:]\s*([^`]+)`?", raw_sent)
                if rm:
                    ref_type = rm.group(1).strip()
                    raw_sent = re.sub(r"`?★\s*參考音[：:]\s*[^`]+`?", "", raw_sent).strip()
                lines_out.append(
                    {
                        "text": strip_md_inline(raw_sent),
                        "refType": ref_type,
                        "isFreeTalk": is_free,
                    }
                )

        units.append(
            {
                "id": f"u{unit_num:02d}",
                "code": f"Unit {unit_num:02d}",
                "title": title,
                "filename": filename,
                "tip": " ".join(tips),
                "isFreeTalk": is_free,
                "lines": lines_out,
            }
        )
    return units


def build_html(units: List[Dict[str, Any]]) -> str:
    data_json = json.dumps(units, ensure_ascii=False, indent=2).replace("</", "<\\/")
    total_std = sum(len(u["lines"]) for u in units if not u["isFreeTalk"])

    return f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>VoiceStudio-Colab｜免費線上黃金錄音提詞機（90 句通用台灣口語版）</title>
<style>
  :root {{
    --bg: #0b1120;
    --panel: #111827;
    --panel2: #1e293b;
    --border: #334155;
    --text: #f8fafc;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --green: #22c55e;
    --amber: #f59e0b;
    --rose: #f43f5e;
    --purple: #a855f7;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: "Microsoft JhengHei", "PingFang TC", "Noto Sans TC", system-ui, sans-serif;
    min-height: 100vh;
    display: flex;
    flex-direction: column;
  }}
  .topbar {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 10px 18px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    flex-wrap: wrap;
  }}
  .brand {{
    display: flex;
    align-items: center;
    gap: 10px;
    font-weight: 700;
    font-size: 16px;
  }}
  .brand-pill {{
    font-size: 11px;
    padding: 2px 8px;
    border-radius: 999px;
    background: rgba(56, 189, 248, 0.16);
    color: var(--accent);
    border: 1px solid rgba(56, 189, 248, 0.35);
  }}
  .nav-links {{
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
  }}
  .nav-btn, button {{
    cursor: pointer;
    border: 1px solid var(--border);
    background: var(--panel2);
    color: var(--text);
    padding: 6px 12px;
    border-radius: 8px;
    font-size: 13px;
    font-weight: 600;
    text-decoration: none;
    transition: 0.15s;
  }}
  .nav-btn:hover, button:hover {{ border-color: var(--accent); background: #26354d; }}
  .btn-primary {{ background: #2563eb; border-color: #3b82f6; }}
  .btn-primary:hover {{ background: #1d4ed8; }}
  .btn-warn {{ background: #b45309; border-color: #f59e0b; }}
  .btn-warn:hover {{ background: #92400e; }}
  .btn-green {{ background: #15803d; border-color: #22c55e; }}
  .btn-green:hover {{ background: #166534; }}

  .layout {{
    display: grid;
    grid-template-columns: 270px 1fr;
    flex: 1;
    min-height: 0;
  }}
  @media (max-width: 860px) {{
    .layout {{ grid-template-columns: 1fr; }}
    .sidebar {{ max-height: 220px; border-right: none; border-bottom: 1px solid var(--border); }}
  }}
  .sidebar {{
    background: var(--panel);
    border-right: 1px solid var(--border);
    padding: 12px;
    overflow-y: auto;
  }}
  .side-title {{
    font-size: 12px;
    color: var(--muted);
    margin: 4px 0 8px 4px;
    letter-spacing: 0.5px;
  }}
  .unit-item {{
    padding: 10px 11px;
    border-radius: 9px;
    border: 1px solid transparent;
    cursor: pointer;
    margin-bottom: 6px;
    background: rgba(30, 41, 59, 0.45);
  }}
  .unit-item:hover {{ border-color: var(--border); }}
  .unit-item.active {{
    background: rgba(37, 99, 235, 0.22);
    border-color: #3b82f6;
  }}
  .unit-code {{ font-size: 11px; color: var(--accent); font-weight: 700; }}
  .unit-name {{ font-size: 13.5px; font-weight: 600; margin-top: 2px; }}
  .unit-meta {{ font-size: 11px; color: var(--muted); margin-top: 3px; }}

  .stage {{
    display: flex;
    flex-direction: column;
    padding: 18px 24px;
    gap: 14px;
    max-width: 1060px;
    width: 100%;
    margin: 0 auto;
  }}
  .controls {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: center;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 10px 14px;
  }}
  .ctrl-group {{
    display: flex;
    align-items: center;
    gap: 6px;
    font-size: 12.5px;
    color: var(--muted);
  }}
  select, input[type="range"] {{
    background: var(--panel2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 4px 8px;
    font-size: 12.5px;
  }}
  .tip-bar {{
    background: rgba(14, 165, 233, 0.1);
    border: 1px solid rgba(56, 189, 248, 0.28);
    border-radius: 10px;
    padding: 9px 14px;
    font-size: 13px;
    color: #e0f2fe;
    display: flex;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
  }}
  .prompter-card {{
    flex: 1;
    min-height: 310px;
    background: #0f172a;
    border: 2px solid var(--border);
    border-radius: 16px;
    padding: 28px 34px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    text-align: center;
    position: relative;
    user-select: none;
  }}
  .prompter-card.ref-casual {{ border-color: #38bdf8; box-shadow: 0 0 24px rgba(56, 189, 248, 0.16); }}
  .prompter-card.ref-pro {{ border-color: #22c55e; box-shadow: 0 0 24px rgba(34, 197, 94, 0.16); }}
  .prompter-card.ref-warm {{ border-color: #f59e0b; box-shadow: 0 0 24px rgba(245, 158, 11, 0.16); }}
  .prompter-card.ref-hook {{ border-color: #f43f5e; box-shadow: 0 0 24px rgba(244, 63, 94, 0.18); }}

  .line-counter {{
    position: absolute;
    top: 14px;
    left: 20px;
    font-size: 13px;
    color: var(--muted);
    font-weight: 700;
  }}
  .ref-badge {{
    position: absolute;
    top: 12px;
    right: 20px;
    font-size: 12px;
    font-weight: 700;
    padding: 3px 10px;
    border-radius: 999px;
    display: none;
  }}
  .ref-badge.show {{ display: inline-block; }}
  .prev-line {{
    font-size: 16px;
    color: #475569;
    margin-bottom: 16px;
    min-height: 24px;
  }}
  .cur-line {{
    font-size: 40px;
    line-height: 1.5;
    font-weight: 700;
    color: #ffffff;
    max-width: 920px;
    letter-spacing: 0.5px;
  }}
  .next-line {{
    font-size: 18px;
    color: #64748b;
    margin-top: 22px;
    min-height: 26px;
  }}
  .status-banner {{
    margin-top: 18px;
    height: 32px;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 10px;
    font-size: 14px;
    font-weight: 700;
    color: var(--accent);
  }}
  .progress-wrap {{
    width: 100%;
    height: 7px;
    background: #1e293b;
    border-radius: 999px;
    overflow: hidden;
  }}
  .progress-fill {{
    height: 100%;
    background: linear-gradient(90deg, #38bdf8, #22c55e);
    width: 0%;
    transition: width 0.2s;
  }}
  .bottom-bar {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
  }}
  .shortcut-hint {{
    font-size: 12px;
    color: var(--muted);
  }}
  kbd {{
    background: var(--panel2);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 1px 6px;
    font-size: 11px;
    color: #e2e8f0;
  }}
  .overlay {{
    position: fixed;
    inset: 0;
    background: rgba(2, 6, 23, 0.78);
    display: none;
    align-items: center;
    justify-content: center;
    z-index: 99;
    padding: 18px;
  }}
  .overlay.show {{ display: flex; }}
  .modal {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    max-width: 620px;
    width: 100%;
    padding: 20px 24px;
    line-height: 1.65;
  }}
  .modal h3 {{ margin: 0 0 10px 0; color: var(--accent); }}
  .modal textarea {{
    width: 100%;
    min-height: 180px;
    background: #0f172a;
    color: #f8fafc;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px;
    font-size: 14px;
    font-family: inherit;
  }}
</style>
</head>
<body>

<div class="topbar">
  <div class="brand">
    <span>🎙️ VoiceStudio-Colab 免費線上提詞機</span>
    <span class="brand-pill">純視覺零提示音・{total_std} 句通用台灣口語</span>
  </div>
  <div class="nav-links">
    <button onclick="openModal('checkModal')">✅ 錄音前 60 秒檢核</button>
    <button onclick="openModal('customModal')">📝 匯入自訂稿</button>
    <a class="nav-btn btn-primary" href="{COLAB_TRAIN_URL}" target="_blank" rel="noopener">🧬 開啟 01_建模工作室</a>
    <a class="nav-btn btn-green" href="{COLAB_TTS_URL}" target="_blank" rel="noopener">🎧 開啟 02_配音工作室</a>
    <a class="nav-btn" href="{GITHUB_REPO_URL}" target="_blank" rel="noopener">📖 GitHub 指南</a>
  </div>
</div>

<div class="layout">
  <aside class="sidebar">
    <div class="side-title">選擇錄音單元（建議全錄 U01～U06，約 10～13 分鐘）</div>
    <div id="unitList"></div>
  </aside>

  <main class="stage">
    <div class="controls">
      <button id="btnStart" class="btn-primary" onclick="startSession()">▶ 3 秒倒數開錄</button>
      <button id="btnAuto" onclick="toggleAutoMode()">模式：單鍵 Space 換句</button>
      <button class="btn-warn" onclick="triggerRetake()">🔁 吃螺絲停 2 秒重唸 (R)</button>
      <div class="ctrl-group">
        <span>字體</span>
        <input id="fontRange" type="range" min="26" max="58" value="40" oninput="setFontSize(this.value)" />
      </div>
      <div class="ctrl-group">
        <span>自動語速</span>
        <select id="cpsSelect">
          <option value="3.6">偏慢 3.6 字/秒</option>
          <option value="4.2" selected>標準 4.2 字/秒</option>
          <option value="4.8">俐落 4.8 字/秒</option>
        </select>
      </div>
      <button onclick="toggleFullscreen()">⛶ 全螢幕</button>
    </div>

    <div class="tip-bar">
      <span id="unitTip">錄音提示載入中...</span>
      <span id="unitFile" style="color:#7dd3fc;font-weight:700;"></span>
    </div>

    <div id="prompterCard" class="prompter-card" onclick="nextLineWithPause()">
      <div id="lineCounter" class="line-counter">1 / 15</div>
      <div id="refBadge" class="ref-badge"></div>
      <div id="prevLine" class="prev-line"></div>
      <div id="curLine" class="cur-line">請按「3 秒倒數開錄」或空白鍵開始</div>
      <div id="nextLine" class="next-line"></div>
      <div id="statusBanner" class="status-banner"></div>
    </div>

    <div class="progress-wrap"><div id="progressFill" class="progress-fill"></div></div>

    <div class="bottom-bar">
      <div>
        <button onclick="prevLine()">← 上一句</button>
        <button class="btn-primary" onclick="nextLineWithPause()">下一句（含 0.8s 氣口）→</button>
      </div>
      <div class="shortcut-hint">
        快捷鍵：<kbd>Space</kbd> / <kbd>→</kbd> 下一句　<kbd>←</kbd> 上一句　<kbd>R</kbd> 吃螺絲停 2 秒重唸　<kbd>A</kbd> 切換全自動定速
      </div>
    </div>
  </main>
</div>

<!-- 錄音前 60 秒檢核彈窗 -->
<div id="checkModal" class="overlay" onclick="if(event.target===this) closeModal('checkModal')">
  <div class="modal">
    <h3>✅ 手機＋電腦 60 秒錄音檢核表（決定聲音模型 90% 品質）</h3>
    <ol>
      <li><b>環境降噪優先</b>：關閉冷氣、電風扇與窗戶；優先選有床墊、窗簾或打開衣櫃的房間錄音，徹底避免空曠回音。</li>
      <li><b>錄音設備與距離</b>：手機開內建「語音備忘錄」（免裝 App）或外接麥克風，距離嘴巴約 <b>15～20 公分</b>（約一個手掌寬），不要正對麥克風噴氣。</li>
      <li><b>零按鍵雜音技巧</b>：按下手機錄音後，可點提詞機的 <b>「全自動定速」</b> 模式並按 <b>「3 秒倒數開錄」</b>，雙手完全離開鍵盤滑鼠！</li>
      <li><b>吃螺絲千萬別按暫停</b>：唸錯時只要按 <b>R</b>（或心裡默數安靜 2 秒），直接把整句從頭順順重唸一次即可，Colab 系統會自動幫你刪掉吃螺絲前段。</li>
      <li><b>錄完上傳哪裡？</b>：打開你的 Google Drive → 放進 <code>VoiceStudio_Colab/01_raw_audio/&lt;你的聲音名稱&gt;/</code>，支援 <code>.m4a / .mp3 / .wav / .mp4</code>！</li>
    </ol>
    <div style="text-align:right;"><button class="btn-primary" onclick="closeModal('checkModal')">我知道了，開始錄音！</button></div>
  </div>
</div>

<!-- 自訂講稿匯入彈窗 -->
<div id="customModal" class="overlay" onclick="if(event.target===this) closeModal('customModal')">
  <div class="modal">
    <h3>📝 匯入自訂提詞稿（每行一句，自動切換成自訂單元）</h3>
    <textarea id="customInput" placeholder="請貼上你想錄製的句子，每行一句..."></textarea>
    <div style="display:flex;justify-content:flex-end;gap:8px;margin-top:12px;">
      <button onclick="closeModal('customModal')">取消</button>
      <button class="btn-primary" onclick="loadCustomScript()">匯入並開始提詞</button>
    </div>
  </div>
</div>

<script>
const UNITS = {data_json};
let curUnitIdx = 0;
let curLineIdx = 0;
let autoMode = false;
let timerId = null;

const REF_STYLES = {{
  "輕鬆聊天": {{ cls: "ref-casual", bg: "rgba(56,189,248,0.2)", color: "#7dd3fc" }},
  "俐落專業": {{ cls: "ref-pro",    bg: "rgba(34,197,94,0.2)",  color: "#86efac" }},
  "沉穩溫暖": {{ cls: "ref-warm",   bg: "rgba(245,158,11,0.2)", color: "#fcd34d" }},
  "短影音高能": {{ cls: "ref-hook", bg: "rgba(244,63,94,0.22)", color: "#fda4af" }}
}};

function clearTimer() {{
  if (timerId) {{ clearTimeout(timerId); timerId = null; }}
}}

function renderSidebar() {{
  const el = document.getElementById("unitList");
  el.innerHTML = "";
  UNITS.forEach((u, i) => {{
    const div = document.createElement("div");
    div.className = "unit-item" + (i === curUnitIdx ? " active" : "");
    div.onclick = () => selectUnit(i);
    div.innerHTML = `
      <div class="unit-code">${{u.code}}</div>
      <div class="unit-name">${{u.title}}</div>
      <div class="unit-meta">${{u.lines.length}} 句・建議檔名 ${{u.filename}}</div>
    `;
    el.appendChild(div);
  }});
}}

function renderStage(statusText = "") {{
  const u = UNITS[curUnitIdx];
  const lines = u.lines;
  const item = lines[curLineIdx] || {{ text: "本單元已完成！請切換下一個單元。", refType: "" }};

  document.getElementById("unitTip").textContent = "💡 錄音提示：" + (u.tip || "保持自然呼吸與穩定音量，句尾停頓約 0.8 秒。");
  document.getElementById("unitFile").textContent = "建議存檔：" + u.filename;
  document.getElementById("lineCounter").textContent = `${{u.code}}｜第 ${{curLineIdx + 1}} / ${{lines.length}} 句`;
  document.getElementById("prevLine").textContent = curLineIdx > 0 ? lines[curLineIdx - 1].text : "";
  document.getElementById("curLine").textContent = item.text;
  document.getElementById("nextLine").textContent = curLineIdx + 1 < lines.length ? "下一句：" + lines[curLineIdx + 1].text : "（本單元最後一句）";
  document.getElementById("statusBanner").textContent = statusText;
  document.getElementById("progressFill").style.width = `${{((curLineIdx + 1) / Math.max(1, lines.length)) * 100}}%`;

  const card = document.getElementById("prompterCard");
  card.className = "prompter-card";
  const badge = document.getElementById("refBadge");
  badge.className = "ref-badge";
  if (item.refType && REF_STYLES[item.refType]) {{
    const st = REF_STYLES[item.refType];
    card.classList.add(st.cls);
    badge.classList.add("show");
    badge.style.background = st.bg;
    badge.style.color = st.color;
    badge.textContent = "★ 黃金參考音候選：" + item.refType;
  }}
}}

function selectUnit(i) {{
  clearTimer();
  curUnitIdx = i;
  curLineIdx = 0;
  renderSidebar();
  renderStage("");
}}

function scheduleNextAuto() {{
  clearTimer();
  if (!autoMode) return;
  const u = UNITS[curUnitIdx];
  const item = u.lines[curLineIdx];
  if (!item) return;
  const cps = parseFloat(document.getElementById("cpsSelect").value || "4.2");
  const readMs = Math.max(3200, Math.round((item.text.length / cps) * 1000) + 1200);
  renderStage(`🤖 全自動模式進行中（本句預計 ${{(readMs / 1000).toFixed(1)}} 秒後換句）`);
  timerId = setTimeout(() => {{
    if (curLineIdx + 1 < u.lines.length) {{
      curLineIdx++;
      renderStage("");
      scheduleNextAuto();
    }} else {{
      renderStage("🎉 本單元錄製完成！可停 2 秒結束錄音或切換下一單元。");
    }}
  }}, readMs);
}}

function startSession() {{
  clearTimer();
  let sec = 3;
  const tick = () => {{
    if (sec > 0) {{
      renderStage(`⏳ 請雙手離開鍵盤，${{sec}} 秒後開始唸出本句...`);
      sec--;
      timerId = setTimeout(tick, 1000);
    }} else {{
      renderStage("🟢 開始錄音！自然唸出本句");
      if (autoMode) scheduleNextAuto();
    }}
  }};
  tick();
}}

function nextLineWithPause() {{
  clearTimer();
  const u = UNITS[curUnitIdx];
  if (curLineIdx + 1 >= u.lines.length) {{
    renderStage("🎉 本單元已完成！可切換至左側下一個單元。");
    return;
  }}
  renderStage("⏸ 保留 0.8 秒自然氣口...");
  timerId = setTimeout(() => {{
    curLineIdx++;
    renderStage("");
    if (autoMode) scheduleNextAuto();
  }}, 800);
}}

function prevLine() {{
  clearTimer();
  if (curLineIdx > 0) curLineIdx--;
  renderStage("");
}}

function triggerRetake() {{
  clearTimer();
  let sec = 2;
  const tick = () => {{
    if (sec > 0) {{
      renderStage(`🔁 吃螺絲免暫停：保持安靜 ${{sec}} 秒，等等從頭重唸這一句...`);
      sec--;
      timerId = setTimeout(tick, 1000);
    }} else {{
      renderStage("🟢 請重新順順唸出本句！");
      if (autoMode) scheduleNextAuto();
    }}
  }};
  tick();
}}

function toggleAutoMode() {{
  autoMode = !autoMode;
  clearTimer();
  const btn = document.getElementById("btnAuto");
  btn.textContent = autoMode ? "模式：全自動定速（零按鍵雜音）" : "模式：單鍵 Space 換句";
  btn.className = autoMode ? "btn-green" : "";
  if (autoMode) scheduleNextAuto();
  else renderStage("已切回單鍵 Space 換句模式");
}}

function setFontSize(val) {{
  document.getElementById("curLine").style.fontSize = val + "px";
}}

function toggleFullscreen() {{
  if (!document.fullscreenElement) document.documentElement.requestFullscreen();
  else document.exitFullscreen();
}}

function openModal(id) {{ document.getElementById(id).classList.add("show"); }}
function closeModal(id) {{ document.getElementById(id).classList.remove("show"); }}

function loadCustomScript() {{
  const raw = document.getElementById("customInput").value || "";
  const lines = raw.split(/\\r?\\n/).map(s => s.trim()).filter(Boolean).map(t => ({{ text: t, refType: "", isFreeTalk: false }}));
  if (!lines.length) return alert("請至少輸入一句內容！");
  const existingIdx = UNITS.findIndex(u => u.id === "custom");
  const customUnit = {{
    id: "custom",
    code: "Custom",
    title: "自訂匯入腳本（" + lines.length + " 句）",
    filename: "custom_script.wav",
    tip: "自訂稿件模式：每句唸完自然停頓 0.8 秒，於 Colab 選 SLICE_MODE = free 即可自動切片。",
    isFreeTalk: false,
    lines
  }};
  if (existingIdx >= 0) UNITS[existingIdx] = customUnit;
  else UNITS.push(customUnit);
  closeModal("customModal");
  selectUnit(UNITS.length - 1);
}}

document.addEventListener("keydown", (e) => {{
  if (e.target && (e.target.tagName === "TEXTAREA" || e.target.tagName === "INPUT")) return;
  if (e.code === "Space" || e.code === "ArrowRight") {{ e.preventDefault(); nextLineWithPause(); }}
  else if (e.code === "ArrowLeft") {{ e.preventDefault(); prevLine(); }}
  else if (e.key === "r" || e.key === "R") {{ e.preventDefault(); triggerRetake(); }}
  else if (e.key === "a" || e.key === "A") {{ e.preventDefault(); toggleAutoMode(); }}
}});

renderSidebar();
renderStage("準備就緒！建議先點上方「✅ 錄音前 60 秒檢核」，再按「▶ 3 秒倒數開錄」。");
</script>
</body>
</html>
"""


def main() -> None:
    units = parse_universal_md(MASTER_MD)
    std_count = sum(len(u["lines"]) for u in units if not u["isFreeTalk"])
    assert std_count == 90, f"預期 90 句標準提詞句，實際解析出 {std_count} 句"
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(build_html(units), encoding="utf-8")
    print(f"[OK] 已產出 GitHub Pages 線上提詞機：{OUT_HTML}（{len(units)} 單元 / {std_count} 句標準句）")


if __name__ == "__main__":
    main()
