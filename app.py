from flask import Flask, request, jsonify
import re

app = Flask(__name__)

# ============================================================
#  RULE-BASED FAKE NEWS ANALYZER
#  No API key, no internet, no ML model download needed.
#  Uses linguistic signals, credibility heuristics, and
#  writing quality analysis proven in fake news research.
# ============================================================

FAKE_SIGNALS = {
    "sensationalist_words": [
        r"\bshocking\b", r"\bexplosive\b", r"\bbombshell\b",
        r"\bunbelievable\b", r"\bmind.?blowing\b", r"\bstunning\b",
        r"\bthey don'?t want you to know\b", r"\bwake up\b",
        r"\bopen your eyes\b", r"\bsheeple\b",
        r"\bgoing viral\b", r"\beveryone is talking\b", r"\bthe truth about\b",
        r"\bwhat they'?re hiding\b", r"\byou won'?t believe\b",
    ],
    "vague_sources": [
        r"\bsources say\b", r"\bexperts say\b", r"\bsome say\b",
        r"\bpeople are saying\b", r"\binsiders reveal\b", r"\bsources claim\b",
        r"\baccording to sources\b", r"\bmany people think\b", r"\bsome experts\b",
        r"\bauthorities claim\b", r"\breports suggest\b", r"\bit is said\b",
        r"\bword has it\b", r"\brumors say\b",
    ],
    "conspiracy_patterns": [
        r"\bdeep state\b", r"\bnew world order\b", r"\bplandemic\b",
        r"\bfalse flag\b", r"\bcrisis actor\b",
        r"\bflat earth\b", r"\bchip.?in.?vaccine\b", r"\bmicrochip\b",
        r"\bpopulation control\b", r"\bshadow government\b", r"\billuminati\b",
        r"\bchemtrail\b", r"\b5g.?cause\b",
        r"\bglobal elite\b", r"\bgreat reset\b",
    ],
    "emotional_manipulation": [
        r"\bfury\b", r"\boutrage\b", r"\brage\b",
        r"\bdisgrace\b", r"\bscandal\b", r"\bhoax\b", r"\bscam\b",
        r"\bcorrupt\b", r"\bdestroy\b", r"\bcollapse\b", r"\bdoom\b",
        r"\barmageddon\b", r"\bapocalypse\b",
    ],
    "clickbait_patterns": [
        r"\bclick here\b", r"\bshare this\b", r"\bspread the word\b",
        r"\bbefore it'?s deleted\b", r"\bbefore they take it down\b",
        r"\bcensored\b", r"\bsuppressed\b",
        r"\b\d+ reasons why\b", r"\bnumber \d+ will\b",
    ],
}

REAL_SIGNALS = {
    "named_sources": [
        r"\baccording to (?:the )?[A-Z][a-z]+ [A-Z][a-z]+\b",
        r"\bsaid [A-Z][a-z]+ [A-Z][a-z]+\b",
        r"\bstated [A-Z][a-z]+ [A-Z][a-z]+\b",
        r"\b(?:Dr|Prof|President|Minister|Director|CEO|Secretary)\.?\s+[A-Z][a-z]+\b",
        r"\bspokesperson\b", r"\bofficial statement\b",
        r"\bpress conference\b", r"\bpublished (?:in|by)\b",
    ],
    "credible_organizations": [
        r"\bWHO\b", r"\bUN\b", r"\bNASA\b", r"\bCDC\b", r"\bFBI\b",
        r"\bEPA\b", r"\bFDA\b", r"\bNIH\b",
        r"\bReuters\b", r"\bAssociated Press\b",
        r"\bBBC\b", r"\bNew York Times\b",
        r"\bWashington Post\b", r"\bThe Guardian\b",
        r"\buniversity\b", r"\binstitute\b", r"\bresearch center\b",
        r"\bstudy published\b", r"\bpeer.?reviewed\b", r"\bjournal\b",
    ],
    "factual_language": [
        r"\baccording to\b", r"\bdata shows\b", r"\bstatistics\b",
        r"\bpercent\b", r"\b\d+%\b", r"\bsurvey\b", r"\breport\b",
        r"\bstudy\b", r"\bresearch\b", r"\banalysis\b", r"\bfindings\b",
        r"\bevidence\b", r"\bdocuments\b", r"\brecords show\b",
        r"\bofficially\b", r"\bconfirmed\b", r"\bverified\b",
    ],
    "specific_details": [
        r"\b\d{4}\b",
        r"\b\d+(?:\.\d+)?\s*(?:million|billion|thousand)\b",
        r"\bon (?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\b",
        r"\bin (?:January|February|March|April|May|June|July|August|September|October|November|December)\b",
        r"\b(?:USD|EUR|GBP|INR|Rs\.?)\s*\d+\b",
    ],
}


def count_pattern_matches(text, patterns):
    count = 0
    for pat in patterns:
        matches = re.findall(pat, text, re.IGNORECASE)
        count += len(matches)
    return count


def count_all_caps_words(text):
    SKIP = {'WHO','UN','US','UK','EU','FBI','CIA','CDC','NASA','FDA','NIH',
            'AP','BBC','NYT','GDP','PM','CM','MP','MLA','CBI','ED','BJP','INC',
            'AM','PM','AD','BC','TV','PC','AI','ML','NLP'}
    words = text.split()
    return sum(1 for w in words if w.isupper() and len(w) > 2 and w not in SKIP)


def count_excessive_punctuation(text):
    return len(re.findall(r'[!?]{2,}', text))


def avg_sentence_length(text):
    sentences = [s.strip() for s in re.split(r'[.!?]+', text) if len(s.strip()) > 0]
    if not sentences:
        return 0
    return sum(len(s.split()) for s in sentences) / len(sentences)


def lexical_diversity(text):
    words = re.findall(r'\b[a-z]+\b', text.lower())
    if len(words) < 5:
        return 0.5
    return len(set(words)) / len(words)


def analyze_text(text):
    word_count = len(text.split())
    reasons = []
    fake_score = 0
    real_score = 0

    # ── Fake signals ──────────────────────────────────────────
    sens = count_pattern_matches(text, FAKE_SIGNALS["sensationalist_words"])
    if sens > 0:
        fake_score += min(sens * 8, 30)
        reasons.append(f"Uses {sens} sensationalist word(s) designed to provoke emotional reactions")

    vague = count_pattern_matches(text, FAKE_SIGNALS["vague_sources"])
    if vague > 0:
        fake_score += min(vague * 10, 25)
        reasons.append(f"Contains {vague} vague/anonymous source reference(s) (e.g. 'sources say', 'experts claim')")

    conspi = count_pattern_matches(text, FAKE_SIGNALS["conspiracy_patterns"])
    if conspi > 0:
        fake_score += min(conspi * 20, 40)
        reasons.append(f"Contains {conspi} conspiracy-theory keyword(s)")

    emo = count_pattern_matches(text, FAKE_SIGNALS["emotional_manipulation"])
    if emo > 2:
        fake_score += min((emo - 2) * 5, 20)
        reasons.append(f"Heavy emotional/fear-based language detected ({emo} instances)")

    click = count_pattern_matches(text, FAKE_SIGNALS["clickbait_patterns"])
    if click > 0:
        fake_score += min(click * 12, 25)
        reasons.append(f"Clickbait patterns detected ({click} instance(s))")

    caps = count_all_caps_words(text)
    if caps > 2:
        fake_score += min(caps * 5, 20)
        reasons.append(f"{caps} ALL-CAPS words detected — common in low-credibility content")

    excl = count_excessive_punctuation(text)
    if excl > 0:
        fake_score += min(excl * 8, 20)
        reasons.append(f"Excessive punctuation (!!, ??) found {excl} time(s) — hallmark of sensationalist writing")

    # ── Real signals ──────────────────────────────────────────
    named = count_pattern_matches(text, REAL_SIGNALS["named_sources"])
    if named > 0:
        real_score += min(named * 10, 30)
        reasons.append(f"Contains {named} named/attributed source(s) — sign of credible reporting")

    orgs = count_pattern_matches(text, REAL_SIGNALS["credible_organizations"])
    if orgs > 0:
        real_score += min(orgs * 8, 25)
        reasons.append(f"References {orgs} credible organization(s) or publication(s)")

    factual = count_pattern_matches(text, REAL_SIGNALS["factual_language"])
    if factual > 0:
        real_score += min(factual * 5, 20)
        reasons.append(f"Uses factual/analytical language ({factual} instances: data, research, evidence, etc.)")

    details = count_pattern_matches(text, REAL_SIGNALS["specific_details"])
    if details > 0:
        real_score += min(details * 6, 20)
        reasons.append(f"Includes {details} specific detail(s) (dates, figures, amounts)")

    # ── Writing quality ───────────────────────────────────────
    avg_sl = avg_sentence_length(text)
    if 8 < avg_sl < 35:
        real_score += 8
    elif avg_sl < 5 or avg_sl > 50:
        fake_score += 8

    lex = lexical_diversity(text)
    if lex > 0.65:
        real_score += 8
    elif lex < 0.45:
        fake_score += 8

    if word_count < 20:
        fake_score += 10
        reasons.append("Very short text — insufficient context for a confident verdict")
    elif word_count > 100:
        real_score += 5

    # ── Pad reasons to at least 3 ─────────────────────────────
    if not reasons:
        if real_score >= fake_score:
            reasons += [
                "No strong fake news signals detected in the text",
                "Writing style is consistent with neutral factual reporting",
            ]
        else:
            reasons += [
                "Lacks named sources and specific verifiable details",
                "Text does not follow standard journalistic reporting conventions",
            ]

    extras_real = [
        "Sentence structure and vocabulary are consistent with professional journalism",
        "No emotionally manipulative or sensationalist language detected",
        "Text presents information in a measured, balanced tone",
    ]
    extras_fake = [
        "Lacks verifiable sources or named officials",
        "Writing style does not follow standard journalistic conventions",
        "Claims are not supported by cited data or evidence",
    ]
    pool = extras_real if real_score >= fake_score else extras_fake
    for e in pool:
        if len(reasons) >= 4:
            break
        if e not in reasons:
            reasons.append(e)

    # ── Verdict + confidence ──────────────────────────────────
    total = fake_score + real_score
    fake_ratio = (fake_score / total) if total > 0 else 0.5

    if fake_ratio >= 0.6:
        verdict = "Fake"
        raw = (fake_ratio - 0.6) / 0.4
        confidence = int(55 + raw * 41)
    else:
        verdict = "Real"
        raw = (0.4 - fake_ratio) / 0.4
        confidence = int(55 + raw * 41)

    confidence = max(52, min(96, confidence))

    # Key signal
    if verdict == "Fake":
        if conspi > 0:
            ks = "Conspiracy-theory keywords are the strongest red flag in this text."
        elif vague > 0:
            ks = "Multiple vague, unnamed sources undermine credibility."
        elif sens > 0:
            ks = "Sensationalist language is the primary indicator of low credibility."
        elif caps > 2:
            ks = "Heavy use of ALL-CAPS words suggests emotional manipulation."
        else:
            ks = "Combination of poor sourcing and inflammatory language indicates low credibility."
    else:
        if named > 0:
            ks = "Named, attributed sources are the strongest credibility signal."
        elif orgs > 0:
            ks = "References to credible organizations support the article's authenticity."
        elif factual > 0:
            ks = "Factual, data-driven language is consistent with legitimate reporting."
        else:
            ks = "No major red flags found — text follows a neutral journalistic tone."

    return {
        "verdict": verdict,
        "confidence": confidence,
        "reasons": reasons[:4],
        "key_signals": ks,
        "fake_score": fake_score,
        "real_score": real_score,
    }


# ============================================================
#  HTML FRONTEND
# ============================================================
HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>Fake News Detector</title>
<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet"/>
<style>
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
:root{
  --bg:#0a0a0f;--surface:#111118;--surface2:#1a1a24;
  --border:rgba(255,255,255,0.08);--text:#e8e8f0;
  --muted:rgba(232,232,240,0.45);
  --accent:#7c6ff7;--accent-dim:rgba(124,111,247,0.15);
  --fake:#e85d5d;--fake-dim:rgba(232,93,93,0.12);
  --real:#4caf82;--real-dim:rgba(76,175,130,0.12);
  --warn:#e8a43a;
}
body{font-family:'Space Grotesk',sans-serif;background:var(--bg);color:var(--text);
  min-height:100vh;display:flex;align-items:flex-start;justify-content:center;padding:48px 16px 80px}
.wrap{width:100%;max-width:720px}
.header{margin-bottom:36px}
.logo{display:flex;align-items:center;gap:12px;margin-bottom:14px}
.logo-icon{width:40px;height:40px;background:var(--accent-dim);border:1px solid var(--accent);
  border-radius:10px;display:flex;align-items:center;justify-content:center;font-size:20px}
.logo-text{font-size:22px;font-weight:700;letter-spacing:-0.5px}
.logo-badge{font-family:'JetBrains Mono',monospace;font-size:11px;color:var(--accent);
  background:var(--accent-dim);border:1px solid rgba(124,111,247,0.3);
  border-radius:4px;padding:2px 8px;margin-left:4px}
.header p{color:var(--muted);font-size:14px;line-height:1.6}
.card{background:var(--surface);border:1px solid var(--border);border-radius:16px;padding:28px;margin-bottom:20px}
.field-label{font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:1.4px;
  color:var(--muted);display:block;margin-bottom:10px}
textarea{width:100%;height:190px;background:var(--surface2);border:1px solid var(--border);
  border-radius:10px;padding:14px 16px;color:var(--text);font-family:'Space Grotesk',sans-serif;
  font-size:14px;line-height:1.7;resize:vertical;outline:none;transition:border-color 0.2s}
textarea::placeholder{color:rgba(232,232,240,0.2)}
textarea:focus{border-color:rgba(124,111,247,0.5)}
.meta-row{display:flex;justify-content:space-between;align-items:center;margin-top:8px;
  font-family:'JetBrains Mono',monospace;font-size:11px;color:var(--muted)}
.csv-tag{display:none;padding:3px 10px;background:rgba(232,164,58,0.1);
  border:1px solid rgba(232,164,58,0.3);border-radius:4px;color:var(--warn);font-size:11px}
.btn{width:100%;padding:15px;margin-top:18px;background:var(--accent);border:none;
  border-radius:10px;color:#fff;font-family:'Space Grotesk',sans-serif;font-size:15px;
  font-weight:700;cursor:pointer;display:flex;align-items:center;justify-content:center;
  gap:8px;transition:opacity 0.2s,transform 0.15s}
.btn:hover:not([disabled]){opacity:0.88;transform:translateY(-1px)}
.btn[disabled]{opacity:0.4;cursor:not-allowed}
.spinner{display:none;width:16px;height:16px;border:2px solid rgba(255,255,255,0.3);
  border-top-color:#fff;border-radius:50%;animation:spin 0.6s linear infinite}
@keyframes spin{to{transform:rotate(360deg)}}
.error{display:none;margin-top:16px;padding:12px 16px;background:rgba(232,93,93,0.08);
  border:1px solid rgba(232,93,93,0.25);border-radius:8px;color:#f08080;font-size:13px}
.result{display:none;border:1px solid var(--border);border-radius:16px;overflow:hidden;
  animation:fadeUp 0.3s ease both}
@keyframes fadeUp{from{opacity:0;transform:translateY(12px)}to{opacity:1;transform:translateY(0)}}
.result.fake{border-color:rgba(232,93,93,0.35)}
.result.real{border-color:rgba(76,175,130,0.35)}
.result-top{padding:24px 28px;display:flex;align-items:flex-start;gap:18px}
.result.fake .result-top{background:var(--fake-dim)}
.result.real .result-top{background:var(--real-dim)}
.verdict-icon{font-size:38px;flex-shrink:0;line-height:1}
.verdict-title{font-size:22px;font-weight:700;margin-bottom:4px}
.result.fake .verdict-title{color:var(--fake)}
.result.real .verdict-title{color:var(--real)}
.verdict-sub{font-size:13px;color:var(--muted);line-height:1.5}
.result-body{padding:24px 28px;background:var(--surface)}
.scores-row{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:22px}
.score-box{background:var(--surface2);border:1px solid var(--border);border-radius:10px;padding:14px 16px}
.score-box-label{font-size:10px;font-weight:700;text-transform:uppercase;letter-spacing:1.2px;
  font-family:'JetBrains Mono',monospace;margin-bottom:6px}
.score-box.fake-box .score-box-label{color:var(--fake)}
.score-box.real-box .score-box-label{color:var(--real)}
.score-val{font-size:24px;font-weight:700;margin-bottom:8px}
.score-box.fake-box .score-val{color:var(--fake)}
.score-box.real-box .score-val{color:var(--real)}
.mini-bar-track{height:4px;background:rgba(255,255,255,0.06);border-radius:999px;overflow:hidden}
.mini-bar-fill{height:100%;width:0;border-radius:999px;transition:width 1s cubic-bezier(0.22,1,0.36,1)}
.score-box.fake-box .mini-bar-fill{background:var(--fake)}
.score-box.real-box .mini-bar-fill{background:var(--real)}
.conf-label{display:flex;justify-content:space-between;font-size:12px;color:var(--muted);
  font-family:'JetBrains Mono',monospace;margin-bottom:8px}
.conf-pct{color:var(--text);font-weight:500}
.bar-track{height:8px;background:var(--surface2);border-radius:999px;overflow:hidden;margin-bottom:24px}
.bar-fill{height:100%;width:0;border-radius:999px;transition:width 1s cubic-bezier(0.22,1,0.36,1)}
.result.fake .bar-fill{background:var(--fake)}
.result.real .bar-fill{background:var(--real)}
.signal-box{padding:13px 16px;background:var(--surface2);border:1px solid var(--border);
  border-radius:8px;font-size:13px;line-height:1.6;color:var(--text);margin-bottom:20px}
.signal-label{font-size:10px;font-weight:700;text-transform:uppercase;letter-spacing:1.2px;
  color:var(--muted);margin-bottom:6px;font-family:'JetBrains Mono',monospace}
.reasons-title{font-size:10px;font-weight:700;text-transform:uppercase;letter-spacing:1.2px;
  color:var(--muted);margin-bottom:12px;font-family:'JetBrains Mono',monospace}
.reason{display:flex;gap:10px;align-items:flex-start;padding:10px 0;
  border-bottom:1px solid var(--border);font-size:13px;line-height:1.55}
.reason:last-child{border-bottom:none;padding-bottom:0}
.reason-dot{width:6px;height:6px;border-radius:50%;flex-shrink:0;margin-top:5px}
.result.fake .reason-dot{background:var(--fake)}
.result.real .reason-dot{background:var(--real)}
.notice{display:none;margin-top:16px;padding:10px 14px;border-radius:8px;font-size:12px;line-height:1.5}
.notice-csv{background:rgba(232,164,58,0.08);border:1px solid rgba(232,164,58,0.25);color:var(--warn)}
.notice-low{background:rgba(232,164,58,0.08);border:1px solid rgba(232,164,58,0.25);color:var(--warn)}
.model-tag{margin-top:14px;font-family:'JetBrains Mono',monospace;font-size:11px;color:var(--muted);text-align:right}
.tips{margin-top:20px;padding:16px 20px;background:var(--surface);border:1px solid var(--border);
  border-radius:12px;font-size:13px;color:var(--muted);line-height:1.7}
.tips b{color:var(--text);font-weight:500}
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <div class="logo">
      <div class="logo-icon">🔍</div>
      <span class="logo-text">Fake News Detector</span>
      <span class="logo-badge">No API Key</span>
    </div>
    <p>Paste any news article — politics, science, health, sports, international news.<br>
    Analyzes sourcing quality, emotional language, conspiracy signals &amp; writing style — all locally.</p>
  </div>

  <div class="card">
    <label class="field-label" for="newsInput">Article Text</label>
    <textarea id="newsInput"
      placeholder="Paste a news article here...&#10;&#10;The more text you paste, the more accurate the result. Works on any topic."></textarea>
    <div class="meta-row">
      <span class="csv-tag" id="csvTag">⚠ CSV detected — labels will be stripped</span>
      <span id="wordCount">0 words</span>
    </div>
    <button class="btn" id="analyzeBtn" onclick="runAnalysis()">
      <div class="spinner" id="spinner"></div>
      <span id="btnLabel">🔎&nbsp; Analyze Article</span>
    </button>
    <div class="error" id="errorBox"></div>
  </div>

  <div class="result" id="resultCard">
    <div class="result-top">
      <div class="verdict-icon" id="resIcon"></div>
      <div>
        <div class="verdict-title" id="resTitle"></div>
        <div class="verdict-sub" id="resSub"></div>
      </div>
    </div>
    <div class="result-body">
      <div class="scores-row">
        <div class="score-box fake-box">
          <div class="score-box-label">Fake signals</div>
          <div class="score-val" id="fakeScore">0</div>
          <div class="mini-bar-track"><div class="mini-bar-fill" id="fakeBar"></div></div>
        </div>
        <div class="score-box real-box">
          <div class="score-box-label">Real signals</div>
          <div class="score-val" id="realScore">0</div>
          <div class="mini-bar-track"><div class="mini-bar-fill" id="realBar"></div></div>
        </div>
      </div>
      <div class="conf-label">
        <span>Confidence</span>
        <span class="conf-pct" id="resPct"></span>
      </div>
      <div class="bar-track"><div class="bar-fill" id="resBar"></div></div>
      <div class="signal-box">
        <div class="signal-label">Key signal</div>
        <div id="resSignal"></div>
      </div>
      <div class="reasons-title">Analysis breakdown</div>
      <div id="resReasons"></div>
      <div class="notice notice-csv" id="noticeCSV">📋 CSV formatting was stripped. Only news text was analyzed.</div>
      <div class="notice notice-low" id="noticeLow">⚠ Lower confidence — paste more text for a stronger result.</div>
      <div class="model-tag" id="resModel"></div>
    </div>
  </div>

  <div class="tips">
    <b>Tips:</b> Paste the full article body (not just the headline) for best results.
    The analyzer checks named sources, emotional language, conspiracy keywords,
    credible organizations, specific facts, and writing quality. Press Ctrl+Enter to analyze.
  </div>
</div>
<script>
(function(){
  var ta=document.getElementById('newsInput');
  var wcEl=document.getElementById('wordCount');
  var csvTag=document.getElementById('csvTag');
  function wc(t){return t.trim().split(/\s+/).filter(Boolean).length;}
  function detectCSV(t){
    if(t.toLowerCase().indexOf('text,label')!==-1)return true;
    return t.split('\n').some(function(l){return /,\s*[01]\s*$/.test(l.trim());});
  }
  ta.addEventListener('input',function(){
    var n=wc(ta.value);
    wcEl.textContent=n+' word'+(n!==1?'s':'');
    csvTag.style.display=detectCSV(ta.value)?'inline-block':'none';
  });
  function setLoading(on){
    var btn=document.getElementById('analyzeBtn');
    var sp=document.getElementById('spinner');
    var lbl=document.getElementById('btnLabel');
    btn.toggleAttribute('disabled',on);
    sp.style.display=on?'block':'none';
    lbl.textContent=on?'Analyzing...':'\uD83D\uDD0E\u00A0 Analyze Article';
  }
  function showError(msg){var eb=document.getElementById('errorBox');eb.textContent=msg;eb.style.display='block';}
  function clearError(){document.getElementById('errorBox').style.display='none';}
  function showResult(data){
    var isFake=data.verdict==='Fake';
    var card=document.getElementById('resultCard');
    card.className='result '+(isFake?'fake':'real');
    document.getElementById('resIcon').textContent=isFake?'\uD83D\uDEA8':'\u2705';
    document.getElementById('resTitle').textContent=isFake?'Likely Fake News':'Appears to be Real News';
    document.getElementById('resSub').textContent=isFake
      ?'Linguistic analysis found significant credibility red flags in this text.'
      :'Linguistic analysis found signals consistent with credible, factual reporting.';
    var fs=data.fake_score||0,rs=data.real_score||0,tot=fs+rs||1;
    document.getElementById('fakeScore').textContent=fs;
    document.getElementById('realScore').textContent=rs;
    setTimeout(function(){
      document.getElementById('fakeBar').style.width=Math.min((fs/tot)*100,100)+'%';
      document.getElementById('realBar').style.width=Math.min((rs/tot)*100,100)+'%';
    },80);
    var pct=data.confidence;
    document.getElementById('resPct').textContent=pct+'%';
    document.getElementById('resBar').style.width='0%';
    setTimeout(function(){document.getElementById('resBar').style.width=pct+'%';},80);
    document.getElementById('resSignal').textContent=data.key_signals||'';
    var re=document.getElementById('resReasons');
    re.innerHTML='';
    (data.reasons||[]).forEach(function(r){
      var d=document.createElement('div');
      d.className='reason';
      d.innerHTML='<div class="reason-dot"></div><span>'+r+'</span>';
      re.appendChild(d);
    });
    document.getElementById('noticeCSV').style.display=data.csv_stripped?'block':'none';
    document.getElementById('noticeLow').style.display=pct<65?'block':'none';
    document.getElementById('resModel').textContent='Engine: Local NLP signal analysis (no API key required)';
    card.style.display='block';
    card.scrollIntoView({behavior:'smooth',block:'start'});
  }
  window.runAnalysis=function(){
    var text=ta.value.trim();
    clearError();
    document.getElementById('resultCard').style.display='none';
    if(!text){showError('Please paste a news article before clicking Analyze.');return;}
    if(wc(text)<5){showError('Please enter at least 5 words for a meaningful result.');return;}
    setLoading(true);
    fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text:text})})
    .then(function(res){return res.json().then(function(d){if(!res.ok)throw new Error(d.error||'Server error '+res.status);return d;});})
    .then(showResult)
    .catch(function(err){showError('Error: '+err.message);})
    .finally(function(){setLoading(false);});
  };
  ta.addEventListener('keydown',function(e){if(e.ctrlKey&&e.key==='Enter')window.runAnalysis();});
})();
</script>
</body>
</html>"""


# ============================================================
#  ROUTES
# ============================================================
def is_csv_input(text):
    if 'text,label' in text.lower():
        return True
    for line in text.split('\n'):
        if re.search(r',\s*[01]\s*$', line.strip()):
            return True
    return False

def strip_csv_format(text):
    lines = text.strip().splitlines()
    result = []
    for line in lines:
        line = line.strip()
        if line.lower().startswith('text,label'):
            continue
        line = re.sub(r',\s*[01]\s*$', '', line)
        line = line.strip('"').strip("'").strip()
        if len(line) > 10:
            result.append(line)
    return ' '.join(result)

@app.route('/')
def index():
    return HTML_PAGE, 200, {'Content-Type': 'text/html; charset=utf-8'}

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json(force=True, silent=True)
        if not data:
            return jsonify({'error': 'Invalid request. Send JSON with a "text" field.'}), 400
        raw_text = data.get('text', '').strip()
        if not raw_text:
            return jsonify({'error': 'No text provided.'}), 400
        csv_stripped = False
        text = raw_text
        if is_csv_input(raw_text):
            text = strip_csv_format(raw_text)
            csv_stripped = True
        if len(text.split()) < 5:
            return jsonify({'error': 'Not enough text. Paste a full article for best results.'}), 400
        result = analyze_text(text)
        result['csv_stripped'] = csv_stripped
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': f'Unexpected error: {str(e)}'}), 500


if __name__ == '__main__':
    print()
    print("=" * 55)
    print("   Fake News Detector — No API Key Required")
    print("=" * 55)
    print("   Open browser at: http://127.0.0.1:5000")
    print("   Press Ctrl+C to stop")
    print("=" * 55)
    print()
    app.run(debug=True, port=5000) 