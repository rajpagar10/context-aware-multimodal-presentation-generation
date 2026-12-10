"""Local web workspace for the multimodal presentation generation pipeline."""

from __future__ import annotations

from email.parser import BytesParser
from email.policy import default
import json
import mimetypes
from pathlib import Path
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlparse

from presentation_ingestion.narration import GREETINGS


ROOT = Path(__file__).resolve().parent
DEMO_OUTPUT = ROOT / "outputs" / "browser_demo"
JOB_ROOT = DEMO_OUTPUT / "jobs"
MAX_REQUEST_BYTES = 512 * 1024 * 1024
MAX_REFERENCE_BYTES = 100 * 1024 * 1024
ALLOWED_INPUT_SUFFIXES = {
    ".pptx", ".pdf", ".docx", ".txt", ".wav", ".mp3", ".m4a", ".aac",
    ".flac", ".ogg", ".opus", ".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v",
}
JOBS: dict[str, dict[str, object]] = {}
JOBS_LOCK = threading.RLock()
RUN_LOCK = threading.Lock()
ACTIVE_PROCESSES: dict[str, subprocess.Popen[str]] = {}


PAGE = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="theme-color" content="#f4f5f1">
<title>Studio | Multimodal Presentation Generator</title>
<style>
:root{--ink:#17231e;--muted:#66746c;--soft:#8b978f;--paper:#f4f5f1;--white:#fff;--line:#e1e6df;--green:#246246;--green-dark:#194c35;--green-pale:#eaf3ec;--lime:#dced87;--amber:#9a641e;--amber-pale:#fbf2df;--red:#a34b3e;--red-pale:#fbefed;--blue:#446878;--blue-pale:#eaf1f4;--radius:16px}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:14px/1.5 Inter,ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif}button,input,select,textarea{font:inherit}button{cursor:pointer}.shell{max-width:1440px;margin:auto;padding:24px 36px 48px}.topbar{height:48px;display:flex;align-items:center;justify-content:space-between;border-bottom:1px solid var(--line);padding-bottom:16px}.brand{display:flex;gap:11px;align-items:center;font-weight:760;letter-spacing:-.35px}.brand-mark{height:32px;width:32px;border-radius:10px;background:var(--green);display:grid;place-items:center;color:var(--lime)}.brand-mark svg{width:18px;height:18px}.brand small{font-weight:500;color:var(--soft);letter-spacing:.02em}.local-pill{border:1px solid #d4ddd4;border-radius:100px;padding:6px 10px;color:var(--green);font:10px ui-monospace,monospace;letter-spacing:.08em;text-transform:uppercase;background:#f8faf6}.hero{padding:34px 0 25px;display:flex;align-items:end;justify-content:space-between;gap:24px}.eyebrow{color:var(--green);font:10px ui-monospace,monospace;letter-spacing:.18em;text-transform:uppercase}.hero h1{font-size:clamp(30px,4vw,46px);line-height:1.08;letter-spacing:-1.9px;margin:9px 0 10px;font-weight:730}.hero p{margin:0;max-width:690px;color:var(--muted);font-size:14px}.layout{display:grid;grid-template-columns:minmax(340px,420px) minmax(0,1fr);gap:20px;align-items:start}.card{background:var(--white);border:1px solid var(--line);border-radius:var(--radius)}.config{padding:21px;position:sticky;top:14px;max-height:calc(100vh - 28px);overflow:auto;scrollbar-width:thin}.card-head{display:flex;justify-content:space-between;align-items:center;margin-bottom:15px}.card-head h2,.section-head h2{font-size:14px;margin:0;font-weight:720;letter-spacing:-.2px}.step-label{font:10px ui-monospace,monospace;color:var(--soft);letter-spacing:.08em;text-transform:uppercase}.field{margin-top:16px}.label-row{display:flex;justify-content:space-between;align-items:center;margin-bottom:7px}.label-row label,.field>label{font-size:12px;font-weight:650}.helper{font-size:11px;color:var(--muted);line-height:1.45;margin:5px 0 0}.drop{min-height:134px;border:1px dashed #c7d2c8;background:#f9faf7;border-radius:13px;display:grid;place-items:center;text-align:center;padding:16px;cursor:pointer;transition:.16s}.drop:hover,.drop.over{border-color:var(--green);background:#f2f7f1}.drop-icon{width:34px;height:34px;display:grid;place-items:center;border-radius:11px;background:var(--green-pale);color:var(--green);margin:0 auto 8px}.drop-icon svg{width:17px;height:17px}.drop strong{display:block;font-size:12px}.drop small{display:block;color:var(--muted);font-size:10px;margin-top:4px}.picked{font:10px ui-monospace,monospace;color:var(--green);overflow-wrap:anywhere;margin-top:8px}.hidden{display:none!important}.segmented{display:grid;grid-template-columns:1fr 1fr;gap:3px;padding:3px;border:1px solid var(--line);border-radius:10px;background:#f7f8f5}.segmented label{display:block;text-align:center;padding:8px;border-radius:7px;color:var(--muted);font-size:11px;font-weight:620;cursor:pointer}.segmented input{position:absolute;opacity:0;pointer-events:none}.segmented label:has(input:checked){background:#fff;color:var(--green-dark);outline:1px solid #dbe5da}.toggle-row{display:flex;align-items:flex-start;gap:10px}.switch{appearance:none;width:34px;height:19px;border-radius:20px;background:#d7ded7;position:relative;flex:0 0 34px;margin:0;transition:.15s;cursor:pointer}.switch:before{content:"";position:absolute;width:15px;height:15px;top:2px;left:2px;background:white;border-radius:50%;transition:.15s}.switch:checked{background:var(--green)}.switch:checked:before{left:17px}.toggle-copy strong{display:block;font-size:12px;font-weight:650}.toggle-copy span{display:block;color:var(--muted);font-size:10px;margin-top:2px}.text-input,.select-input,.textarea{width:100%;border:1px solid #dce3dc;border-radius:9px;background:white;color:var(--ink);padding:9px 10px;outline:none}.text-input:focus,.select-input:focus,.textarea:focus{border-color:#80a68d;box-shadow:0 0 0 3px #24624612}.text-input,.select-input{height:38px;font-size:11px}.textarea{resize:vertical;min-height:80px;font-size:11px;line-height:1.5}.fileline{display:flex;align-items:center;gap:8px}.fileline .text-input{min-width:0}.mini-button{white-space:nowrap;border:1px solid var(--line);border-radius:8px;background:#fff;padding:8px 9px;font-size:10px;color:var(--green-dark)}.options-grid{display:grid;grid-template-columns:1fr 1fr;gap:10px}.option{border:1px solid var(--line);border-radius:11px;padding:11px;display:flex;gap:9px;align-items:flex-start;min-height:67px}.option .switch{margin-top:1px}.buffer-line{display:grid;grid-template-columns:1fr 76px;gap:10px;align-items:center}.hint-pill{font:9px ui-monospace,monospace;color:var(--blue);background:var(--blue-pale);padding:4px 7px;border-radius:99px}.primary{width:100%;margin-top:18px;border:0;border-radius:10px;background:var(--green);color:white;height:43px;font-weight:680;font-size:12px;transition:.15s}.primary:hover{background:var(--green-dark)}.primary:disabled{opacity:.55;cursor:wait}.subtle{font-size:10px;color:var(--muted);text-align:center;margin:9px 0 0}.main{display:grid;gap:14px;min-width:0}.notice{padding:12px 14px;border-radius:11px;font-size:11px;line-height:1.5}.error{display:none;background:var(--red-pale);color:var(--red);border:1px solid #efd4d0}.error.on{display:block}.warning{background:var(--amber-pale);color:var(--amber);border:1px solid #f0e2c2}.empty-state{min-height:400px;display:grid;place-items:center;text-align:center;padding:35px}.empty-inner{max-width:390px}.empty-symbol{width:58px;height:58px;border:1px solid #dbe5db;border-radius:18px;background:#f1f6ef;display:grid;place-items:center;margin:0 auto 17px;color:var(--green)}.empty-symbol svg{width:25px;height:25px}.empty-state h2{margin:0 0 8px;font-size:17px;letter-spacing:-.3px}.empty-state p{margin:0;color:var(--muted);font-size:12px}.progress-card{display:none;padding:19px}.progress-card.on{display:block}.progress-top{display:flex;justify-content:space-between;align-items:center;gap:10px}.progress-title{font-weight:700;font-size:13px}.status-chip{font:10px ui-monospace,monospace;color:var(--green);background:var(--green-pale);border-radius:100px;padding:5px 8px}.progress-desc{font-size:11px;color:var(--muted);margin-top:5px}.progress-track{height:4px;border-radius:4px;background:#e9eee8;margin-top:14px;overflow:hidden}.progress-track i{display:block;height:100%;width:28%;background:var(--green);animation:run 1.1s ease-in-out infinite alternate}@keyframes run{to{transform:translateX(250%);width:35%}}.steps{display:flex;gap:7px;margin-top:15px}.step{flex:1;text-align:center;border-top:2px solid var(--line);padding-top:6px;color:var(--soft);font-size:9px}.step.active{border-color:var(--green);color:var(--green);font-weight:650}.results{display:none;gap:14px}.results.on{display:grid}.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}.stat{padding:14px}.stat span{display:block;font:9px ui-monospace,monospace;text-transform:uppercase;letter-spacing:.1em;color:var(--muted)}.stat strong{display:block;font-size:22px;line-height:1.2;margin-top:8px;letter-spacing:-.5px}.stat small{display:block;font-size:9px;color:var(--soft);margin-top:3px}.result-card{padding:17px}.section-head{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:13px}.file-actions{display:flex;gap:7px;flex-wrap:wrap}.link-button{display:inline-flex;align-items:center;justify-content:center;text-decoration:none;color:var(--green-dark);border:1px solid #d9e3d9;border-radius:8px;background:#fbfcfa;padding:7px 10px;font-size:10px;font-weight:620}.link-button:hover{background:var(--green-pale)}.video-player{width:100%;max-height:450px;background:#101512;border-radius:10px}.video-box{margin-top:10px}.audio-list{display:flex;flex-wrap:wrap;gap:8px}.audio-link{display:flex;align-items:center;gap:8px;border:1px solid var(--line);border-radius:9px;padding:8px 10px;color:var(--green-dark);text-decoration:none;font-size:10px}.audio-link span{color:var(--muted);font:9px ui-monospace,monospace}.content-list{display:grid;gap:8px;max-height:330px;overflow:auto}.content-item{border:1px solid #e9ede8;border-radius:9px;padding:10px 11px}.content-meta{font:9px ui-monospace,monospace;color:var(--muted);text-transform:uppercase;letter-spacing:.08em;margin-bottom:5px}.content-text{font-size:11px;line-height:1.5;white-space:pre-wrap;overflow-wrap:anywhere}.log{background:#17231e;color:#dbe7dc;border-radius:10px;padding:12px;max-height:240px;overflow:auto;white-space:pre-wrap;font:10px/1.55 ui-monospace,monospace}.log-empty{color:#9ca99e}.footer{display:flex;justify-content:space-between;color:var(--soft);font:9px ui-monospace,monospace;margin-top:20px;letter-spacing:.06em}.disabled-note{color:var(--soft);font-size:10px;margin-top:5px}
@media(max-width:980px){.shell{padding:20px}.layout{grid-template-columns:minmax(290px,380px) minmax(0,1fr)}.stats{grid-template-columns:repeat(2,1fr)}}@media(max-width:760px){.shell{padding:15px}.layout{grid-template-columns:1fr}.config{position:static;max-height:none}.hero{display:block}.local-pill{display:none}.footer{display:block}.footer span{display:block;margin-top:5px}}
</style>
</head>
<body><div class="shell">
<header class="topbar"><div class="brand"><div class="brand-mark"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M4 18V6l8 8 8-8v12"/><path d="M8 18h8"/></svg></div><span>STUDIO <small>/ MULTIMODAL PIPELINE</small></span></div><div class="local-pill">Local workspace · Private</div></header>
<section class="hero"><div><div class="eyebrow">Presentation generation workspace</div><h1>From source material<br>to narrated video.</h1><p>Extract content, create narration, clone a selected voice, and render synchronized PowerPoint slides. Configure one run below and inspect its outputs as they finish.</p></div></section>
<div class="layout"><aside class="card config"><div class="card-head"><h2>Configure your run</h2><span class="step-label">01 — INPUT</span></div>
<div class="field"><div class="label-row"><label for="sourceFile">Source file</label><span class="hint-pill">Up to 500 MB</span></div><label id="dropZone" class="drop" for="sourceFile"><div><div class="drop-icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M12 16V4m0 0L7 9m5-5 5 5"/><path d="M5 14v5h14v-5"/></svg></div><strong>Choose a file or drop it here</strong><small>PPTX · PDF · DOCX · TXT · audio · video</small><div class="picked" id="sourceName">No file selected</div></div></label><input class="hidden" id="sourceFile" type="file" accept=".pptx,.pdf,.docx,.txt,.wav,.mp3,.m4a,.aac,.flac,.ogg,.opus,.mp4,.mov,.mkv,.avi,.webm,.m4v"></div>
<div class="field"><div class="label-row"><label>Narration generator</label><span class="step-label">02 — SCRIPT</span></div><div class="segmented"><label><input type="radio" name="narrationMode" value="template" checked>Local template</label><label><input type="radio" name="narrationMode" value="api">LLM from .env</label></div><p class="helper">API mode creates a connected presenter-style talk track using the project’s LLM settings. The key is never shown here.</p></div>
<div class="field hidden" id="narrationOptions"><div class="label-row"><label for="narrationGreeting">Opening greeting</label><span class="step-label">PRESENTATION STYLE</span></div><select class="select-input" id="narrationGreeting"><option value="hello_everyone">Hello everyone</option><option value="morning">Good morning everyone</option><option value="afternoon">Good afternoon everyone</option><option value="evening">Good evening everyone</option></select><p class="helper">Used at the start of the presentation. API narration also creates a brief closing on the final slide or section.</p></div>
<div class="field toggle-row"><input class="switch" id="generateNarration" type="checkbox" checked><div class="toggle-copy"><strong>Generate narration script</strong><span>Create narration for each extracted slide or document section.</span></div></div>
<div class="field"><div class="label-row"><label for="instruction">Delivery instruction</label><span class="step-label">OPTIONAL</span></div><textarea class="textarea" id="instruction" placeholder="For example: speak calmly and emphasize the key findings"></textarea></div>
<div class="field"><div class="label-row"><label>Voice cloning</label><span class="step-label">03 — VOICE</span></div><div class="toggle-row"><input class="switch" id="cloneVoice" type="checkbox"><div class="toggle-copy"><strong>Generate speech in a reference voice</strong><span>Uses Qwen3-TTS and the selected reference audio with its transcript.</span></div></div>
<div id="voiceOptions" class="hidden"><div class="field"><div class="label-row"><label for="referenceAudio">Reference recording</label><span class="step-label">OPTIONAL</span></div><div class="fileline"><input class="text-input" id="referenceAudioName" type="text" value="Built-in reference voice" readonly><button class="mini-button" id="chooseReference" type="button">Choose WAV</button></div><input class="hidden" id="referenceAudio" type="file" accept=".wav"><p class="helper">Leave empty to use the built-in reference. Select a WAV file to use another voice.</p></div><div class="field"><div class="label-row"><label for="referenceText">Reference transcript</label><span class="step-label">REQUIRED FOR CUSTOM AUDIO</span></div><textarea class="textarea" id="referenceText" placeholder="If you select a custom WAV, paste the exact words spoken in it."></textarea></div></div></div>
<div class="field"><div class="options-grid"><div class="option"><input class="switch" id="speechAnalysis" type="checkbox"><div class="toggle-copy"><strong>Speech analysis</strong><span>Optional timing and prosody evidence.</span></div></div><div class="option"><input class="switch" id="renderVideo" type="checkbox"><div class="toggle-copy"><strong>Render slide video</strong><span id="videoHelp">PPTX only; requires narration and voice audio.</span></div></div></div></div>
<div id="videoOptions" class="field hidden"><div class="label-row"><label for="bufferSeconds">Pause between slides</label><span class="step-label">VIDEO</span></div><div class="buffer-line"><span class="helper">Silent hold after each narration</span><input class="text-input" id="bufferSeconds" type="number" min="0" max="10" step="0.5" value="1.0"></div></div>
<details class="field"><summary class="step-label" style="cursor:pointer">ADVANCED SPEECH RECOGNITION</summary><div class="field"><div class="label-row"><label for="asrModel">Model</label><label for="asrDevice">Device</label></div><div class="options-grid"><select class="select-input" id="asrModel"><option>base</option><option>tiny</option><option>small</option><option>medium</option><option>large-v2</option></select><select class="select-input" id="asrDevice"><option value="auto">Auto</option><option value="cpu">CPU</option><option value="cuda">CUDA</option></select></div></div></details>
<button class="primary" id="runButton" type="button">Start generation</button><p class="subtle">Outputs are saved in <code>outputs/browser_demo</code>.</p></aside>
<main class="main"><div class="notice error" id="errorBox"></div><section class="card empty-state" id="emptyState"><div class="empty-inner"><div class="empty-symbol"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><rect x="3.5" y="4" width="17" height="16" rx="3"/><path d="M8 9h8M8 13h5M8 17h3"/><path d="m16 14 2 2 3-4"/></svg></div><h2>Your run will appear here</h2><p>Choose a source file, select narration and voice options, then start generation. Progress and downloadable outputs will show up in this panel.</p></div></section>
<section class="card progress-card" id="progressCard"><div class="progress-top"><div><div class="progress-title" id="progressTitle">Preparing your run</div><div class="progress-desc" id="progressDescription">The pipeline is working on your source.</div></div><div style="display:flex;align-items:center;gap:8px"><button class="mini-button hidden" id="cancelButton" type="button">Stop run</button><span class="status-chip" id="statusChip">QUEUED</span></div></div><div class="progress-track"><i></i></div><div class="steps"><div class="step" id="stepPipeline">CONTENT &amp; NARRATION</div><div class="step" id="stepVoice">VOICE SYNTHESIS</div><div class="step" id="stepVideo">VIDEO RENDER</div></div></section>
<section class="results" id="results"><div class="stats"><div class="card stat"><span>Input type</span><strong id="statKind">—</strong><small>Detected source</small></div><div class="card stat"><span>Content units</span><strong id="statItems">—</strong><small>Extracted units</small></div><div class="card stat"><span>Narration items</span><strong id="statNarration">—</strong><small>Script segments</small></div><div class="card stat"><span>Speech analysis</span><strong id="statAnalysis" style="font-size:16px">—</strong><small>Optional evidence</small></div></div>
<section class="card result-card" id="videoResult" style="display:none"><div class="section-head"><h2>Generated presentation video</h2><div class="file-actions"><a class="link-button" id="videoDownload" href="#" download>Download MP4</a><a class="link-button" id="timingDownload" href="#" download>Timing map</a></div></div><video class="video-player" id="videoPlayer" controls preload="metadata"></video></section>
<section class="card result-card"><div class="section-head"><h2>Generated files</h2><span class="step-label" id="fileCount">OUTPUTS</span></div><div class="file-actions" id="outputLinks"></div><div class="audio-list" id="audioLinks" style="margin-top:9px"></div></section>
<section class="card result-card"><div class="section-head"><h2>Extracted content</h2><span class="step-label" id="sourceLabel">SOURCE ITEMS</span></div><div class="content-list" id="contentList"></div></section>
<details class="card result-card"><summary class="section-head" style="cursor:pointer;margin:0"><h2>Run log</h2><span class="step-label">LATEST OUTPUT</span></summary><pre class="log" id="runLog"><span class="log-empty">Waiting for a run.</span></pre></details></section>
</main></div><footer class="footer"><span>LOCAL RESEARCH WORKSPACE</span><span>EXTRACT · NARRATE · SYNTHESIZE · RENDER</span></footer></div>
<script>
const $=s=>document.querySelector(s),sourceFile=$('#sourceFile'),drop=$('#dropZone');let activeJob=null,lastLog='';
function esc(v){return String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
function showError(message){const box=$('#errorBox');box.textContent=message;box.classList.add('on')}
function clearError(){$('#errorBox').textContent='';$('#errorBox').classList.remove('on')}
sourceFile.addEventListener('change',()=>{const f=sourceFile.files[0];$('#sourceName').textContent=f?`${f.name} · ${formatBytes(f.size)}`:'No file selected';updateVideoAvailability()});
function formatBytes(n){return n<1048576?`${Math.ceil(n/1024)} KB`:`${(n/1048576).toFixed(1)} MB`}
for(const eventName of ['dragover','dragenter'])drop.addEventListener(eventName,e=>{e.preventDefault();drop.classList.add('over')});for(const eventName of ['dragleave','drop'])drop.addEventListener(eventName,e=>{e.preventDefault();drop.classList.remove('over')});drop.addEventListener('drop',e=>{const f=e.dataTransfer.files[0];if(f){sourceFile.files=e.dataTransfer.files;sourceFile.dispatchEvent(new Event('change'))}});
$('#chooseReference').addEventListener('click',()=>$('#referenceAudio').click());$('#referenceAudio').addEventListener('change',()=>$('#referenceAudioName').value=$('#referenceAudio').files[0]?.name||'Built-in reference voice');
function updateNarrationOptions(){const api=document.querySelector('input[name="narrationMode"]:checked').value==='api';$('#narrationOptions').classList.toggle('hidden',!api||!$('#generateNarration').checked)}document.querySelectorAll('input[name="narrationMode"]').forEach(radio=>radio.addEventListener('change',updateNarrationOptions));$('#generateNarration').addEventListener('change',updateNarrationOptions);updateNarrationOptions();
$('#cloneVoice').addEventListener('change',()=>$('#voiceOptions').classList.toggle('hidden',!$('#cloneVoice').checked));$('#renderVideo').addEventListener('change',()=>{if($('#renderVideo').checked){$('#generateNarration').checked=true;$('#cloneVoice').checked=true;$('#voiceOptions').classList.remove('hidden')}$('#videoOptions').classList.toggle('hidden',!$('#renderVideo').checked);updateNarrationOptions()});
function updateVideoAvailability(){const ext=sourceFile.files[0]?.name.split('.').pop()?.toLowerCase();const supported=ext==='pptx';$('#renderVideo').disabled=!supported;if(!supported&&$('#renderVideo').checked){$('#renderVideo').checked=false;$('#videoOptions').classList.add('hidden')}$('#videoHelp').textContent=supported?'PPTX only; requires narration and voice audio.':'Choose a PPTX source to enable video rendering.'}
$('#runButton').addEventListener('click',startRun);
async function startRun(){clearError();const file=sourceFile.files[0];if(!file){showError('Choose a source file first.');return}if(file.size>500*1024*1024){showError('The browser workspace accepts source files up to 500 MB.');return}if($('#renderVideo').checked&&(!$('#generateNarration').checked||!$('#cloneVoice').checked)){showError('Video rendering requires generated narration and voice audio.');return}const voiceFile=$('#referenceAudio').files[0];const refText=$('#referenceText').value.trim();if(voiceFile&&voiceFile.size>100*1024*1024){showError('Reference WAV files must be smaller than 100 MB.');return}if(voiceFile&&!refText){showError('Add the transcript for the selected reference voice WAV.');return}if(voiceFile&&!voiceFile.name.toLowerCase().endsWith('.wav')){showError('The reference voice sample must be a WAV file.');return}if($('#cloneVoice').checked&&!$('#generateNarration').checked&&!['wav','mp3','m4a','aac','flac','ogg','opus','mp4','mov','mkv','avi','webm','m4v'].includes(file.name.split('.').pop().toLowerCase())){showError('Enable narration before cloning speech.');return}
const form=new FormData();form.append('source',file);form.append('narration_mode',document.querySelector('input[name="narrationMode"]:checked').value);form.append('narration_greeting',$('#narrationGreeting').value);form.append('generate_narration',$('#generateNarration').checked?'1':'0');form.append('clone_voice',$('#cloneVoice').checked?'1':'0');form.append('reference_text',refText);form.append('render_video',$('#renderVideo').checked?'1':'0');form.append('buffer_seconds',$('#bufferSeconds').value);form.append('speech_analysis',$('#speechAnalysis').checked?'1':'0');form.append('instruction',$('#instruction').value.trim());form.append('asr_model',$('#asrModel').value);form.append('asr_device',$('#asrDevice').value);if(voiceFile)form.append('reference_audio',voiceFile);
$('#runButton').disabled=true;$('#emptyState').style.display='none';$('#results').classList.remove('on');$('#progressCard').classList.add('on');$('#statusChip').textContent='SUBMITTING';$('#progressTitle').textContent='Starting your run';$('#progressDescription').textContent='Uploading files and preparing the pipeline.';try{const response=await fetch('/api/jobs',{method:'POST',body:form});const data=await response.json();if(!response.ok)throw new Error(data.error||'Could not start the pipeline.');activeJob=data.job_id;pollJob()}catch(error){showError(error.message);$('#progressCard').classList.remove('on');$('#emptyState').style.display='grid';$('#runButton').disabled=false}}
async function pollJob(){if(!activeJob)return;try{const response=await fetch(`/api/jobs/${encodeURIComponent(activeJob)}`,{cache:'no-store'});const job=await response.json();if(!response.ok)throw new Error(job.error||'Could not read job status.');renderJob(job);if(job.status==='queued'||job.status==='running'){setTimeout(pollJob,1400)}else{$('#runButton').disabled=false;$('#cancelButton').classList.add('hidden');if(job.status==='failed')showError(job.error||'The pipeline failed.')}}catch(error){showError(error.message);$('#runButton').disabled=false}}
function renderJob(job){$('#progressCard').classList.add('on');$('#statusChip').textContent=job.status.toUpperCase();$('#progressTitle').textContent=job.stage_label||'Processing';$('#progressDescription').textContent=job.message||'Working on the selected input.';$('#cancelButton').classList.toggle('hidden',!['queued','running'].includes(job.status));for(const [id,on] of [['stepPipeline',job.stage==='pipeline'||job.stage==='voice'||job.stage==='video'||job.stage==='complete'],['stepVoice',job.stage==='voice'||(job.stage==='video'&&job.has_voice)||(job.stage==='complete'&&job.has_voice)],['stepVideo',job.stage==='video'||(job.stage==='complete'&&job.has_video)]])$(`#${id}`).classList.toggle('active',!!on);const log=(job.logs||[]).join('');if(log!==lastLog){$('#runLog').textContent=log||'Waiting for pipeline output.';$('#runLog').scrollTop=$('#runLog').scrollHeight;lastLog=log}if(job.result)renderResult(job.result);if(job.status==='failed')$('#progressDescription').textContent='The run stopped. Review the log and error message.'}
$('#cancelButton').addEventListener('click',async()=>{if(!activeJob)return;$('#cancelButton').disabled=true;try{await fetch(`/api/jobs/${encodeURIComponent(activeJob)}/cancel`,{method:'POST'})}finally{setTimeout(()=>$('#cancelButton').disabled=false,1800)}})
function renderResult(result){const s=result.summary||{};$('#results').classList.add('on');$('#statKind').textContent=(s.input_kind||'—').toUpperCase();$('#statItems').textContent=s.content_count??'—';$('#statNarration').textContent=s.narration_count??'—';$('#statAnalysis').textContent=(s.analysis_status||'not started').replaceAll('_',' ');$('#sourceLabel').textContent=esc(s.filename||'SOURCE ITEMS');$('#contentList').innerHTML=(s.content_preview||[]).map(item=>`<div class="content-item"><div class="content-meta">${esc(item.kind)} · ${esc(item.index)}</div><div class="content-text">${esc(item.text||'(No extractable text)')}</div></div>`).join('')||'<div class="helper">No content preview is available.</div>';const out=result.outputs||{};const links=[];if(out.normalized_url)links.push(`<a class="link-button" href="${esc(out.normalized_url)}" download>Normalized JSON</a>`);if(out.video_url){links.push(`<a class="link-button" href="${esc(out.video_url)}" download>Presentation MP4</a>`);$('#videoResult').style.display='block';$('#videoDownload').href=out.video_url;$('#timingDownload').href=out.timing_url||'#';$('#videoPlayer').src=out.video_url;$('#videoPlayer').load()}else{$('#videoResult').style.display='none';$('#videoPlayer').removeAttribute('src')}if(out.timing_url&&!out.video_url)links.push(`<a class="link-button" href="${esc(out.timing_url)}" download>Timing map</a>`);$('#outputLinks').innerHTML=links.join('');$('#fileCount').textContent=`${links.length+(out.audio_urls||[]).length} FILES`;$('#audioLinks').innerHTML=(out.audio_urls||[]).map((audio,index)=>`<a class="audio-link" href="${esc(audio.url)}" download>Slide audio ${String(audio.slide_number??index+1).padStart(2,'0')} <span>WAV</span></a>`).join('')}
</script><script>const restoredJob=new URLSearchParams(location.search).get('job');if(restoredJob){activeJob=restoredJob;document.querySelector('#emptyState').style.display='none';pollJob()}</script></body></html>'''


def _safe_name(filename: str, fallback: str) -> str:
    normalized = filename.replace("\\", "/").split("/")[-1].strip()
    return normalized or fallback


def _parse_multipart(content_type: str, body: bytes) -> tuple[dict[str, str], dict[str, tuple[str, bytes]]]:
    headers = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
    message = BytesParser(policy=default).parsebytes(headers + body)
    fields: dict[str, str] = {}
    files: dict[str, tuple[str, bytes]] = {}
    if not message.is_multipart():
        raise ValueError("Expected a multipart form submission.")
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        payload = part.get_payload(decode=True) or b""
        filename = part.get_filename()
        if filename:
            files[name] = (_safe_name(filename, "upload.bin"), payload)
        else:
            charset = part.get_content_charset() or "utf-8"
            fields[name] = payload.decode(charset, errors="replace")
    return fields, files


def _append_log(job_id: str, line: str) -> None:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            return
        lowered = line.casefold()
        if "loading qwen3-tts" in lowered or "synthesizing narration" in lowered:
            job["stage"] = "voice"
            job["stage_label"] = "Synthesizing cloned narration"
            job["message"] = "Generating speech from the selected reference voice."
        logs = job.setdefault("logs", [])
        assert isinstance(logs, list)
        logs.append(line)
        if len(logs) > 220:
            del logs[:-220]


def _run_logged(job_id: str, command: list[str], *, stage: str) -> int:
    with JOBS_LOCK:
        job = JOBS[job_id]
        job["stage"] = stage
        job["stage_label"] = "Generating narration and analyzing content" if stage == "pipeline" else "Rendering synchronized slide video"
        job["message"] = "The process is running. Long voice synthesis runs will report progress in the log."
    _append_log(job_id, "$ " + subprocess.list2cmdline(command) + "\n")
    process = subprocess.Popen(
        command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", bufsize=1,
    )
    with JOBS_LOCK:
        ACTIVE_PROCESSES[job_id] = process
        if JOBS[job_id].get("cancel_requested"):
            process.terminate()
    assert process.stdout is not None
    for line in process.stdout:
        _append_log(job_id, line)
    return_code = process.wait()
    with JOBS_LOCK:
        ACTIVE_PROCESSES.pop(job_id, None)
    return return_code


def _file_url(job_id: str, path: Path) -> str:
    job_dir = (JOB_ROOT / job_id).resolve()
    relative = path.resolve().relative_to(job_dir)
    return f"/files/{job_id}/" + "/".join(relative.parts)


def _build_result(job_id: str, normalized_path: Path, output_dir: Path, render_video: bool) -> dict[str, object]:
    representation = json.loads(normalized_path.read_text(encoding="utf-8"))
    content = representation.get("content_items", [])
    preview = []
    for item in content[:40]:
        text = str(item.get("text", ""))
        preview.append({
            "kind": item.get("kind", "content"),
            "index": item.get("index", ""),
            "text": text[:1800] + ("…" if len(text) > 1800 else ""),
        })
    output: dict[str, object] = {
        "summary": {
            "input_kind": representation.get("input", {}).get("kind", "unknown"),
            "filename": representation.get("input", {}).get("filename", "source"),
            "content_count": len(content),
            "narration_count": len(representation.get("narration", [])),
            "analysis_status": representation.get("speech_analysis", {}).get("status", "not_started"),
            "content_preview": preview,
        },
        "outputs": {"normalized_url": _file_url(job_id, normalized_path), "audio_urls": []},
    }
    audio_urls = []
    for artifact in representation.get("artifacts", []):
        if artifact.get("kind") != "generated_tts":
            continue
        audio_path = Path(artifact.get("path", ""))
        if not audio_path.is_file():
            continue
        number = artifact.get("metadata", {}).get("slide_number")
        if number is None:
            number = len(audio_urls) + 1
        audio_urls.append({"slide_number": number, "url": _file_url(job_id, audio_path)})
    output["outputs"]["audio_urls"] = audio_urls  # type: ignore[index]
    if render_video:
        video_path = output_dir / "presentation.mp4"
        timing_path = output_dir / "presentation_timing.json"
        if video_path.is_file():
            output["outputs"]["video_url"] = _file_url(job_id, video_path)  # type: ignore[index]
        if timing_path.is_file():
            output["outputs"]["timing_url"] = _file_url(job_id, timing_path)  # type: ignore[index]
    return output


def _run_job(job_id: str, source_path: Path, output_dir: Path, options: dict[str, object]) -> None:
    with JOBS_LOCK:
        JOBS[job_id]["status"] = "queued"
        JOBS[job_id]["stage_label"] = "Waiting for the generation slot"
        JOBS[job_id]["message"] = "Only one generation job runs at a time to protect local GPU memory."
    with RUN_LOCK:
        with JOBS_LOCK:
            if JOBS[job_id].get("cancel_requested"):
                JOBS[job_id].update(
                    status="cancelled", stage="cancelled", stage_label="Run cancelled",
                    message="The queued run was cancelled before it started.",
                )
                return
            JOBS[job_id]["status"] = "running"
            JOBS[job_id]["stage"] = "pipeline"
        command = [
            sys.executable, str(ROOT / "main.py"), "--input", str(source_path),
            "--output-dir", str(output_dir), "--narration-mode", str(options["narration_mode"]),
            "--narration-greeting", str(options.get("narration_greeting", "hello_everyone")),
            "--instruction-mode", "rule",
            "--asr-model", str(options["asr_model"]), "--asr-device", str(options["asr_device"]),
            "--verbose",
        ]
        if options.get("generate_narration"):
            command.append("--generate-narration")
        if options.get("instruction"):
            command.extend(["--instruction", str(options["instruction"])])
        if options.get("speech_analysis"):
            command.append("--enable-speech-analysis")
        if options.get("clone_voice"):
            command.extend([
                "--generate-audio", "--reference-audio", str(options["reference_audio"]),
                "--reference-text-file", str(options["reference_text_file"]),
            ])
        code = _run_logged(job_id, command, stage="pipeline")
        if code != 0:
            with JOBS_LOCK:
                job = JOBS[job_id]
                if job.get("cancel_requested"):
                    job.update(status="cancelled", stage="cancelled", stage_label="Run cancelled", message="The active process was stopped.")
                    return
                job["status"] = "failed"
                job["stage"] = "failed"
                job["stage_label"] = "Pipeline failed"
                logs = job.get("logs", [])
                tail = "".join(logs[-25:]) if isinstance(logs, list) else ""
                job["error"] = tail[-3500:] or f"Pipeline exited with code {code}."
            return

        normalized_path = output_dir / "normalized.json"
        if not normalized_path.is_file():
            with JOBS_LOCK:
                JOBS[job_id].update(status="failed", stage="failed", stage_label="Pipeline output missing", error="The pipeline completed without normalized.json.")
            return

        if options.get("render_video"):
            video_command = [
                sys.executable, str(ROOT / "render_video.py"), "--presentation", str(source_path),
                "--normalized-json", str(normalized_path), "--audio-dir", str(output_dir / "derived"),
                "--output", str(output_dir / "presentation.mp4"), "--buffer-seconds", str(options["buffer_seconds"]),
            ]
            code = _run_logged(job_id, video_command, stage="video")
            if code != 0:
                with JOBS_LOCK:
                    job = JOBS[job_id]
                    if job.get("cancel_requested"):
                        job.update(status="cancelled", stage="cancelled", stage_label="Run cancelled", message="The active process was stopped.")
                        return
                    job["status"] = "failed"
                    job["stage"] = "failed"
                    job["stage_label"] = "Video rendering failed"
                    logs = job.get("logs", [])
                    tail = "".join(logs[-25:]) if isinstance(logs, list) else ""
                    job["error"] = tail[-3500:] or f"Video renderer exited with code {code}."
                return

        try:
            result = _build_result(job_id, normalized_path, output_dir, bool(options.get("render_video")))
        except Exception as exc:
            with JOBS_LOCK:
                JOBS[job_id].update(status="failed", stage="failed", stage_label="Could not prepare results", error=str(exc))
            return
        with JOBS_LOCK:
            job = JOBS[job_id]
            job.update(
                status="complete", stage="complete", stage_label="Run complete",
                message="Your files are ready to preview and download.", result=result,
                has_voice=bool(options.get("clone_voice")), has_video=bool(options.get("render_video")),
            )


def _safe_run_job(job_id: str, source_path: Path, output_dir: Path, options: dict[str, object]) -> None:
    try:
        _run_job(job_id, source_path, output_dir, options)
    except Exception as exc:
        with JOBS_LOCK:
            job = JOBS.get(job_id)
            if job is not None:
                job.update(
                    status="failed", stage="failed", stage_label="Run failed",
                    message="The job ended unexpectedly.", error=f"{type(exc).__name__}: {exc}",
                )
        _append_log(job_id, f"\n[studio] {type(exc).__name__}: {exc}\n")


class DemoHandler(BaseHTTPRequestHandler):
    server_version = "PresentationStudio/2.0"

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            body = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if parsed.path.startswith("/api/jobs/"):
            job_id = parsed.path.rsplit("/", 1)[-1]
            with JOBS_LOCK:
                job = JOBS.get(job_id)
                if job is None:
                    output_dir = JOB_ROOT / job_id / "output"
                    normalized_path = output_dir / "normalized.json"
                    video_path = output_dir / "presentation.mp4"
                    if normalized_path.is_file() and video_path.is_file():
                        job = {
                            "job_id": job_id, "status": "complete", "stage": "complete",
                            "stage_label": "Recovered completed run",
                            "message": "Recovered narration and video are ready to preview and download.",
                            "logs": [], "has_voice": True, "has_video": True,
                        }
                        JOBS[job_id] = job
                        try:
                            job["result"] = _build_result(job_id, normalized_path, output_dir, True)
                        except Exception as exc:
                            job["status"] = "failed"
                            job["error"] = f"Could not load recovered result: {exc}"
                if job is not None and job.get("status") in {"cancelled", "failed"}:
                    output_dir = JOB_ROOT / job_id / "output"
                    normalized_path = output_dir / "normalized.json"
                    video_path = output_dir / "presentation.mp4"
                    if normalized_path.is_file() and video_path.is_file():
                        try:
                            recovered_result = _build_result(job_id, normalized_path, output_dir, True)
                        except Exception as exc:
                            job["recovery_error"] = str(exc)
                        else:
                            audio_count = len(recovered_result.get("outputs", {}).get("audio_urls", []))
                            job.update(
                                status="complete", stage="complete", stage_label="Run complete",
                                message="Recovered narration and video are ready to preview and download.",
                                result=recovered_result, has_voice=audio_count > 0, has_video=True,
                            )
                snapshot = dict(job) if job else None
            if snapshot is None:
                self._json_response(404, {"error": "Run not found."})
            else:
                self._json_response(200, snapshot)
            return
        if parsed.path.startswith("/files/"):
            self._serve_job_file(parsed.path)
            return
        self.send_error(404)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path.startswith("/api/jobs/") and parsed.path.endswith("/cancel"):
            job_id = parsed.path.split("/")[-2]
            with JOBS_LOCK:
                job = JOBS.get(job_id)
                process = ACTIVE_PROCESSES.get(job_id)
                if job is None:
                    self._json_response(404, {"error": "Run not found."})
                    return
                if job.get("status") not in {"queued", "running"}:
                    self._json_response(409, {"error": "This run is already finished."})
                    return
                job["cancel_requested"] = True
                job["message"] = "Stopping the active process."
                if process is not None:
                    process.terminate()
            self._json_response(202, {"status": "cancelling"})
            return
        if parsed.path != "/api/jobs":
            self._json_response(404, {"error": "Not found."})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if size <= 0 or size > MAX_REQUEST_BYTES:
                self._json_response(413, {"error": "The total upload must be smaller than 500 MB."})
                return
            content_type = self.headers.get("Content-Type", "")
            body = self.rfile.read(size)
            fields, files = _parse_multipart(content_type, body)
            narration_greeting = fields.get("narration_greeting", "hello_everyone")
            if narration_greeting not in GREETINGS:
                self._json_response(400, {"error": "Choose a supported opening greeting."})
                return
            if "source" not in files:
                self._json_response(400, {"error": "Choose a source file before starting the run."})
                return
            source_name, source_bytes = files["source"]
            suffix = Path(source_name).suffix.lower()
            if suffix not in ALLOWED_INPUT_SUFFIXES:
                self._json_response(415, {"error": "Unsupported source type. Choose PPTX, PDF, DOCX, TXT, audio, or video."})
                return
            if not source_bytes:
                self._json_response(400, {"error": "The selected source file is empty."})
                return

            clone_voice = fields.get("clone_voice") == "1"
            render_video = fields.get("render_video") == "1"
            generate_narration = fields.get("generate_narration") == "1"
            if render_video and suffix != ".pptx":
                self._json_response(400, {"error": "Video rendering currently requires a PPTX source."})
                return
            if render_video and not (clone_voice and generate_narration):
                self._json_response(400, {"error": "Video rendering requires narration and cloned-voice audio."})
                return
            if clone_voice and not generate_narration and suffix not in {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}:
                self._json_response(400, {"error": "Enable narration when cloning speech from document content."})
                return

            job_id = uuid.uuid4().hex
            job_dir = JOB_ROOT / job_id
            output_dir = job_dir / "output"
            job_dir.mkdir(parents=True, exist_ok=False)
            source_path = job_dir / f"source{suffix}"
            source_path.write_bytes(source_bytes)

            reference_audio = ROOT / "samples" / "yuv.wav"
            reference_text_file = ROOT / "voice_references" / "yuv_ref.txt"
            reference_payload = files.get("reference_audio")
            if clone_voice and reference_payload:
                reference_name, reference_bytes = reference_payload
                if len(reference_bytes) > MAX_REFERENCE_BYTES:
                    self._json_response(413, {"error": "Reference WAV must be smaller than 100 MB."})
                    return
                if Path(reference_name).suffix.lower() != ".wav" or not reference_bytes:
                    self._json_response(415, {"error": "Reference voice must be a non-empty WAV file."})
                    return
                reference_audio = job_dir / "reference.wav"
                reference_audio.write_bytes(reference_bytes)
                transcript = fields.get("reference_text", "").strip()
                if not transcript:
                    self._json_response(400, {"error": "Add the transcript spoken in the custom reference WAV."})
                    return
                reference_text_file = job_dir / "reference_transcript.txt"
                reference_text_file.write_text(transcript, encoding="utf-8")
            elif clone_voice and fields.get("reference_text", "").strip():
                reference_text_file = job_dir / "reference_transcript.txt"
                reference_text_file.write_text(fields["reference_text"].strip(), encoding="utf-8")

            try:
                buffer_seconds = float(fields.get("buffer_seconds", "1.0"))
            except ValueError:
                self._json_response(400, {"error": "Pause duration must be a number between 0 and 10 seconds."})
                return
            if not 0 <= buffer_seconds <= 10:
                self._json_response(400, {"error": "Pause duration must be between 0 and 10 seconds."})
                return

            options: dict[str, object] = {
                "narration_mode": fields.get("narration_mode", "template"),
                "narration_greeting": narration_greeting,
                "generate_narration": generate_narration,
                "clone_voice": clone_voice,
                "reference_audio": reference_audio,
                "reference_text_file": reference_text_file,
                "render_video": render_video,
                "buffer_seconds": buffer_seconds,
                "speech_analysis": fields.get("speech_analysis") == "1",
                "instruction": fields.get("instruction", "").strip(),
                "asr_model": fields.get("asr_model", "base"),
                "asr_device": fields.get("asr_device", "auto"),
            }
            with JOBS_LOCK:
                JOBS[job_id] = {
                    "job_id": job_id, "status": "queued", "stage": "queued",
                    "stage_label": "Run queued", "message": "Your run is ready to start.",
                    "logs": [], "created_at": time.time(),
                    "has_voice": clone_voice, "has_video": render_video,
                }
            thread = threading.Thread(target=_safe_run_job, args=(job_id, source_path, output_dir, options), daemon=True)
            thread.start()
            self._json_response(202, {"job_id": job_id})
        except ValueError as exc:
            self._json_response(400, {"error": str(exc)})
        except Exception as exc:
            self._json_response(500, {"error": f"Could not start the run: {exc}"})

    def _serve_job_file(self, path: str) -> None:
        parts = [unquote(part) for part in path.split("/")[2:]]
        if len(parts) < 2 or any(part in {"", ".", ".."} for part in parts):
            self.send_error(400)
            return
        job_dir = (JOB_ROOT / parts[0]).resolve()
        file_path = (job_dir.joinpath(*parts[1:])).resolve()
        if not file_path.is_relative_to(job_dir) or not file_path.is_file():
            self.send_error(404)
            return
        content_type = mimetypes.guess_type(file_path.name)[0] or "application/octet-stream"
        try:
            payload = file_path.read_bytes()
        except OSError:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Content-Disposition", f'inline; filename="{file_path.name}"')
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(payload)

    def _json_response(self, status: int, value: dict[str, object]) -> None:
        body = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        print(f"[studio] {self.address_string()} - {format % args}")


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 8765), DemoHandler)
    print("Presentation Studio is ready at http://127.0.0.1:8765")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Presentation Studio.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
