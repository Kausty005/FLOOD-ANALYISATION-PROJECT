// static/main.js (robust upload + link handling)
const uploadBtn = document.getElementById('uploadBtn');
const videoInput = document.getElementById('videoInput');
const status = document.getElementById('status');
const preview = document.getElementById('preview');
const resultsPre = document.getElementById('results');
const links = document.getElementById('links');

const curMaxEl = document.getElementById('curMax');
const curMeanEl = document.getElementById('curMean');
const curFrameEl = document.getElementById('curFrame');
const totalFramesEl = document.getElementById('totalFrames');
const sparkCanvas = document.getElementById('depthSpark');
const sctx = sparkCanvas ? sparkCanvas.getContext('2d') : null;

let framesData = [];
let videoFPS = 20.0;

uploadBtn.onclick = async () => {
  if (!videoInput.files.length) { alert('Pick a video'); return; }
  const file = videoInput.files[0];
  preview.src = URL.createObjectURL(file);
  status.innerText = 'Uploading... (this can take a bit)';
  resultsPre.style.display = 'none';
  links.innerHTML = '';

  const fd = new FormData();
  fd.append('video', file);

  try {
    const resp = await fetch('/upload', { method: 'POST', body: fd });
    const text = await resp.text();

    // try parse JSON, otherwise show server text for debugging
    let data = null;
    try {
      data = JSON.parse(text);
    } catch (e) {
      console.error('Server returned non-JSON response:', text);
      status.innerText = 'Server error — check console for details';
      resultsPre.style.display = 'block';
      resultsPre.innerText = text;
      return;
    }

    // If server indicated an error, show it
    if (data.status === 'error' || resp.status >= 400) {
      console.error('Server error response:', data);
      status.innerText = `Error: ${data.message || 'server error'}`;
      resultsPre.style.display = 'block';
      resultsPre.innerText = (data.traceback || JSON.stringify(data, null, 2));
      return;
    }

    // Successful response: normalize and compute URLs safely
    status.innerText = 'Done. Results loaded.';
    framesData = data.frames || data.frames_results || [];
    totalFramesEl.innerText = framesData.length || '-';
    drawSparkline(framesData);

    // Build annotated video URL:
    // backend may return either annotated_video_url OR annotated_video (filename)
    let annotatedUrl = data.annotated_video_url;
    if (!annotatedUrl && data.annotated_video) {
      // if server gave filename, construct path
      annotatedUrl = `/outputs/${data.annotated_video}`;
    }
    // Build results JSON URL:
    let resultsUrl = data.results_url;
    if (!resultsUrl && data.results) {
      resultsUrl = `/outputs/${data.results}`;
    }
    if (!resultsUrl && data.results_path) resultsUrl = data.results_path;

    // show links (only when we have valid URLs)
    const linkParts = [];
    if (annotatedUrl) linkParts.push(`<a href="${annotatedUrl}" target="_blank">Download annotated video</a>`);
    if (resultsUrl) linkParts.push(`<a href="${resultsUrl}" target="_blank">Download JSON results</a>`);
    links.innerHTML = linkParts.join('  |  ');

    // load annotated video into the player (prefer server-produced annotated file)
    if (annotatedUrl) {
      preview.src = annotatedUrl;
      preview.load();
    } else {
      // keep local preview if annotated not available
      preview.src = URL.createObjectURL(file);
      preview.load();
    }

    // wire metadata/timeupdate
    preview.onloadedmetadata = () => {
      const dur = preview.duration || 0;
      if (framesData.length > 1 && dur > 0) {
        videoFPS = framesData.length / dur;
        totalFramesEl.innerText = framesData.length;
      }
    };
    preview.ontimeupdate = () => {
      const t = preview.currentTime;
      const frameIdx = Math.min(framesData.length - 1, Math.floor(t * videoFPS));
      updateDepthReadout(frameIdx);
      drawSparkline(framesData, frameIdx);
    };

    // Show compact JSON for debugging if you want
    resultsPre.style.display = 'none';
    resultsPre.innerText = JSON.stringify(data, null, 2);

  } catch (err) {
    console.error('Upload failed:', err);
    status.innerText = 'Upload failed — see console for details';
    resultsPre.style.display = 'block';
    resultsPre.innerText = err.toString();
  }
};

function updateDepthReadout(idx) {
  if (!framesData || framesData.length === 0 || idx < 0 || idx >= framesData.length) {
    if (curMaxEl) curMaxEl.innerText = '-';
    if (curMeanEl) curMeanEl.innerText = '-';
    if (curFrameEl) curFrameEl.innerText = '-';
    return;
  }
  const f = framesData[idx];
  if (curMaxEl) curMaxEl.innerText = (f.max_depth_ft || 0).toFixed(2);
  if (curMeanEl) curMeanEl.innerText = (f.mean_depth_ft || 0).toFixed(2);
  if (curFrameEl) curFrameEl.innerText = (f.frame || idx);
}

function drawSparkline(frames, highlightIdx = -1) {
  if (!sctx) return;
  const w = sparkCanvas.width;
  const h = sparkCanvas.height;
  sctx.clearRect(0,0,w,h);
  if (!frames || frames.length === 0) {
    sctx.strokeStyle = '#444';
    sctx.strokeRect(0,0,w,h);
    return;
  }
  const values = frames.map(f => (f.max_depth_ft || 0));
  const maxVal = Math.max(...values);
  const minVal = Math.min(...values);
  const pad = 6;
  const innerW = w - pad*2;
  const innerH = h - pad*2;

  sctx.strokeStyle = '#20303a';
  sctx.lineWidth = 1;
  sctx.beginPath();
  sctx.moveTo(pad, pad + innerH/2);
  sctx.lineTo(pad + innerW, pad + innerH/2);
  sctx.stroke();

  sctx.beginPath();
  const n = values.length;
  for (let i = 0; i < n; ++i) {
    const x = pad + (i / Math.max(1, n-1)) * innerW;
    const yNorm = (maxVal === minVal) ? 0.5 : (values[i] - minVal) / (maxVal - minVal);
    const y = pad + (1 - yNorm) * innerH;
    if (i === 0) sctx.moveTo(x,y); else sctx.lineTo(x,y);
  }
  sctx.lineWidth = 2;
  sctx.strokeStyle = '#7fd1ff';
  sctx.stroke();

  sctx.lineTo(pad + innerW, pad + innerH);
  sctx.lineTo(pad, pad + innerH);
  sctx.closePath();
  sctx.fillStyle = 'rgba(127,209,255,0.08)';
  sctx.fill();

  if (highlightIdx >= 0 && highlightIdx < n) {
    const hx = pad + (highlightIdx / Math.max(1, n-1)) * innerW;
    sctx.beginPath();
    sctx.moveTo(hx, pad);
    sctx.lineTo(hx, pad + innerH);
    sctx.lineWidth = 1;
    sctx.strokeStyle = '#ffd166';
    sctx.stroke();

    const yNorm = (maxVal === minVal) ? 0.5 : (values[highlightIdx] - minVal) / (maxVal - minVal);
    const hy = pad + (1 - yNorm) * innerH;
    sctx.beginPath();
    sctx.fillStyle = '#ffd166';
    sctx.arc(hx, hy, 3, 0, Math.PI*2);
    sctx.fill();
  }

  sctx.fillStyle = '#cbd5e1';
  sctx.font = '12px Arial';
  sctx.fillText(`${maxVal.toFixed(2)} ft`, 8, 12);
  sctx.fillText(`${minVal.toFixed(2)} ft`, 8, h-6);
}