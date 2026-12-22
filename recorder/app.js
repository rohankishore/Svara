const $ = id => document.getElementById(id);
let prompts, session = JSON.parse(localStorage.getItem("session") || "null");
let index = 0, chunks = [], stream, ctx, take = null;

// --- storage ---
const dbReady = new Promise((ok, no) => {
  const r = indexedDB.open("svara", 1);
  r.onupgradeneeded = () => r.result.createObjectStore("clips", { keyPath: "file" });
  r.onsuccess = () => ok(r.result);
  r.onerror = () => no(r.error);
});
async function store(mode, fn) {
  const db = await dbReady;
  return new Promise((ok, no) => {
    const t = db.transaction("clips", mode);
    const req = fn(t.objectStore("clips"));
    t.oncomplete = () => ok(req.result);
    t.onerror = t.onabort = () => no(t.error);
  });
}
const allClips = () => store("readonly", s => s.getAll());

// --- audio ---
function wav(samples, rate) {
  const v = new DataView(new ArrayBuffer(44 + samples.length * 2));
  const str = (o, s) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  str(0, "RIFF"); v.setUint32(4, 36 + samples.length * 2, true); str(8, "WAVEfmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, rate, true); v.setUint32(28, rate * 2, true);
  v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  str(36, "data"); v.setUint32(40, samples.length * 2, true);
  samples.forEach((x, i) => v.setInt16(44 + i * 2, Math.max(-1, Math.min(1, x)) * 32767, true));
  return new Blob([v], { type: "audio/wav" });
}
function check(samples, rate) {
  let peak = 0, sum = 0;
  for (const x of samples) { peak = Math.max(peak, Math.abs(x)); sum += x * x; }
  const secs = samples.length / rate, rms = Math.sqrt(sum / (samples.length || 1));
  if (secs < 1) return "Too short. Please redo.";
  if (secs > 15) return "Over 15 seconds. Please redo in a shorter take.";
  if (peak >= 0.99) return "Too loud (clipping). Move back and redo.";
  if (rms < 0.01) return "Very quiet. Move closer and redo.";
  return "";
}
async function startRec() {
  stream = await navigator.mediaDevices.getUserMedia({ audio: {
    echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1 } });
  ctx = new AudioContext();
  await ctx.audioWorklet.addModule("worklet.js");
  const node = new AudioWorkletNode(ctx, "capture");
  chunks = [];
  node.port.onmessage = e => chunks.push(e.data);
  ctx.createMediaStreamSource(stream).connect(node);
  node.connect(ctx.destination); // outputs silence, keeps the node running
  await ctx.resume();
}
async function stopRec() {
  stream.getTracks().forEach(t => t.stop());
  const rate = ctx.sampleRate;
  await ctx.close();
  const samples = new Float32Array(chunks.reduce((n, c) => n + c.length, 0));
  let o = 0;
  for (const c of chunks) { samples.set(c, o); o += c.length; }
  take = { blob: wav(samples, rate), rate };
  $("player").src = URL.createObjectURL(take.blob);
  $("player").hidden = false;
  $("warn").textContent = check(samples, rate);
  $("save").disabled = samples.length < rate;
}

// --- UI ---
const isFree = t => t.startsWith("Free talk");
function clearTake() {
  take = null; $("player").hidden = true; $("warn").textContent = ""; $("save").disabled = true;
}
async function refresh() {
  const clips = await allClips();
  $("count").textContent = `${clips.length} saved, ${clips.filter(c => !c.uploaded).length} not uploaded`;
}
function show() {
  $("setup").hidden = !!session;
  $("record").hidden = !session;
  if (!session) return;
  const list = prompts[session.accent];
  $("info").textContent = `${session.speaker} · ${index % list.length + 1}/${list.length}`;
  $("prompt").textContent = list[index % list.length];
  clearTake(); refresh();
}
$("start").onclick = () => {
  const consent = document.querySelector("[name=consent]:checked")?.value;
  if (!consent || !$("adult").checked) return alert("Choose a consent option and tick the box.");
  const accent = $("accent").value;
  // random suffix so two phones never produce the same ID
  const speaker = `${accent}_${crypto.randomUUID().slice(0, 6)}`;
  session = { speaker, accent, consent, consented_at: new Date().toISOString() };
  localStorage.setItem("session", JSON.stringify(session));
  index = 0; show();
};
let recording = false;
$("rec").onclick = async () => {
  $("rec").disabled = true;
  try {
    if (!recording) { clearTake(); await startRec(); } else await stopRec();
    recording = !recording;
    $("rec").textContent = recording ? "Stop" : "Record";
    $("skip").disabled = $("reset").disabled = recording;
  } catch (e) {
    stream?.getTracks().forEach(t => t.stop());
    $("warn").textContent = "Mic error: " + e.message;
  }
  $("rec").disabled = false;
};
$("save").onclick = async () => {
  const list = prompts[session.accent], prompt = list[index % list.length];
  await store("readwrite", s => s.put({
    file: `${session.speaker}_${Date.now()}.wav`, ...session,
    // free talk has no known text: transcribe it later
    text: isFree(prompt) ? "" : prompt, prompt, sample_rate: take.rate,
    blob: take.blob, uploaded: false }));
  index++; show();
};
$("skip").onclick = () => { index++; show(); };
$("reset").onclick = () => { localStorage.removeItem("session"); session = null; show(); };

$("export").onclick = async () => {
  const clips = await allClips();
  if (!clips.length) return alert("Nothing recorded yet.");
  const zip = new JSZip(), q = s => `"${String(s).replace(/"/g, '""')}"`;
  const cols = ["file", "speaker", "accent", "text", "prompt", "consent", "consented_at", "sample_rate"];
  zip.file("metadata.csv", [cols.join(","), ...clips.map(c => cols.map(k => q(c[k])).join(","))].join("\n"));
  clips.forEach(c => zip.file("wavs/" + c.file, c.blob));
  const a = document.createElement("a");
  a.href = URL.createObjectURL(await zip.generateAsync({ type: "blob" }));
  a.download = "svara_recordings.zip"; a.click();
};

async function send(path, body, type) {
  const r = await fetch(`${CONFIG.SUPABASE_URL}/storage/v1/object/${CONFIG.BUCKET}/${path}`, {
    method: "POST", body,
    headers: { apikey: CONFIG.SUPABASE_ANON_KEY,
      Authorization: `Bearer ${CONFIG.SUPABASE_ANON_KEY}`, "Content-Type": type } });
  if (r.ok) return;
  const err = await r.text();
  if (!/Duplicate|already exists/i.test(err)) throw new Error(err); // duplicate = sent earlier
}
$("upload").onclick = async () => {
  if (!CONFIG.SUPABASE_URL) return alert("Upload is not set up. Use Download zip.");
  $("upload").disabled = true;
  try {
    for (const c of (await allClips()).filter(c => !c.uploaded)) {
      const { blob, uploaded, ...meta } = c, base = `${c.speaker}/${c.file}`;
      await send(base, blob, "audio/wav");
      await send(base.replace(/wav$/, "json"), JSON.stringify(meta), "application/json");
      await store("readwrite", s => s.put({ ...c, uploaded: true }));
      await refresh();
    }
  } catch (e) { alert("Upload stopped: " + e.message); }
  $("upload").disabled = false;
};

navigator.storage?.persist?.();
if ("serviceWorker" in navigator) navigator.serviceWorker.register("sw.js");
fetch("prompts.json").then(r => r.json()).then(p => { prompts = p; show(); });
