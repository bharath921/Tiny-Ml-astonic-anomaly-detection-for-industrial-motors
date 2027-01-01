// The page asks the local server for the latest second of data. It uses no outside library.
{
const $ = id => document.getElementById(id);
const SENSORS = {
  sound: ["Sound", "dBFS", 1], vibration: ["Vibration", "g RMS", 2], current: ["Current", "A", 2],
  temperature: ["Temperature", "°C", 1], voltage: ["Voltage", "V", 2]};
const WORDS = {NORMAL: "Normal", WARNING: "Warning", ANOMALY: "Anomaly", "SENSOR ERROR": "Sensor error",
  "NOT AVAILABLE": "Not available", "NEEDS BASELINE": "Needs baseline", PAUSED: "Paused", STOPPED: "Motor stopped"};
let span = 120, past = null;                     // seconds shown, and saved history when a day or week is chosen

// The browser preview replaces this object. The real app talks to Flask.
const request = async (path, body) => {
  const reply = await fetch("/api/" + path, body ? {method: "POST",
    headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)} : {signal: AbortSignal.timeout(4000)});
  if (reply.status === 401) location.href = "/login";
  const data = await reply.json();
  if (!reply.ok) throw Object.assign(new Error(data.error || "The request failed."), {refused: true});
  return data;
};
const api = window.previewApi || {request};

let setup, trend = [], session = null, state = null, hover = null, lastMachine = "NORMAL", audio = null;

const conditionName = name => {
  const [kind, size] = name.split("_");
  const words = {Normal: "Normal", BPFI: "Inner-race bearing fault", BPFO: "Outer-race bearing fault",
    Misalign: "Shaft misalignment", Unbalance: "Rotor imbalance"}[kind];
  return size ? `${words} (${kind} ${size})` : words;
};
const capital = text => text[0].toUpperCase() + text.slice(1);
const featureName = name => {
  if (name.startsWith("mel_")) return `sound band ${Number(name.slice(4)) + 1} of 64`;
  const parts = name.match(/^(v\d_g|current_A)_(.*)$/);
  if (!parts) return name;                       // prototype features already have plain names
  const [, sensor, rest] = parts;
  const words = {rms: "RMS", std: "variation", peak_ac: "peak", crest: "crest factor", kurtosis: "kurtosis"};
  const band = rest.match(/^power_(\d+)_(\d+)$/);
  return (sensor[0] === "v" ? `accelerometer ${sensor[1]} ` : "current ") +
    (band ? `power at ${band[1]} to ${band[2]} Hz` : words[rest] || rest);
};
const clock = seconds => `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
const fill = (select, items, name) => select.replaceChildren(...items.map(item => new Option(name(item), item)));
const make = (tag, text, name) => {
  const node = document.createElement(tag);
  node.textContent = text ?? "";
  if (name) node.className = name;
  return node;
};

// Where each sensor sits on the drawing: [lead start x, y, sensor x, y].
const PLACES = {sound: [100, 0, 100, 66], temperature: [300, 0, 300, 101], vibration: [500, 0, 408, 110],
  voltage: [150, 300, 110, 222], current: [450, 300, 249, 266]};
const node = (name, attributes, parent) => {
  const made = document.createElementNS("http://www.w3.org/2000/svg", name);
  for (const [key, value] of Object.entries(attributes)) made.setAttribute(key, value);
  return parent.appendChild(made);
};
const tags = Object.fromEntries(Object.entries(PLACES).map(([id, [x1, y1, x2, y2]]) => {
  const tag = make("div", "", "tag"), value = make("p"), lamp = make("span", "", "lamp");
  tag.append(make("h3", SENSORS[id][0]), value, lamp);
  $(y1 ? "tagsBottom" : "tagsTop").append(tag);
  node("line", {x1, y1, x2, y2}, $("leads"));
  return [id, {value, lamp, dot: node("circle", {cx: x2, cy: y2, r: 10}, $("leads"))}];
}));

const strips = Object.entries(SENSORS).map(([id, [name]]) => {
  const row = make("div", "", "strip"), title = make("h3", name);
  const scoring = make("div"), score = make("div", "", "value"), when = make("div", "score", "small");
  scoring.append(score, when);
  const chart = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  chart.setAttribute("role", "img");
  chart.setAttribute("aria-label", `${name} score over time`);
  const why = make("p", "", "why");
  row.append(title, scoring, chart, why);
  $("strips").append(row);
  chart.addEventListener("pointermove", event => {
    const box = chart.getBoundingClientRect();
    hover = Math.round((past ? past.now : trend.at(-1)?.second || 0) - span + (event.clientX - box.left) / box.width * span);
    draw();
  });
  chart.addEventListener("pointerleave", () => { hover = null; draw(); });
  return {id, score, when, chart, why};
});

function draw() {
  const rows = past ? past.rows : trend, step = past ? past.step : 1;
  const end = past ? past.now : trend.at(-1)?.second || 0;
  for (const {id, chart, score, when} of strips) {
    const width = chart.clientWidth || 600, height = 84;
    const x = second => (second - end + span) / span * (width - 4);
    const y = ratio => 6 + (2 - Math.log10(Math.min(100, Math.max(.1, ratio)))) / 3 * (height - 12);
    let line = "", over = "", open = false, previous = null, before = 0;
    for (const row of rows) {
      const ratio = row.scores[id];
      if (ratio == null || row.second < end - span) { open = false; previous = null; continue; }
      if (row.second - before > 2.5 * step) { open = false; previous = null; }   // the monitor was off
      before = row.second;
      const point = `${x(row.second).toFixed(1)} ${y(ratio).toFixed(1)}`;
      line += (open ? "L" : "M") + point;
      if (ratio > 1) over += `M${previous || point}L${point}`;
      open = true; previous = point;
    }
    const limit = y(1);
    chart.setAttribute("viewBox", `0 0 ${width} ${height}`);
    // Only numbers are placed in this markup.
    chart.innerHTML = `<rect width="${width}" height="${height}" fill="var(--field)"/>
      <line x2="${width}" y1="${limit}" y2="${limit}" stroke="var(--soft)" stroke-dasharray="5 4"/>
      <path d="${line}" fill="none" stroke="var(--ink)" stroke-width="2" stroke-linejoin="round"/>
      <path d="${over}" fill="none" stroke="var(--ANOMALY)" stroke-width="3" stroke-linecap="round"/>` +
      (hover === null ? "" : `<line x1="${x(hover)}" x2="${x(hover)}" y2="${height}" stroke="var(--soft)"/>`);
    const picked = hover === null ? trend.at(-1) : rows.find(row => Math.abs(row.second - hover) <= step / 2);
    const ratio = picked?.scores[id];
    score.textContent = ratio == null ? "–" : ratio >= 100 ? Math.round(ratio).toLocaleString("en") : ratio.toFixed(2);
    when.textContent = hover === null ? "score" : past ? `highest, ${new Date(hover * 1000).toLocaleString([], {weekday: "short", hour: "2-digit", minute: "2-digit"})}`
      : `score ${Math.max(0, end - hover)} s ago`;
  }
}

function drawSignals() {
  const {sound, vibration} = state.signals, svg = $("spectrum"), width = svg.clientWidth || 500, height = 230;
  const left = 8, bottom = 26;
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.replaceChildren();
  const text = (x, y, words, anchor = "middle") => { node("text", {x, y, "text-anchor": anchor}, svg).textContent = words; };
  if (!sound) text(width / 2, 100, state.source.mode === "replay" ? "No sound recording for this condition" : "No microphone signal");
  else {
    const all = [...sound.now, ...(sound.healthy || [])], low = Math.min(...all) - .5, high = Math.max(...all) + .5;
    const step = (width - 2 * left) / 64, y = v => 6 + (high - v) / (high - low) * (height - bottom - 6);
    sound.now.forEach((v, i) => node("rect", {x: left + i * step + 1, y: y(v), width: Math.max(1, step - 2),
      height: height - bottom - y(v), fill: "#257de0", rx: 1}, svg));
    if (sound.healthy) node("path", {d: sound.healthy.map((v, i) => `${i ? "L" : "M"}${left + (i + .5) * step} ${y(v)}`).join(""),
      fill: "none", stroke: "var(--mark)", "stroke-width": 3, "stroke-linejoin": "round"}, svg);
    for (const khz of [.25, .5, 1, 2, 4, 8]) {        // Mel bands are not evenly spaced in Hz
      const place = Math.log1p(khz * 1000 / 700) / Math.log1p(8000 / 700) * 65 - .5;
      text(Math.min(width - 4, left + place * step), height - 7, khz < 1 ? `${khz * 1000} Hz` : `${khz} kHz`, khz === 8 ? "end" : "middle");
    }
  }
  if (!vibration) { $("bands").replaceChildren(make("p", "No vibration signal", "small")); return; }
  // Power varies by a factor of thousands, so the bars use a logarithmic scale.
  const values = [...Object.values(vibration.now), ...Object.values(vibration.healthy || {})].filter(v => v > 0);
  if (!values.length) { $("bands").replaceChildren(make("p", "No measurable vibration power", "small")); return; }
  const top = Math.log10(Math.max(...values)), floor = Math.log10(Math.min(...values)) - .5;
  const size = v => `${Math.max(1, (Math.log10(Math.max(v, 1e-12)) - floor) / (top - floor) * 100)}%`;
  const ordered = Object.entries(vibration.now).sort(([a],[b]) => parseFloat(a)-parseFloat(b));
  $("bands").replaceChildren(...ordered.map(([band, value]) => {
    const row = make("div", "", "band"), bars = make("div"), now = make("i"), healthy = vibration.healthy?.[band];
    now.style.width = size(value);
    bars.append(now);
    if (healthy) { const mark = make("i"); mark.style.width = size(healthy); bars.append(mark); }
    const ratio = value / healthy;
    row.append(make("span", band), bars, make("b", !healthy ? "" : ratio >= 10 ? `${Math.round(ratio).toLocaleString("en")} times` : `${ratio.toFixed(1)} times`));
    return row;
  }), make("p", "Logarithmic bars. The number compares power now with the healthy average.", "small"));
}

function machineName() {
  const {mode, load, condition, fault} = state.source;
  if (mode === "replay") return `KAIST test motor, ${load} Nm: ${conditionName(condition)}`;
  return mode === "simulation" ? `Simulated motor: ${fault === "normal" ? "no fault" : fault}` : "Your motor";
}

function statusSentence() {
  if (state.calibration) return `Recording the healthy baseline: ${state.calibration.ticks} of ${state.calibration.seconds} seconds. Keep the motor running normally.`;
  if (state.machine === "STOPPED") return "The motor is off or just starting. Temperature and voltage are still watched.";
  if (state.machine === "NEEDS BASELINE") return "Run the motor normally, then press Calibrate healthy baseline.";
  if (state.machine === "NORMAL") return "All available sensors are within their limits.";
  const names = state.causes.map(id => SENSORS[id][0].toLowerCase());
  const intro = names.length ? `Caused by ${names.join(" and ")}. ` : "";
  return intro + state.advice.join(" ");
}

function show() {
  $("status").dataset.state = state.machine;
  $("statusWord").textContent = WORDS[state.machine];
  $("statusText").textContent = statusSentence();
  $("runtime").textContent = clock(state.running_seconds);
  $("warnings").textContent = state.counters.WARNING;
  $("anomalies").textContent = state.counters.ANOMALY;
  $("modeBadge").textContent = {replay: "Replay: not live hardware", simulation: "Simulation: not live hardware",
    hardware: "Live sensors"}[state.source.mode];
  $("machineName").textContent = machineName();
  $("motor").setAttribute("class", state.sensors.vibration.state === "ANOMALY" ? "shaking" : "");
  for (const {id, why} of strips) {
    const sensor = state.sensors[id], {value, lamp, dot} = tags[id];
    lamp.textContent = WORDS[sensor.state];
    lamp.dataset.state = dot.dataset.state = sensor.state;
    if (sensor.value !== null) value.replaceChildren(sensor.value.toFixed(SENSORS[id][2]), make("small", " " + SENSORS[id][1]));
    else value.replaceChildren(sensor.score === null ? "–" : sensor.score >= 100 ? Math.round(sensor.score).toLocaleString("en") : sensor.score.toFixed(2),
      make("small", sensor.score === null ? "" : " score"));
    why.textContent = sensor.problem ? sensor.problem : sensor.score > 1 && sensor.reasons.length
      ? "Largest differences: " + sensor.reasons.map(r => `${featureName(r.feature)} ${Math.round(r.share * 100)}%`).join(", ")
      : "";
  }
  $("events").replaceChildren(...(state.events.length ? state.events.map(event => {
    const item = make("li"), body = make("div");
    body.append(make("strong", (WORDS[event.level] || "Note") + ". "), event.text);
    item.append(make("time", event.time), body);
    return item;
  }) : [make("li", "No events yet.")]));
  if (!state.events.length) $("events").firstChild.style.display = "block";
  $("calibrate").disabled = Boolean(state.calibration || state.trial);
  $("trial").textContent = state.trial ? `Stop test (${clock(state.trial.planned_seconds - state.trial.seconds)} left)` : "Start test";
  if (state.source.mode === "replay" && past) { $("range").value = "0"; span = 120; past = null; }
  $("rangeLabel").hidden = Boolean(window.previewApi) || state.source.mode === "replay";
  $("system").textContent = state.memory_MB === undefined ? "" :
    `Processing ${state.processing_ms.toFixed(1)} ms each second. Program memory ${state.memory_MB.toFixed(0)} MB.` +
    (state.source.mode === "hardware" ? ` Lost or rejected sensor reads: ${state.dropped}.` : "") +
    (state.fallbacks?.length ? ` Outside INT8 range: ${state.fallbacks.join(", ")}. Using ${state.source.mode === "replay" ? "float32" : "the calibrated baseline"}.` : "");
  describeJudging();
  if (state.machine !== lastMachine && ["WARNING", "ANOMALY"].includes(state.machine)) beep();
  lastMachine = state.machine;
}

function beep() {
  if (!$("beep").checked || !audio) return;
  const tone = audio.createOscillator(), volume = audio.createGain();
  tone.frequency.value = state.machine === "ANOMALY" ? 880 : 520;
  volume.gain.value = .15;
  tone.connect(volume).connect(audio.destination);
  tone.start();
  tone.stop(audio.currentTime + .5);
}

async function refresh() {
  try {
    const latest = await api.request("state");
    if (!latest.sensors) {
      $("status").dataset.state = "OFFLINE";
      $("statusWord").textContent = "Waiting";
      $("modeBadge").textContent = "Waiting for a reading";
      $("statusText").textContent = latest.events?.[0]?.text || "Waiting for the first sensor readings.";
      for (const {lamp, dot, value} of Object.values(tags)) {
        lamp.textContent = "Waiting"; lamp.dataset.state = dot.dataset.state = ""; value.textContent = "–";
      }
      return;
    }
    state = latest;
    if (state.session !== session || state.second > (trend.at(-1)?.second || 0) + 1) {
      session = state.session;
      trend = await api.request("trend");
    } else if (state.second !== trend.at(-1)?.second) {
      trend.push({second: state.second,
        scores: Object.fromEntries(Object.entries(state.sensors).map(([id, s]) => [id, s.score]))});
      trend = trend.slice(-300);
    }
    show();
    draw();
    drawSignals();
  } catch (error) {
    // Never leave an old "Normal" on screen when the monitor has stopped.
    $("status").dataset.state = "OFFLINE";
    $("statusWord").textContent = "No data";
    $("statusText").textContent = "No readings are arriving. Check that the dashboard program is running.";
    $("modeBadge").textContent = "Disconnected";
    for (const {lamp, dot} of Object.values(tags)) { lamp.textContent = "No data"; lamp.dataset.state = dot.dataset.state = ""; }
  }
}

const mode = () => document.querySelector("[name=mode]:checked").value;
function layoutControls() {
  document.querySelectorAll("#controls .replay, #controls .simulation, #controls .hardware")
    .forEach(node => { node.hidden = !node.classList.contains(mode()) || (window.previewApi && node.classList.contains("calibration")); });
  $("sourceNote").textContent = {replay: "These are real recordings of an industrial test motor, played side by side. They were not all recorded at the same moment. Voltage is always simulated, and sound exists only for five recordings at 0 Nm.",
    simulation: "Software generates raw sensor signals and sends them through the same steps as the real sensors. They are not measurements.",
    hardware: "Calibrate again after moving a sensor or changing the motor, speed or load. " +
      (setup.limits.limits_reviewed ? "Using configured alert limits." : "Demo limits active. Review voltage and temperature settings for this motor before relying on alerts.")}[mode()] +
    (setup.options.live_available ? "" : " Live sensors can be chosen only on the Raspberry Pi.");
}
function fillConditions() {
  const kept = $("condition").value;
  const names = setup.options.recordings[$("load").value];
  fill($("condition"), names, conditionName);
  $("condition").value = names.includes(kept) ? kept : "Normal";
}
async function send(path, body) {
  try {
    await api.request(path, body);
    await refresh();
  } catch (error) { $("sourceNote").textContent = error.refused ? error.message : "The monitor is not answering."; }
}
function applySource() {
  layoutControls();
  return send("source", mode() === "replay"
    ? {mode: "replay", load: $("load").value, condition: $("condition").value, voltage: $("voltage").value}
    : mode() === "simulation" ? {mode: "simulation", fault: $("fault").value} : {mode: "hardware"});
}

let described = "";
function describeJudging() {
  const key = state.source.mode + JSON.stringify(state.engines);
  if (key === described) return;                 // redraw only when something changed
  described = key;
  const {models, limits} = setup, t = limits.temperature_limits_C, v = limits.voltage_tolerance_percent;
  const network = id => {
    const engine = state.engines[id];
    if (state.source.mode !== "replay") return {undefined: "Waiting for a healthy baseline.",
      "healthy baseline": "Distance from this motor's own healthy readings.",
      "int8 autoencoder": "INT8 autoencoder trained on this motor's own healthy readings."}[engine];
    const m = models[id];
    return `Autoencoder ${m.layers.join("-")}, ${m.parameters.toLocaleString("en")} parameters, ${engine.toUpperCase()}.` +
      (engine === "int8" && limits.int8_range_fallback ? " Uses float32 outside the INT8 range." : "") +
      (id === "current" ? " Also checks the healthy reference at the selected load. The larger score determines the alert." : "");
  };
  const rows = [["Sound", network("sound")], ["Vibration", network("vibration")], ["Current", network("current")],
    ["Temperature", `Fixed limits: warning above ${t.warning} °C, anomaly above ${t.anomaly} °C. Replace these with your motor's rated limits.`],
    ["Voltage", `Fixed limits around ${limits.nominal_voltage_V} V: warning at ±${v.warning}%, anomaly at ±${v.anomaly}%, plus a ripple limit of ${limits.voltage_ripple_limit_V} V.`],
    ["When the state changes", `${limits.confirm_windows} of the last ${limits.confirm_out_of} seconds must be over the limit. ${limits.clear_windows} quiet seconds clear it, and until then the highest level reached stays on. A score above ${limits.anomaly_ratio} counts as an anomaly.`]];
  const learned = Object.values(state.engines), replay = state.source.mode === "replay";
  const judge = !learned.length ? "Waiting for a healthy baseline"
    : learned.some(e => e.startsWith("int8")) ? "INT8 autoencoder" : learned.includes("float32") ? "Float32 autoencoder" : "Healthy baseline";
  const steps = [["Read five sensors", replay ? "One second of recorded data for each sensor." : "Sound at 16,000 and vibration at 800 readings a second."],
    ["Extract features", `${replay ? "64 sound, 36 vibration and 9 current" : "64 sound, 18 vibration and 2 current"} features. Temperature and voltage are used directly.`],
    [judge, judge.endsWith("autoencoder") ? "Rebuilds the healthy pattern. A large error means something changed." : "Measures the distance from this motor's healthy readings."],
    ["Confirm and alert", `${limits.confirm_windows} of ${limits.confirm_out_of} seconds over the limit change the status. No cloud is used.`]];
  $("steps").replaceChildren(...steps.map(([name, text]) => {
    const item = make("li");
    item.append(make("strong", name), text);
    return item;
  }));
  $("models").replaceChildren(...rows.map(([name, text]) => {
    const row = make("div");
    row.append(make("dt", name), make("dd", text));
    return row;
  }));
}

async function loadPast() {
  const hours = Number($("range").value);
  if (!hours) { span = 120; past = null; }
  else {
    try { past = await api.request(`past?hours=${hours}`); span = hours * 3600; }
    catch (error) { if (error.refused) { $("range").value = "0"; span = 120; past = null; } }
  }
  draw();
}

async function start() {
  try { setup = await api.request("setup"); } catch { await refresh(); setTimeout(start, 2000); return; }
  fill($("load"), Object.keys(setup.options.recordings), load => `${load} Nm`);
  fill($("voltage"), setup.options.voltages, capital);
  fill($("fault"), setup.options.simulated_faults, name => name === "normal" ? "None" : capital(name));
  const source = (await api.request("state")).source;
  document.querySelector(`[name=mode][value=${source.mode}]`).checked = true;
  if (source.load) $("load").value = source.load;
  fillConditions();
  if (source.condition) $("condition").value = source.condition;
  if (source.voltage) $("voltage").value = source.voltage;
  if (source.fault) $("fault").value = source.fault;
  fill($("length"), setup.limits.calibration_choices_seconds, seconds => seconds < 60 ? `${seconds} seconds` : `${seconds / 60} min`);
  fill($("trialLabel"), setup.options.trial_labels, capital);
  fill($("trialLength"), setup.options.trial_lengths, s => s < 60 ? `${s} seconds` : s < 3600 ? `${s / 60} min` : `${s / 3600} h`);
  $("logout").hidden = !setup.login;
  $("live").disabled = !setup.options.live_available;
  layoutControls();
  $("controls").addEventListener("submit", event => event.preventDefault());
  $("load").addEventListener("change", () => { fillConditions(); applySource(); });
  for (const id of ["condition", "voltage", "fault", "modes"]) $(id).addEventListener("change", applySource);
  $("calibrate").addEventListener("click", () => {
    const abnormal = ["WARNING", "ANOMALY"].includes(state.machine);
    if (abnormal && !confirm("The machine is not normal now. Calibrating teaches the system that this is healthy. Have you checked the machine?")) return;
    send("calibrate", {seconds: Number($("length").value), confirmed: abnormal});
  });
  $("trial").addEventListener("click", () => send("trial", state.trial ? {stop: true}
    : {label: $("trialLabel").value, seconds: Number($("trialLength").value)}));
  $("range").addEventListener("change", loadPast);
  setInterval(() => { if (past) loadPast(); }, 60000);
  $("logout").addEventListener("click", async () => { await api.request("logout", {}); location.href = "/login"; });
  $("silence").addEventListener("click", () => send("silence", {}));
  $("beep").addEventListener("change", () => { audio = audio || new AudioContext(); audio.resume(); });
  addEventListener("resize", () => { draw(); if (state?.signals) drawSignals(); });
  await refresh();
  setInterval(refresh, 1000);
}
start();
}
