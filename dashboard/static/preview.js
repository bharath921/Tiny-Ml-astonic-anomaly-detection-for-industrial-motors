// Stands in for the Flask server in the one-file browser preview. See build_preview.py.
function createPreview(data) {
  const limits = data.setup.limits, names = ["sound", "vibration", "current", "temperature", "voltage"];
  const advice = {sound: "Listen for knocking or rubbing, and check the bearings.",
    vibration: "Check the mounting, balance, alignment and bearings.",
    current: "Check the mechanical load and the motor supply wiring.",
    temperature: "Check ventilation and load. Let the motor cool if it is hot.",
    voltage: "Check the power supply and its connections."};
  const other = {STOPPED: "The motor is off or just starting, so sound, vibration and current are not judged."};
  let source, second, running, counters, sensors, rows, events, machine, last, session = 0;
  const fresh = () => ({recent: [], quiet: 0, state: "NORMAL"});
  const note = (level, text) => events.unshift({level, text, time: new Date().toTimeString().slice(0, 8)});

  function update(sensor, ratio) {
    sensor.recent = [...sensor.recent, ratio].slice(-limits.confirm_out_of);
    sensor.quiet = ratio <= 1 ? sensor.quiet + 1 : 0;
    const count = limit => sensor.recent.filter(r => r > limit).length;
    if (count(limits.anomaly_ratio) >= limits.confirm_windows) sensor.state = "ANOMALY";
    else if (count(1) >= limits.confirm_windows && sensor.state === "NORMAL") sensor.state = "WARNING";
    else if (sensor.quiet >= limits.clear_windows) sensor.state = "NORMAL";
    return sensor.state;
  }
  function read(name) {
    if (source.mode === "simulation") return data.simulated[source.fault][second % 60][name];
    const stream = data.streams[name === "voltage" ? `voltage|${source.voltage}` : `${name}|${source.load}|${source.condition}`];
    return stream ? stream[second % stream.length] : "NOT AVAILABLE";
  }
  function tick() {
    const shown = {}, scores = {};
    for (const name of names) {
      const reading = read(name);
      const [value, score, reasons] = typeof reading === "string" ? [null, null, []] : reading;
      if (typeof score !== "number") {
        sensors[name] = fresh();
        shown[name] = {state: score || reading, value, score: null, reasons: [],
          problem: reading === "SENSOR ERROR" ? "Unplugged in the simulation" : null};
      } else {
        shown[name] = {state: update(sensors[name], score), value, score,
          reasons: reasons.map(([feature, share]) => ({feature, share}))};
      }
      scores[name] = shown[name].score;
    }
    const having = (...states) => names.filter(name => states.includes(shown[name].state));
    const causes = having("WARNING", "ANOMALY"), lost = having("SENSOR ERROR");
    const now = ["ANOMALY", "WARNING", "SENSOR ERROR"].find(level => having(level).length)
      || (having("PAUSED").length ? "STOPPED" : having("NORMAL").length ? "NORMAL" : "SENSOR ERROR");
    if (now !== machine) {
      const detail = (causes.length ? causes : lost).join(", ");
      note(now, detail ? `Cause: ${detail}.` : other[now] || "All available sensors are back to normal.");
      if (now in counters) counters[now]++;
      machine = now;
    }
    second++;
    if (now !== "STOPPED") running++;
    rows = [...rows, {second, scores}].slice(-300);
    const signals = {};
    for (const name of ["sound", "vibration"]) {
      const stream = data.signals[`${name}|${source.load}|${source.condition}`];
      const now = source.mode === "simulation" ? data.signals[source.fault][(second - 1) % 60][name]
        : stream && stream[(second - 1) % stream.length];
      if (now) signals[name] = {now, healthy: data.healthy[source.mode][name]};
    }
    last = {signals, second, running_seconds: running, machine, causes, sensors: shown, advice: [...causes.map(name => advice[name]),
      ...lost.map(name => `No reading from the ${name} sensor. Check its wiring.`)]};
  }
  function configure(choice) {
    const same = source?.mode === "simulation" && choice.mode === "simulation";
    source = choice;
    if (same) return;
    second = running = 0; counters = {WARNING: 0, ANOMALY: 0}; rows = []; events = []; machine = "NORMAL"; session++;
    sensors = Object.fromEntries(names.map(name => [name, fresh()]));
    tick();
  }
  const state = () => ({...last, source, counters: {...counters}, events: events.slice(0, 30), session,
    calibration: null, engines: data.engines[source.mode]});
  return {tick, state, async request(path, body) {
    if (path === "setup") return data.setup;
    if (path === "trend") return [...rows];
    if (path === "source") configure(body);
    return state();
  }};
}
if (typeof window !== "undefined") {
  window.previewApi = createPreview(PREVIEW);
  // Opens on a fault that only some sensors notice.
  window.previewApi.request("source", {mode: "replay", load: "2", condition: "Unbalance_1751mg", voltage: "normal"});
  for (let i = 0; i < 40; i++) window.previewApi.tick();
  setInterval(window.previewApi.tick, 1000);
}
if (typeof module !== "undefined") module.exports = createPreview;
