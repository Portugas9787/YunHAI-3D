// Production showPose DOM replay. Does not run localization or launch a browser.
// Usage: node results/stability_20261208/analyze_ui.cjs [run_name ...]
// With no names, processes all completed direct child run directories.
'use strict';
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const crypto = require('node:crypto');
const assert = require('node:assert/strict');
const output = path.resolve(process.env.NAV_REPLAY_DIR || 'results/channel_navigation_20261208');
const root = path.resolve(__dirname, '..');
const htmlPath = process.env.NAV_REPLAY_HTML ? path.resolve(process.env.NAV_REPLAY_HTML) : path.join(root, 'app/index.html');
const htmlBytes = fs.readFileSync(htmlPath);
const sha = bytes => crypto.createHash('sha256').update(bytes).digest('hex');
const htmlHash = sha(htmlBytes);
const scriptMatch = htmlBytes.toString('utf8').match(/<script>([\s\S]*?)<\/script>/);
assert.ok(scriptMatch, 'Expected one inline production script');
assert.match(scriptMatch[1], /init\(\);\s*loadVideos\(\);\s*$/);
const productionScript = scriptMatch[1].replace(/init\(\);\s*loadVideos\(\);\s*$/, '');
const artifact = (filename, bytes) => ({path: filename, sha256: sha(bytes), bytes: bytes.length});

function replay(map, events) {
  let now = 0;
  const dom = new Map();
  const context = new Proxy({}, {
    get: (obj, key) => obj[key] || (() => {}),
    set: (obj, key, value) => (obj[key] = value, true),
  });
  function element(id) {
    if (!dom.has(id)) dom.set(id, {
      dataset: {}, style: {}, hidden: false, textContent: '', width: 680, height: 535,
      getContext: () => context, removeAttribute() {}, addEventListener() {},
      dispatchEvent() {}, replaceChildren() {},
    });
    return dom.get(id);
  }
  const sandbox = {
    document: {querySelector: element, createElement: () => element('trace'), body: {dataset: {}}},
    Image: class {}, Path2D: class {moveTo() {} lineTo() {} addPath() {}},
    location: {search: ''}, URLSearchParams, window: {addEventListener() {}},
    setInterval() {}, requestAnimationFrame: callback => callback(),
    performance: {now: () => now}, metadata: structuredClone(map),
  };
  vm.createContext(sandbox);
  vm.runInContext(productionScript, sandbox);
  vm.runInContext('meta=metadata;layer.width=layer.height=meta.size;view={x:0,y:0,s:1};loadNetwork(meta.route_graph);resetTrail();', sandbox);
  const counts = {
    received_pose_events: events.length, arrow_visible_events: 0,
    visible_events_by_display_mode: {confirmed: 0, continued: 0, held: 0, unavailable: 0, legacy: 0},
    text_changes: 0, angle_text_changes: 0, arrow_visual_changes: 0,
    arrow_visibility_changes: 0, arrow_show_transitions: 0, arrow_hide_transitions: 0,
    held_events: 0, held_visible_events: 0, held_label_present_events: 0,
    held_visible_label_missing_events: 0, held_route_missing_events: 0,
    arrow_without_position_events: 0, fabricated_position_events: 0,
    arrows_without_explicit_display_support: 0, raw_guide_mismatch_events: 0,
    route_confirmation_placeholder_events: 0,
  };
  const trace = [];
  let previous = null;
  const gaps = [];
  for (const row of events) {
    assert.equal(typeof row.probe_receipt?.elapsed_s, 'number', 'Missing receipt clock');
    now = row.probe_receipt.elapsed_s * 1000;
    assert.ok(Number.isFinite(now));
    if (previous) {
      assert.ok(now >= previous.receipt_elapsed_s * 1000, 'Receipt clock is not monotonic');
      const gap = row.probe_receipt.elapsed_s - previous.receipt_elapsed_s;
      if (gap > .45) gaps.push({previous_frame: previous.frame, next_frame: row.frame, gap_s: gap});
    }
    sandbox.input = row;
    const item = vm.runInContext(`showPose(input);({
      frame:input.frame, source_time_s:input.time, receipt_elapsed_s:input.probe_receipt.elapsed_s,
      valid_position:Boolean(Number(input.valid)), pose_present:pose!==null,
      arrow_visible:!$('#actionArrow').hidden, text:$('#turn').textContent,
      angle_text:$('#initialAngle').textContent, angle:$('#actionArrow').dataset.angle??null,
      symbol:$('#actionArrow').dataset.symbol??null,
      display_mode:$('#guidance').dataset.displayMode??'legacy',
      raw_state:input.guide?.state??null, rendered_state:guide?.state??null,
      rendered_instruction:guide?.instruction??null, rendered_kind:guide?.guidance_kind??null, route_visible:!!mapPath,
      route_status:$('#routeStatus').textContent, plan_legend:$('#planLegend').textContent,
      display_age_s:input.navigation_display?.age_s??null,
      raw_preserved:JSON.stringify(rawGuide)===JSON.stringify(input.guide)
    })`, sandbox);
    if (!item.raw_preserved) counts.raw_guide_mismatch_events++;
    if (!item.valid_position && item.pose_present) counts.fabricated_position_events++;
    if (item.text.includes('确认路线')) counts.route_confirmation_placeholder_events++;
    item.held_label_present = item.route_status === '沿用上一条导航' && item.plan_legend === '导航路线（沿用）';
    if (item.display_mode === 'held') {
      counts.held_events++;
      if (item.held_label_present) counts.held_label_present_events++;
      if (!item.route_visible) counts.held_route_missing_events++;
      if (item.arrow_visible) {
        counts.held_visible_events++;
        if (!item.held_label_present) counts.held_visible_label_missing_events++;
      }
    }
    if (item.arrow_visible) {
      counts.arrow_visible_events++;
      counts.visible_events_by_display_mode[item.display_mode] = (counts.visible_events_by_display_mode[item.display_mode] || 0) + 1;
      if (!item.valid_position) counts.arrow_without_position_events++;
      if (!['confirmed', 'continued', 'held'].includes(row.navigation_display?.mode) || row.navigation_display?.guide?.state !== 'guiding') {
        counts.arrows_without_explicit_display_support++;
      }
    }
    item.arrow_visual = item.arrow_visible ? JSON.stringify([item.symbol, item.angle]) : 'hidden';
    if (previous) {
      if (previous.text !== item.text) counts.text_changes++;
      if (previous.angle_text !== item.angle_text) counts.angle_text_changes++;
      if (previous.arrow_visual !== item.arrow_visual) counts.arrow_visual_changes++;
      if (previous.arrow_visible !== item.arrow_visible) {
        counts.arrow_visibility_changes++;
        if (item.arrow_visible) counts.arrow_show_transitions++;
        else counts.arrow_hide_transitions++;
      }
    }
    trace.push(item);
    previous = item;
  }
  const duration = trace.length > 1 ? trace.at(-1).receipt_elapsed_s - trace[0].receipt_elapsed_s : 0;
  const rates = Object.fromEntries(['text_changes', 'angle_text_changes', 'arrow_visual_changes', 'arrow_visibility_changes'].map(key => [key + '_per_receipt_minute', duration ? counts[key] * 60 / duration : null]));
  return {counts, trace, rates, receipt_pose_span_s: duration, receipt_gaps_above_450ms: gaps};
}

function analyze(runName) {
  assert.ok(!runName.includes('/') && !runName.includes('\\') && runName !== '.' && runName !== '..', 'Use direct child run names');
  const runPath = path.join(output, runName);
  const inputPaths = {map: path.join(runPath, 'map.json'), events: path.join(runPath, 'received_events.jsonl'), summary: path.join(runPath, 'summary.json')};
  if (!Object.values(inputPaths).every(filename => fs.existsSync(filename))) return {skipped: 'Missing map, events or completed summary'};
  const bytes = Object.fromEntries(Object.entries(inputPaths).map(([key, filename]) => [key, fs.readFileSync(filename)]));
  const summary = JSON.parse(bytes.summary);
  const rows = bytes.events.toString('utf8').trim().split(/\r?\n/).filter(Boolean).map(JSON.parse);
  if (summary.status !== 'ok' || !rows.some(row => row.event === 'eof')) return {skipped: 'Run has not completed successfully'};
  const events = rows.filter(row => row.event === 'pose');
  assert.ok(events.length, 'Completed run has no pose events');
  const inputSnapshot = JSON.stringify(events);
  const result = replay(JSON.parse(bytes.map), events);
  assert.equal(JSON.stringify(events), inputSnapshot, 'Production replay mutated input events');
  const hashes = Object.fromEntries(Object.entries(inputPaths).map(([key, filename]) => [key, artifact(filename, bytes[key])]));
  for (const [key, filename] of Object.entries(inputPaths)) assert.equal(sha(fs.readFileSync(filename)), hashes[key].sha256, 'Input changed during analysis');
  assert.equal(sha(fs.readFileSync(htmlPath)), htmlHash, 'Production HTML changed during analysis');
  const report = {
    schema: 'production_showPose_receipt_clock_replay_v1', run: runName, source: summary.source,
    scope: 'Offline replay of actual production showPose/showGuide/renderGuide on every received pose event, using probe_receipt.elapsed_s for performance.now. DOM and canvas calls are stubbed; no browser or localization process is run.',
    clock_scope: 'Counts are DOM snapshots after received events. Changes compare consecutive received-event snapshots; initial waiting state and EOF clearing are excluded. Native video synchronization, requestAnimationFrame scheduling and the 125ms stale timer are not simulated. Gaps over 450ms are reported separately.',
    interpretation: 'Visible events by display mode count an arrow present while the current navigation_display has that mode. The 250ms production refresh may retain a prior cue. Counts are not input-frame coverage, localization accuracy, navigation success, browser FPS, or measured wall-clock visible duration.',
    held_label_rule: 'Both routeStatus=沿用上一条导航 and planLegend=导航路线（沿用） must exist in DOM for a held label to count; pixels/layout are not measured.',
    artifacts: {html: artifact(htmlPath, htmlBytes), ...hashes},
    counts: result.counts, rates: result.rates, receipt_pose_span_s: result.receipt_pose_span_s,
    receipt_gaps_above_450ms: result.receipt_gaps_above_450ms,
  };
  fs.writeFileSync(path.join(runPath, 'ui_summary.json'), JSON.stringify(report, null, 2) + '\n');
  fs.writeFileSync(path.join(runPath, 'ui_trace.jsonl'), result.trace.map(row => JSON.stringify(row)).join('\n') + '\n');
  return report;
}

const runNames = process.argv.length > 2 ? process.argv.slice(2) : fs.readdirSync(output, {withFileTypes: true}).filter(entry => entry.isDirectory()).map(entry => entry.name).sort();
const results = {};
for (const name of runNames) results[name] = analyze(name);
const aggregate = {
  generated_utc: new Date().toISOString(), html: artifact(htmlPath, htmlBytes),
  scope: 'Production UI functions offline DOM replay; not browser FPS or localization accuracy. See each run ui_summary.json for exact receipt-clock and timer limitations.',
  runs: results,
};
fs.writeFileSync(path.join(output, 'ui_comparison.json'), JSON.stringify(aggregate, null, 2) + '\n');
const csvHeader = ['run', 'source', 'received_events', 'arrow_visible_events', 'confirmed', 'continued', 'held', 'text_changes', 'angle_text_changes', 'arrow_visual_changes', 'visibility_changes', 'shows', 'hides', 'held_label_missing', 'fabricated_positions', 'gaps_over_450ms'];
const csvRows = [csvHeader.join(',')];
for (const [name, report] of Object.entries(results)) {
  if (report.skipped) { console.log(name + ': skipped - ' + report.skipped); continue; }
  const c = report.counts, m = c.visible_events_by_display_mode;
  csvRows.push([name, report.source, c.received_pose_events, c.arrow_visible_events, m.confirmed, m.continued, m.held, c.text_changes, c.angle_text_changes, c.arrow_visual_changes, c.arrow_visibility_changes, c.arrow_show_transitions, c.arrow_hide_transitions, c.held_visible_label_missing_events, c.fabricated_position_events, report.receipt_gaps_above_450ms.length].join(','));
  console.log(JSON.stringify({run: name, poses: c.received_pose_events, visible: c.arrow_visible_events, modes: m, text_changes: c.text_changes, visibility_changes: c.arrow_visibility_changes, held_label_missing: c.held_visible_label_missing_events, fabricated_positions: c.fabricated_position_events, gaps_over_450ms: report.receipt_gaps_above_450ms.length}));
}
fs.writeFileSync(path.join(output, 'ui_comparison.csv'), csvRows.join('\n') + '\n');
