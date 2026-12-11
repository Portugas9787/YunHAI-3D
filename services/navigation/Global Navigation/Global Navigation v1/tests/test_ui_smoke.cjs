// Run with: node tests/test_ui_smoke.cjs (no browser or dependencies required).
// Checks route updates and rendering state; visual browser QA is still separate.
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const assert = require('node:assert/strict');

const filename = path.resolve(__dirname, '../app/index.html');
const html = fs.readFileSync(filename, 'utf8');
assert.doesNotMatch(html, /id="planLegend"|swatch route/);
const source = html.match(/<script>([\s\S]*?)<\/script>/)[1];
new vm.Script(source, {filename});

const calls = [];
function drawingContext(name) {
  return new Proxy({name}, {
    get(object, key) {
      if (key in object) return object[key];
      return (...args) => calls.push([name, key, object.strokeStyle, ...args, object.lineWidth]);
    },
    set(object, key, value) { object[key] = value; return true; },
  });
}
const elements = new Map();
function element(id) {
  if (!elements.has(id)) elements.set(id, {
    id, width: 680, height: 535, dataset: {}, style: {}, hidden: false,
    textContent: '', getContext: () => drawingContext(id), removeAttribute() {},
    addEventListener() {}, removeEventListener() {}, dispatchEvent() {}, replaceChildren() {},
  });
  return elements.get(id);
}
class TestPath {
  constructor() { this.parts = []; }
  moveTo(...point) { this.parts.push(['move', ...point]); }
  lineTo(...point) { this.parts.push(['line', ...point]); }
  addPath(other) { this.parts.push(...other.parts); }
}
let clockMs=100;
const intervalCallbacks=[];
const timeouts=new Map();
let timerId=0;
const sandbox = {
  document: {querySelector: element, createElement: () => element('trace'), body: {dataset: {}}},
  Image: class {}, Path2D: TestPath, location: {search: ''}, URLSearchParams,
  CustomEvent: class { constructor(type,options){this.type=type;this.detail=options.detail;} },
  window: {addEventListener() {}}, setInterval(callback) { intervalCallbacks.push(callback); },
  setTimeout(callback, delay) { const id=++timerId;timeouts.set(id,{at:clockMs+delay,callback});return id; },
  clearTimeout(id) { timeouts.delete(id); },
  requestAnimationFrame(callback) { callback(); }, performance: {now: () => clockMs},
  console, assert, calls, htmlForAssertion:html, setClock: value=>{clockMs=value;}, tickIntervals:()=>intervalCallbacks.forEach(cb=>cb()),
  AbortController, tickTimeouts(value) {
    clockMs=value;
    for(const [id,job] of timeouts)if(job.at<=clockMs){timeouts.delete(id);job.callback();}
  },
};
vm.createContext(sandbox);
// Disable only automatic network startup; exercise the production functions.
vm.runInContext(source.replace(/init\(\);\s*loadVideos\(\);\s*$/, ''), sandbox);
vm.runInContext(`
meta={px0:[100,100],scale:10,origin:[0,0,0],basis:[[1,0,0],[0,1,0]],size:400,
  fixed_path:[[0,0],[1,0]],initial_plan:{reachable:true,path_relative_xy:[[0,0],[1,0]]}};
layer.width=layer.height=400;view={x:100,y:100,s:1};
loadNetwork({nodes:[{id:'a',xy:[0,0]},{id:'b',xy:[1,0]},{id:'c',xy:[1,1]}],
  edges:[{source:'a',target:'b',path_relative_xy:[[0,0],[1,0]]},{source:'b',target:'c'}]});
assert.equal(networkPoints.length,4);assert.equal(networkPath.parts.length,4);
resetTrail();assert.equal(mapPoints.length,2);assert.equal(plannedReachable,true);
const clearCount=calls.filter(c=>c[0]==='trace'&&c[1]==='clearRect').length;
const row=(time,extra={})=>({time,frame:Math.round(time*30),valid:1,cx:0,cy:0,cz:0,
  fx:1,fy:0,fz:0,guide:{state:'guiding',turn_deg:0,instruction:'straight'},...extra});

syncPose(row(0,{planned_route:{reachable:true,path_relative_xy:[[0,0],[1,1]]}}));
assert.equal(mapPoints[1][1],90);assert.equal($('#turn').textContent,'继续向前');
assert.equal($('#actionArrow').hidden,false);
setClock(350);syncPose(row(.25));assert.equal($('#turn').textContent,'继续向前');
assert.equal(calls.filter(c=>c[0]==='trace'&&c[1]==='clearRect').length,clearCount,
  'Replanning must preserve the actual tracked trail');
syncPose(row(.1,{planned_route:{reachable:false,path_relative_xy:[]}}));
assert.equal(mapPath,null);assert.equal($('#turn').textContent,'暂无可达路线');
assert.equal($('#actionArrow').hidden,true);assert.ok(networkPath);

// A sparse route event must survive when a newer pose replaces the pending pose.
mediaRun={stop(){}};camera.dataset.mode='native';camera.dataset.time='0.1';
syncPose(row(1,{planned_route:{reachable:true,path_relative_xy:[[0,0],[2,2]]}}));
syncPose(row(1.1));assert.equal(pendingRouteUpdates.length,1);assert.equal(mapPath,null);
drawCameraRgb(movie,29,.9667);
assert.equal(lastFrame,30,'An eligible pose must display even with a newer future pose buffered');
assert.equal(pendingRouteUpdates.length,0);
drawCameraRgb(movie,33,1.1);
assert.equal(lastFrame,33,'The buffered future pose displays when the video catches up');
assert.equal(pendingRouteUpdates.length,0);assert.equal(mapPoints[1][0],120);
assert.equal($('#turn').textContent,'继续向前');
setClock(600);showPose(row(1.15));assert.equal($('#turn').textContent,'继续向前');
const beforeAmbiguous=calls.length;
showPose(row(1.2,{cx:.2,cy:.3,guide:{state:'ambiguous',turn_deg:45}}));
assert.equal($('#turn').textContent,'定位中');
assert.equal($('#actionArrow').hidden,true);assert.equal($('#hudArrow').hidden,true);
assert.equal(pose.p[0],102);assert.equal(pose.p[1],97);
assert.ok(calls.slice(beforeAmbiguous).some(c=>c[0]==='#globalMap'&&c[1]==='arc'&&c[5]===6.7),
  'An ambiguous road segment must retain the actual measured position dot');
showPose(row(1.3,{guide:{state:'off_network'}}));
assert.equal($('#turn').textContent,'定位中');assert.ok(pose);
assert.equal($('#actionArrow').hidden,true);assert.equal($('#hudArrow').hidden,true);
showPose(row(1.4,{valid:0,guide:{state:'lost'}}));
assert.equal($('#turn').textContent,'等待重新定位');assert.equal(pose,null);
assert.equal($('#actionArrow').hidden,true);assert.equal($('#hudArrow').hidden,true);
showPose(row(1.5));

const before=calls.length;worldView();const painting=calls.slice(before);
const networkStroke=painting.findIndex(c=>c[0]==='#globalMap'&&c[1]==='stroke'&&c[3]===networkPath);
const routeStroke=painting.findIndex(c=>c[0]==='#globalMap'&&c[1]==='stroke'&&c[3]===mapPath);
const trailPaint=painting.findIndex(c=>c[0]==='#globalMap'&&c[1]==='drawImage'&&c[3]===layer);
assert.ok(networkStroke>=0&&routeStroke>networkStroke&&trailPaint>routeStroke,
  'Global map must draw graph, planned path, and actual trail in that order');
assert.ok(painting[networkStroke].at(-1) >= 1.7*painting[routeStroke].at(-1),
  'The walkway must remain visible on both sides of the planned route');

// Exercise the native canvas-cache path without a real browser.
globalThis.OffscreenCanvas=class {
  getContext(){return {scale(){},stroke(){calls.push(['rasterizeRoad']);},drawImage(){}};}
};
const beforeCache=calls.length;
worldView();localView();worldView();localView();
assert.equal(calls.slice(beforeCache).filter(c=>c[0]==='rasterizeRoad').length,4,
  'Two strokes per panel should rasterize once rather than on every pose');
delete globalThis.OffscreenCanvas;

loadNetwork({nodes:[{id:0,xy:[0,0]},{id:1,xy:[1,1]}],edges:[{u:0,v:1,polyline:[[0,0],[1,1]]}]});
assert.equal(networkPoints.length,2);
setPlannedRoute({reachable:true,path_relative_xy:[[0,0],[NaN,2]]});
showGuide({state:'guiding',turn_deg:30});
assert.equal(mapPath,null);assert.equal($('#actionArrow').hidden,true);

// Failed geometry allows diagnostic replay, but can never produce navigation cues.
meta.geometry_status='failed';meta.geometry_error='连续性检查发现尺度跳变';
showGeometryStatus();assert.equal($('#geometryWarning').hidden,false);
assert.ok($('#mapCaption').textContent.includes('仅供诊断回放'));
assert.equal($('#routeError').textContent,'连续性检查发现尺度跳变');
setPlannedRoute({reachable:true,path_relative_xy:[[0,0],[1,1]]});
assert.equal(plannedReachable,false);assert.equal(mapPath,null);
showGuide({state:'guiding',turn_deg:40});
assert.equal($('#turn').textContent,'地图连续性未通过');assert.equal($('#actionArrow').hidden,true);
assert.equal($('#hudArrow').hidden,true);assert.equal($('#guidance').dataset.state,'map_invalid');
setNavigationRunning(false);assert.equal(button.textContent,'开始回放');
setNavigationRunning(true);assert.equal(button.textContent,'回放中');
meta.geometry_status='passed';showGeometryStatus();assert.equal($('#geometryWarning').hidden,true);
assert.equal($('#routeError').hidden,true);
setNavigationRunning(false);assert.equal(button.textContent,'开始导航');
showGuide({state:'map_invalid',turn_deg:40});assert.equal($('#actionArrow').hidden,true);
assert.equal($('#turn').textContent,'地图连续性未通过');
delete meta.geometry_status;showGeometryStatus();assert.equal($('#geometryWarning').hidden,true);

// Partial coverage warns about scope without disabling valid route guidance.
meta.geometry_status='passed';meta.partial_coverage=true;showGeometryStatus();
assert.equal($('#geometryWarning').hidden,true);
assert.equal($('#mapCaption').hidden,true);
setPlannedRoute({reachable:true,path_relative_xy:[[0,0],[1,1]]});
showGuide({state:'guiding',turn_deg:40});
assert.ok(mapPath);assert.equal(plannedReachable,true);
assert.equal($('#actionArrow').hidden,false);
setClock(850);showGuide({state:'guiding',turn_deg:40});
assert.equal($('#actionArrow').hidden,false);assert.equal($('#hudArrow').hidden,false);
showGuide({state:'map_invalid',turn_deg:40});
assert.equal($('#actionArrow').hidden,true);assert.equal($('#hudArrow').hidden,true);
meta.geometry_status='failed';showGeometryStatus();
assert.equal($('#geometryWarning').textContent,'诊断回放：地图未通过连续性检查');
setPlannedRoute({reachable:true,path_relative_xy:[[0,0],[1,1]]});
showGuide({state:'guiding',turn_deg:40});
assert.equal(mapPath,null);assert.equal(plannedReachable,false);
assert.equal($('#actionArrow').hidden,true);assert.equal($('#hudArrow').hidden,true);
meta.geometry_status='passed';meta.partial_coverage=false;showGeometryStatus();
assert.equal($('#geometryWarning').hidden,true);

// The cue clock is independent of every measured pose and video frame.
resetTrail();setClock(1000);
const right={state:'guiding',guidance_kind:'reorient',instruction:'right',turn_deg:90,display_turn_deg:90,initial_delta_deg:10};
const measured=row(10,{cx:.2,cy:.3,guide:right});
const unchanged=JSON.stringify(measured);
showPose(measured);assert.equal(rawGuide,right);assert.equal(JSON.stringify(measured),unchanged);
assert.equal($('#actionArrow').hidden,false);assert.equal($('#turn').textContent,'向右转回路线方向');
setClock(1249);showPose(row(10.249,{cx:.4,guide:right}));
assert.equal($('#actionArrow').hidden,false);assert.equal(pose.p[0],104);
setClock(1250);showPose(row(10.25,{guide:right}));
assert.equal($('#actionArrow').hidden,false);assert.equal($('#actionArrow').dataset.angle,'90');
setClock(1283);showPose(row(10.283,{cx:.5,guide:{...right,display_turn_deg:95,initial_delta_deg:15}}));
assert.equal(pose.p[0],105);assert.equal($('#actionArrow').dataset.angle,'90');
drawCameraRgb({width:960,height:540},309,10.3);
assert.equal(camera.dataset.frame,'309');
setClock(1500);showPose(row(10.5,{guide:{...right,display_turn_deg:100,initial_delta_deg:20}}));
assert.equal($('#actionArrow').dataset.angle,'100');assert.equal($('#initialAngle').textContent,'向右 20°');

// New available instructions replace the prior one at the next display slot;
// the display interval itself never erases an otherwise available arrow.
const left={...right,instruction:'left',turn_deg:-90,display_turn_deg:-90};
setClock(1533);showPose(row(10.533,{guide:left}));
assert.equal(rawGuide,left);assert.equal($('#actionArrow').hidden,false);
assert.equal($('#actionArrow').dataset.angle,'100');
setClock(1749);showPose(row(10.749,{guide:left}));assert.equal($('#actionArrow').hidden,false);
setClock(1750);showPose(row(10.75,{guide:left}));assert.equal($('#actionArrow').hidden,false);
for(const state of ['off_network','ambiguous','no_path']){
  setClock(1800);showPose(row(10.8,{guide:{state}}));
  assert.equal(rawGuide.state,state);assert.equal($('#turn').textContent,state==='no_path'?'暂无可达路线':'定位中');
  assert.equal($('#actionArrow').hidden,true);assert.ok(pose);
}
setClock(1900);showPose(row(10.9,{guide:right}));assert.equal($('#actionArrow').hidden,false);
setClock(2000);showPose(row(11,{guide:right}));assert.equal($('#actionArrow').hidden,false);
setClock(2160);showPose(row(11.16,{valid:0,guide:{state:'heading_only'}}));
assert.equal(pose,null);assert.equal($('#actionArrow').hidden,true);
assert.equal($('#turn').textContent,'定位中');
setClock(2200);showPose(row(11.2,{guide:right}));
setClock(2450);showPose(row(11.45,{guide:right}));assert.equal($('#actionArrow').hidden,false);
setClock(2460);showPose(row(11.46,{valid:0,guide:right}));
assert.equal(rawGuide,right);assert.equal(pose,null);assert.equal($('#actionArrow').hidden,true);
setClock(2500);showPose(row(11.5,{guide:right}));
setClock(2750);showPose(row(11.75,{guide:right}));assert.equal($('#actionArrow').hidden,false);
stream={};setClock(3201);tickIntervals();
assert.equal(pose,null);assert.equal($('#actionArrow').hidden,true);assert.equal($('#turn').textContent,'等待位置更新');
stream=null;

// A long delivery gap and a new playback discard the old display state; a new
// currently valid measurement may present a fresh instruction immediately.
resetTrail();setClock(3300);showPose(row(12.3,{guide:right}));
setClock(4000);showPose(row(13,{guide:right}));assert.equal($('#actionArrow').hidden,false);
setClock(4250);showPose(row(13.25,{guide:right}));assert.equal($('#actionArrow').hidden,false);
resetTrail();setClock(4260);showPose(row(0,{guide:right}));
assert.equal($('#actionArrow').hidden,false);assert.equal(rawGuide,right);
setClock(4510);showPose(row(.25,{guide:right}));assert.equal($('#actionArrow').hidden,false);

// Legacy data has no explicit continuation authorization: an unavailable road
// withdraws its arrow, and the next available cue may be displayed immediately.
setClock(4520);showPose(row(.26,{guide:{state:'off_network'}}));
assert.equal($('#actionArrow').hidden,true);
setClock(4550);showPose(row(.29,{guide:right}));
assert.equal($('#actionArrow').hidden,false);
setClock(4760);showPose(row(.5,{guide:right}));assert.equal($('#actionArrow').hidden,false);
// Internal labels do not withdraw an unchanged visible straight arrow.
resetTrail();const forward={state:'guiding',instruction:'straight',turn_deg:0};
setClock(4800);showPose(row(.54,{guide:forward}));assert.equal($('#actionArrow').hidden,false);
setClock(4860);showPose(row(.6,{guide:{...forward,guidance_kind:'follow'}}));
assert.equal($('#actionArrow').hidden,false);
setClock(4900);showPose(row(.6,{guide:{state:'ambiguous'}}));
setClock(5000);showPose(row(.7,{guide:{state:'no_path'}}));
setClock(5151);showPose(row(.851,{guide:forward}));
assert.equal($('#actionArrow').hidden,false,'The current valid cue does not need 250ms continuous confirmation');
setClock(5401);showPose(row(1.101,{guide:forward}));assert.equal($('#actionArrow').hidden,false);
setClock(5410);showPose(row(1.11,{guide:{state:'off_network'}}));
setClock(5420);showPose(row(1.12,{guide:right}));
assert.equal($('#actionArrow').hidden,false,'Display cadence must not erase an available arrow');
setClock(5670);showPose(row(1.37,{guide:right}));assert.equal($('#actionArrow').hidden,false);
setClock(5680);showPose(row(1.38,{valid:0,guide:{state:'heading_only'}}));
setClock(5690);showPose(row(1.39,{guide:right}));assert.equal($('#actionArrow').hidden,false);
// The server's display layer may explicitly continue the previous navigation;
// raw failed association and raw plan stay unchanged for diagnosis.
resetTrail();mediaRun=null;setClock(6000);
const display=(mode,displayGuide,rawState='guiding',revision=7)=>({mode,raw_state:rawState,age_s:mode==='confirmed'?0:.1,guide:displayGuide,reason:null,route_revision:revision});
const confirmedRow=row(20,{guide:right,navigation_display:display('confirmed',right),
  display_route:{reachable:true,path_relative_xy:[[0,0],[3,1]],revision:7}});
showPose(confirmedRow);
assert.equal($('#actionArrow').hidden,false);assert.equal(mapPoints[1][0],130);
assert.equal($('#guidance').dataset.displayMode,'confirmed');
const continuedRow=row(20.033,{cx:.7,guide:{state:'off_network'},
  planned_route:{reachable:false,path_relative_xy:[],revision:8},
  navigation_display:display('continued',right,'off_network')});
const continuedBytes=JSON.stringify(continuedRow);
setClock(6033);showPose(continuedRow);
assert.equal(JSON.stringify(continuedRow),continuedBytes);assert.equal(rawGuide,continuedRow.guide);
assert.equal(rawNavigationDisplay,continuedRow.navigation_display);
assert.equal(rawPlannedRoute.reachable,false);assert.equal(mapPoints[1][0],130);
assert.equal($('#actionArrow').hidden,false);assert.equal($('#guidance').dataset.displayMode,'continued');
assert.equal($('#routeStatus').textContent,'路线已规划');
assert.equal(pose.p[0],107);assert.ok(!$('#turn').textContent.includes('确认'));

// Available instructions stay visible between display slots, including a new
// semantic instruction. The current server display replaces it at the next slot.
setClock(6066);showPose(row(20.066,{guide:{state:'ambiguous'},navigation_display:display('continued',left,'ambiguous')}));
assert.equal($('#actionArrow').hidden,false);assert.equal($('#actionArrow').dataset.angle,'90');
setClock(6250);showPose(row(20.25,{guide:{state:'ambiguous'},navigation_display:display('continued',left,'ambiguous')}));
assert.equal($('#actionArrow').dataset.angle,'-90');

// Heading-only continuation uses the server's current-heading-adjusted cue,
// never a fabricated or retained position dot. Missing SSE still expires it.
setClock(6500);showPose(row(20.5,{valid:0,guide:{state:'heading_only'},
  navigation_display:display('continued',{...right,display_turn_deg:45},'heading_only')}));
assert.equal(pose,null);assert.equal(lastEmittedPose,null);assert.equal($('#actionArrow').hidden,false);
assert.equal($('#actionArrow').dataset.angle,'45');assert.ok(mapPath);
stream={};setClock(6951);tickIntervals();
assert.equal($('#actionArrow').hidden,true);assert.equal(mapPath,null);assert.equal(pose,null);
assert.equal($('#turn').textContent,'等待位置更新');stream=null;
assert.equal(lastDisplayRoute.revision,7,'Stale clears the display but preserves the versioned display-route cache');
setClock(6960);showPose(row(20.6,{guide:{state:'off_network'},navigation_display:display('continued',right,'off_network')}));
assert.equal(mapPath,null);assert.equal($('#actionArrow').hidden,true,'Continuation cannot revive a stale route');
setClock(6965);showPose(row(20.65,{guide:{state:'off_network'},navigation_display:display('continued',right,'off_network'),
  display_route:{reachable:true,path_relative_xy:[[0,0],[3,1]],revision:7}}));
assert.equal(mapPath,null);assert.equal($('#actionArrow').hidden,true,'A continued payload cannot unseal the stale cache');
setClock(6970);showPose(row(20.7,{guide:right,navigation_display:display('confirmed',right,'guiding',8)}));
assert.equal(mapPath,null);assert.equal($('#actionArrow').hidden,true,'A different route revision cannot reuse the cache');
setClock(6980);showPose(row(20.8,{guide:right,navigation_display:display('confirmed',right)}));
assert.equal(mapPoints[1][0],130);assert.equal($('#actionArrow').hidden,false);

// Explicit unavailable never falls back to the raw guide, even when it says
// guiding. A missing/failed current display route cannot revive an older line.
setClock(7000);showPose(row(21,{guide:right,navigation_display:display('unavailable',{state:'lost'},'guiding'),
  display_route:{reachable:false,path_relative_xy:[],revision:9}}));
assert.equal(rawGuide,right);assert.equal($('#actionArrow').hidden,true);assert.equal(mapPath,null);
assert.equal($('#guidance').dataset.displayMode,'unavailable');

// A sparse display_route has a separate video-clock queue. Raw unreachable
// events cannot erase the newest display route when pose events are coalesced.
mediaRun={stop(){}};camera.dataset.mode='native';camera.dataset.time='21';
syncPose(row(22,{navigation_display:display('confirmed',right,'guiding',10),
  display_route:{reachable:true,path_relative_xy:[[0,0],[4,2]],revision:10}}));
syncPose(row(22.1,{guide:{state:'off_network'},navigation_display:display('continued',right,'off_network',10),
  planned_route:{reachable:false,path_relative_xy:[],revision:11}}));
assert.equal(pendingDisplayRouteUpdates.length,1);assert.equal(mapPath,null);
setClock(7100);drawCameraRgb(movie,663,22.1);
assert.equal(pendingDisplayRouteUpdates.length,0);assert.equal(mapPoints[1][0],140);
assert.equal($('#actionArrow').hidden,false);assert.equal(rawPlannedRoute.reachable,false);
assert.equal($('#guidance').dataset.displayMode,'continued');

// End and reset clear continuation, including any queued display-route update.
const completedSession={close(){}};stream=completedSession;finish(completedSession,true);
assert.equal($('#actionArrow').hidden,true);assert.equal(rawNavigationDisplay,null);assert.equal(mapPath,null);
assert.equal($('#turn').textContent,'回放结束');
assert.equal(lastDisplayRoute,null);
pendingDisplayRouteUpdates.push({time:30,route:{reachable:true,path_relative_xy:[[0,0],[9,9]]}});
resetPlayback();assert.equal(pendingDisplayRouteUpdates.length,0);assert.equal(rawNavigationDisplay,null);
assert.equal(lastDisplayRoute,null);
assert.equal($('#actionArrow').hidden,true);assert.equal(rawGuide,null);assert.equal(pose,null);
setClock(7200);showPose(row(23,{guide:right,navigation_display:display('confirmed',right,'guiding',12),
  display_route:{reachable:true,path_relative_xy:[[0,0],[3,1]],revision:12}}));
assert.ok(lastDisplayRoute);meta.geometry_status='failed';showGuide(right,'等待定位','idle',true,display('confirmed',right,'guiding',12));
assert.equal(lastDisplayRoute,null);assert.equal(mapPath,null);assert.equal($('#actionArrow').hidden,true);
meta.geometry_status='passed';resetPlayback();

// Server-authorized held instructions survive road-association failure without
// altering the raw failure, measured pose, video clock, or versioned route.
mediaRun=null;setClock(8000);showPose(confirmedRow);
const heldRow=row(40,{cx:.9,guide:{state:'uncertain'},
  planned_route:{reachable:false,path_relative_xy:[],revision:20},
  navigation_display:{...display('held',{...right,display_turn_deg:35},'uncertain'),age_s:40}});
const heldBytes=JSON.stringify(heldRow);
setClock(8250);showPose(heldRow);
assert.equal($('#guidance').dataset.displayMode,'held');
assert.equal($('#routeStatus').textContent,'路线已规划');
assert.equal($('#actionArrow').hidden,false);assert.equal($('#actionArrow').dataset.angle,'35');
assert.equal(rawGuide,heldRow.guide);assert.equal(rawGuide.state,'uncertain');
assert.equal(rawPlannedRoute.reachable,false);assert.equal(mapPoints[1][0],130);
assert.equal(pose.p[0],109);assert.equal(JSON.stringify(heldRow),heldBytes);
drawCameraRgb({width:960,height:540},1201,40.033);assert.equal(camera.dataset.frame,'1201');
setClock(8283);showPose({...heldRow,cx:1.1,time:40.033,frame:1201});
assert.equal(pose.p[0],111);assert.equal($('#routeStatus').textContent,'路线已规划');

// A transport stall clears visible guidance immediately. A new held event may
// restore only the same cached route revision; it cannot invent a different one.
stream={};setClock(8734);tickIntervals();
assert.equal(pose,null);assert.equal(mapPath,null);assert.equal($('#actionArrow').hidden,true);
assert.equal($('#turn').textContent,'等待位置更新');stream=null;
setClock(8750);showPose(row(40.5,{guide:{state:'off_network'},
  navigation_display:display('held',right,'off_network',99),
  display_route:{reachable:true,path_relative_xy:[[0,0],[9,9]],revision:99}}));
assert.equal(mapPath,null);assert.equal($('#actionArrow').hidden,true,'Held cannot replace a stale route with another revision');
setClock(8760);showPose({...heldRow,time:40.6,display_route:confirmedRow.display_route});
assert.equal(mapPoints[1][0],130);assert.equal($('#actionArrow').hidden,false);
assert.equal($('#routeStatus').textContent,'路线已规划');

// Hard unavailability invalidates the held route, even if a later payload
// repeats its revision. Further transport stalls must not restore eligibility.
setClock(9000);showPose(row(41,{navigation_display:display('unavailable',{state:'no_path'},'no_path')}));
assert.equal(lastDisplayRoute,null);assert.equal(mapPath,null);assert.equal($('#actionArrow').hidden,true);
stream={};setClock(9451);tickIntervals();stream=null;
setClock(9460);showPose({...heldRow,time:41.5,display_route:confirmedRow.display_route});
assert.equal(mapPath,null);assert.equal($('#actionArrow').hidden,true,'Held cannot undo a hard failure');

// After bounded loss, only the backend's explicit newly published held_resume
// route can restore guidance. A cached flag or mismatched revision is not enough.
const heldResumeRoute={reachable:true,path_relative_xy:[[0,0],[3,1]],revision:14,held_resume:true};
setClock(9470);showPose({...heldRow,time:41.6,display_route:heldResumeRoute,
  navigation_display:display('held',right,'off_network',15)});
assert.equal(mapPath,null);assert.equal($('#actionArrow').hidden,true,'Resume flag still requires the matching route revision');
setClock(9475);showPose({...heldRow,time:41.7,navigation_display:display('held',right,'off_network',14)});
assert.equal(mapPath,null);assert.equal($('#actionArrow').hidden,true,'Cached resume flag is not a new resume authorization');
setClock(9480);showPose({...heldRow,time:41.8,display_route:heldResumeRoute,
  navigation_display:display('held',right,'off_network',14)});
assert.ok(mapPath,'An explicit matching held_resume publication restores the display route');
assert.equal(mapPoints[1][0],130);assert.equal($('#actionArrow').hidden,false);
assert.equal($('#routeStatus').textContent,'路线已规划');
setClock(9490);showPose(row(41.9,{navigation_display:display('unavailable',{state:'lost'},'lost')}));
assert.equal(lastDisplayRoute,null);assert.equal(mapPath,null);assert.equal($('#actionArrow').hidden,true);

// Coalescing may leave a held pose as the latest event. Its earlier confirmed
// route still takes effect at the source-video time, not before it.
mediaRun={stop(){}};camera.dataset.mode='native';camera.dataset.time='42';
syncPose(row(43,{guide:right,navigation_display:display('confirmed',right,'guiding',21),
  display_route:{reachable:true,path_relative_xy:[[0,0],[5,2]],revision:21}}));
syncPose(row(43.1,{guide:{state:'ambiguous'},navigation_display:display('held',right,'ambiguous',21)}));
assert.equal(mapPath,null);assert.equal(pendingDisplayRouteUpdates.length,1);
setClock(9500);drawCameraRgb(movie,1293,43.1);
assert.equal(mapPoints[1][0],150);assert.equal($('#actionArrow').hidden,false);
assert.equal($('#guidance').dataset.displayMode,'held');

const heldSession={close(){}};stream=heldSession;finish(heldSession,true);
assert.equal(lastDisplayRoute,null);assert.equal(mapPath,null);assert.equal($('#actionArrow').hidden,true);
assert.equal($('#turn').textContent,'回放结束');
setClock(9600);showPose({...heldRow,display_route:confirmedRow.display_route});
assert.equal(mapPath,null);assert.equal($('#actionArrow').hidden,true,'Held cannot revive EOF');
resetPlayback();setClock(9700);showPose(heldRow);
assert.equal(lastDisplayRoute,null);assert.equal($('#actionArrow').hidden,true,'Reset cannot reuse a previous held instruction');
setClock(10000);showPose(confirmedRow);meta.geometry_status='failed';
showPose(heldRow);
assert.equal(lastDisplayRoute,null);assert.equal(mapPath,null);assert.equal($('#actionArrow').hidden,true);
assert.equal($('#turn').textContent,'地图连续性未通过','A held cue cannot obscure a map-invalid diagnostic');
meta.geometry_status='passed';
resetPlayback();
for(const state of ['near_goal','goal_vicinity']){
  showGuide({state});
  for(const id of ['#turn','#hudText','#routeStatus','#localMessage'])assert.equal($(id).textContent,'');
  assert.equal($('#hud').hidden,true);
  assert.equal($('#actionArrow').hidden,true);
}
const completion={state:'arrived_vicinity'};
showPose(row(44,{guide:completion,navigation_display:display('confirmed',completion,'arrived_vicinity',55),
  display_route:{reachable:false,path_relative_xy:[],revision:55}}));
assert.equal($('#actionArrow').hidden,true);
assert.equal(mapPath,null);
const vicinitySession={close(){}};stream=vicinitySession;setClock(11000);tickIntervals();
assert.equal($('#turn').textContent,'已到终点附近，导航结束');
finish(vicinitySession,true);
assert.equal($('#turn').textContent,'已到终点附近，导航结束');
resetPlayback();

// The native frame counter represents pixels painted on the visible canvas.
movie.videoWidth=640;movie.videoHeight=360;
const beforeRgb=calls.length;
drawCameraRgb(movie,882,14.71);
assert.ok(calls.slice(beforeRgb).some(c=>c[0]==='#cameraImage' && c[1]==='drawImage' && c[3]===movie),
  'A native frame must paint RGB pixels before reporting it to the page');
assert.equal(camera.width,640);assert.equal(camera.height,360);

// A decoder may accept play() but never submit frames. The tracker receives
// live poses meanwhile and the page must switch to that run's JPEG stream.
resetPlayback();setClock(12000);
movie.readyState=0;movie.currentTime=0;
movie.requestVideoFrameCallback=()=>1;movie.cancelVideoFrameCallback=()=>{};
movie.play=()=>Promise.resolve();movie.pause=()=>{};
mediaInfo={clip:activeClip,ticks:[0,90000,180000],limit:0};
const requestedCameras=[];
streamCamera=(id)=>{requestedCameras.push(id);return Promise.resolve();};
startCamera('stalled-native',undefined,new AbortController());
tickTimeouts(12000);
syncPose(row(.25,{cx:.4,guide:right}));
assert.equal(camera.dataset.mode,'native');assert.equal(pose,null);
tickTimeouts(13500);
assert.equal(camera.dataset.mode,'jpeg');
assert.deepEqual(requestedCameras,['stalled-native']);
assert.equal(pose.p[0],104,'Fallback publishes the newest measured pose while JPEG starts');
resetPlayback();

const popup={opener:window,location:{}};
let prevented=false;
window.open=(url,target,features)=>{
  assert.equal(url,'');assert.equal(target,'_blank');assert.equal(features,'popup');
  return popup;
};
activeClip='active-clip';showTimeline(2150,35.85);
const link=$('#newWindow');
link.onclick({button:0,currentTarget:link,preventDefault(){prevented=true;}});
assert.equal(popup.opener,null);
assert.equal(popup.location.href,'/?clip=active-clip');
assert.equal(prevented,true);

assert.ok(!htmlForAssertion.includes('正在确认路线'),'No route-confirmation placeholder remains in the shipped UI');
console.log('PASS: UI syntax, graph schemas, replanning, unavailable states, route synchronization, drawing order, diagnostic and partial-coverage modes, display continuation and expiry.');
`, sandbox);
