// Run with node tests/test_channel_ui.cjs. No browser or dependencies required.
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm');
const assert=require('node:assert/strict');
const source=fs.readFileSync(path.resolve(__dirname,'../app/index.html'),'utf8').match(/<script>([\s\S]*?)<\/script>/)[1];
const elements=new Map();
function element(id){
  if(!elements.has(id))elements.set(id,{width:680,height:535,dataset:{},style:{},hidden:false,textContent:'',
    getContext:()=>new Proxy({},{get:(o,k)=>o[k]||(()=>{}),set:(o,k,v)=>(o[k]=v,true)}),
    removeAttribute(){},addEventListener(){}});
  return elements.get(id);
}
class TestPath {
  constructor(){this.parts=[];}
  moveTo(...p){this.parts.push(['move',...p]);}
  lineTo(...p){this.parts.push(['line',...p]);}
  addPath(other){this.parts.push(...other.parts);}
}
const sandbox={document:{querySelector:element,createElement:()=>element('trace'),body:{dataset:{}}},
  Image:class {},Path2D:TestPath,location:{search:''},URLSearchParams,window:{addEventListener(){}},
  setInterval(){},requestAnimationFrame:f=>f(),performance:{now:()=>1000},console,assert};
vm.createContext(sandbox);
vm.runInContext('Path2D=('+TestPath.toString()+')',sandbox);
vm.runInContext(source.replace(/init\(\);\s*loadVideos\(\);\s*$/,''),sandbox);
vm.runInContext(`
meta={px0:[100,120],scale:10,origin:[0,0,0],basis:[[1,0,0],[0,1,0]],size:400};
layer.width=layer.height=400;view={x:100,y:100,s:1};
const graph={nodes:[],edges:[
  {id:'a',path_relative_xy:[[0,0],[.5,.01],[1,0]]},
  {id:'b',path_relative_xy:[[1,0],[1,1]]},
  {id:'gap',path_relative_xy:[[3,0],[4,0]]}],
  display_geometry:{coordinate_frame:'map_relative_xy',channels:[
    {id:'corner',path_relative_xy:[[0,0],[1,0],[1,1]],edge_ids:['a','b']},
    {id:'separate',path_relative_xy:[[3,0],[4,0]],edge_ids:['gap']}]}};
loadNetwork(graph);
assert.deepEqual(networkPath.parts,[['move',100,120],['line',110,120],['line',110,110],
  ['move',130,120],['line',140,120]],'Whole roads keep their right-angle junction and disconnected gap');
assert.equal(networkPoints.length,5);
const duplicateGraph=JSON.parse(JSON.stringify(graph));
duplicateGraph.edges.push({id:'duplicate',path_relative_xy:[[0,.01],[1,.01]]});
duplicateGraph.display_geometry.hidden_edge_representatives={duplicate:'a'};
loadNetwork(duplicateGraph);
assert.equal(networkPoints.length,5,'A directly supported duplicate must not be redrawn by raw fallback');
duplicateGraph.display_geometry.hidden_edge_representatives={duplicate:'absent'};
loadNetwork(duplicateGraph);
assert.equal(networkPoints.length,7,'A missing representative cannot hide a raw edge');
graph.display_geometry.channels.pop();loadNetwork(graph);
assert.deepEqual(networkPath.parts.slice(-2),[['move',130,120],['line',140,120]],
  'A partial display cache must not erase uncovered raw edges');
graph.display_geometry.coordinate_frame='screen_pixels';loadNetwork(graph);
assert.equal(networkPoints.length,7,'Wrong-frame geometry falls back to raw graph');
graph.display_geometry.coordinate_frame='map_relative_xy';
graph.display_geometry.channels[0].path_relative_xy=[[0,0],[NaN,1]];loadNetwork(graph);
assert.equal(networkPoints.length,7,'Malformed geometry falls back to raw edges');
graph.display_geometry.confirmed_areas=[{id:'floor',polygon_xy:[[0,0],[1,0],[1,1],[-1,1]]}];
graph.display_geometry.arrival_area=[[3,0],[4,0],[4,1],[3,1]];
loadNetwork(graph);
const painted=[];
drawNetwork({stroke(){},fill(path){painted.push(path.parts)}},10);
assert.deepEqual(painted[0],[['move',100,120],['line',110,120],['line',110,110],['line',90,110],['line',100,120]],
  'Confirmed floor keeps its asymmetric widening instead of using a wider centerline');
assert.deepEqual(painted[1],[['move',130,120],['line',140,120],['line',140,110],['line',130,110],['line',130,120]],
  'The arrival polygon is filled independently of the road');

const raw=[[0,0],[.5,.01],[1,0],[1,1]];
const route={reachable:true,path_relative_xy:raw,display_path_relative_xy:[[0,0],[1,0],[1,1]]};
setPlannedRoute(route);
assert.deepEqual(mapPath.parts,[['move',100,120],['line',110,120],['line',110,110]]);
assert.equal(route.path_relative_xy,raw,'Display selection must preserve raw route diagnostics');
setPlannedRoute({...route,navigation_path_segments_relative_xy:[[[0,0],[1,0]],[[2,0],[2,1]]]});
assert.deepEqual(mapPath.parts,[['move',100,120],['line',110,120],['move',120,120],['line',120,110]],
  'A semantic road alias must not draw a chord across displaced measured coordinates');
setPlannedRoute({...route,navigation_path_segments_relative_xy:[[[0,0],[NaN,0]]]});
assert.equal(mapPath,null,'Invalid explicit navigation segments must not fall back to a raw alias chord');
setPlannedRoute({...route,display_path_relative_xy:[[0,0],[Infinity,0]]});
assert.equal(mapPoints.length,4,'Malformed display geometry keeps a valid raw route');
setPlannedRoute({...route,reachable:false});assert.equal(mapPath,null);
setPlannedRoute(route);
showPose({time:1,frame:60,valid:1,cx:.43,cy:.17,cz:0,fx:1,fy:0,fz:0,
  guide:{state:'guiding',turn_deg:0,instruction:'straight'}});
assert.deepEqual(pose.p,[104.3,118.3],'Measured pose must not snap to the displayed channel');
`,sandbox);

(async()=>{
  // Exercise startup selection, not merely a source-string assertion.
  await vm.runInContext(`(async()=>{
    prepareTracker=async()=>{};
    const base={px0:[100,120],scale:10,origin:[0,0,0],basis:[[1,0,0],[0,1,0]],size:400,
      route_graph:{nodes:[],edges:[]},initial_plan:{reachable:false,path_relative_xy:[]}};
    fetch=async()=>({ok:true,json:async()=>({...base,plan_image:'/plan.png'})});
    await init();assert.equal(bg.src,'/plan.png','Global startup requests the verified clean background');
    bg.onload();assert.equal(hasBackground,true);
    fetch=async()=>({ok:true,json:async()=>({...base})});
    await init();assert.equal(hasBackground,false,'A map without clean background cannot retain an earlier image');
    assert.notEqual(bg.src,'/map.png','A baked reference route is never a Global fallback');
  })()`,sandbox);
  console.log('Channel UI contract passed');
})().catch(error=>{console.error(error);process.exitCode=1;});
