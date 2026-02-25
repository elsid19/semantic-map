let scene, camera, renderer, controls, raycaster, mouse, points, lineSegments;
let nodes=[], edges=[], clusters=[];
let labelRenderer, edgeLabelEls=[], nodeLabelEls=[];
let simThreshold=0.28;
let baseStatsText='';
let currentLayout='distributed';
let nodeById = new Map();

const colorForCluster = (c)=> new THREE.Color(`hsl(${(c*47)%360},70%,58%)`);
const panel = document.getElementById('panel');
const stats = document.getElementById('stats');
const legend = document.getElementById('legend');
const subtitle = document.getElementById('subtitle');

init();
load();
animate();

function updateSubtitle(){
  if(!subtitle) return;
  const s = {
    centralized:'FIBONACCI SPHERE — CORE NOTES NEAR CENTER',
    decentralized:'CLUSTER HUBS — SEPARATED KNOWLEDGE REGIONS',
    distributed:'UMAP 3D — SEMANTIC SIMILARITY DRIVES PROXIMITY'
  };
  subtitle.textContent = s[currentLayout] || s.distributed;
}

function init(){
  scene = new THREE.Scene();
  camera = new THREE.PerspectiveCamera(65, window.innerWidth/window.innerHeight, 0.01, 5000);
  camera.position.set(0,0,2.2);

  renderer = new THREE.WebGLRenderer({antialias:true});
  renderer.setSize(window.innerWidth, window.innerHeight);
  document.getElementById('scene').appendChild(renderer.domElement);

  labelRenderer = new THREE.CSS2DRenderer();
  labelRenderer.setSize(window.innerWidth, window.innerHeight);
  labelRenderer.domElement.style.position='fixed';
  labelRenderer.domElement.style.top='0';
  labelRenderer.domElement.style.pointerEvents='none';
  document.body.appendChild(labelRenderer.domElement);

  controls = new THREE.OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  raycaster = new THREE.Raycaster();
  raycaster.params.Points.threshold = 0.12;
  mouse = new THREE.Vector2();

  window.addEventListener('resize', onResize);
  renderer.domElement.addEventListener('click', onClick);
  renderer.domElement.addEventListener('dblclick', onDoubleClick);

  document.getElementById('sim').addEventListener('input', e=>{simThreshold=parseFloat(e.target.value); rebuildEdges();});
  document.getElementById('toggleEdges').addEventListener('change', rebuildEdges);
  document.getElementById('toggleMst').addEventListener('change', rebuildEdges);
  document.getElementById('toggleLabels').addEventListener('change', rebuildEdges);
  document.getElementById('search').addEventListener('input', applySearch);
  document.getElementById('reanalyze').addEventListener('click', ()=>window.location.reload());
  window.addEventListener('keydown', onKeydown);
  updateSubtitle();

  document.querySelectorAll('.mode').forEach(btn=>{
    btn.addEventListener('click', ()=>{
      currentLayout = btn.dataset.layout;
      document.querySelectorAll('.mode').forEach(b=>b.classList.remove('active'));
      btn.classList.add('active');
      updateSubtitle();
      applyLayout();
    });
  });
}

async function load(){
  const map = await fetch('data/map.json').then(r=>r.json());
  nodes = map.nodes || []; edges = map.edges || []; clusters = map.clusters || [];
  nodeById = new Map(nodes.map(n=>[n.id,n]));
  baseStatsText = `NODES ${nodes.length} · EDGES ${edges.length} · KNN ${Math.round(edges.length/Math.max(1,nodes.length))}`;
  stats.textContent = baseStatsText;
  buildLegend();
  buildNodes();
  rebuildEdges();
  applySearch();
}

function buildLegend(){
  const counts = new Map();
  for(const n of nodes) counts.set(n.cluster, (counts.get(n.cluster)||0)+1);
  const labels = new Map((clusters||[]).map(c=>[c.id,c.label]));
  let html='';
  [...counts.entries()].sort((a,b)=>b[1]-a[1]).forEach(([cid,cnt])=>{
    const c = colorForCluster(cid);
    const hex = `#${c.getHexString()}`;
    const label = labels.get(cid) || `cluster ${cid}`;
    html += `<div class='legend-item'><span class='sw' style='background:${hex}'></span><span>${escapeHtml(label)} (${cnt})</span></div>`;
  });
  legend.innerHTML = html;
}

function getPos(n){
  let p = n.xyz_umap || n.xyz_pca;
  let x=p[0]-0.5, y=p[1]-0.5, z=p[2]-0.5;
  if(currentLayout==='centralized'){
    const s = 0.2 + 0.8*(1.0-(n.core_score||0));
    x*=s; y*=s; z*=s;
  } else if(currentLayout==='decentralized'){
    const ang = (n.cluster*2.39996323)%6.28318;
    const rad = 0.7;
    x = x*0.35 + Math.cos(ang)*rad;
    y = y*0.35 + Math.sin(ang)*rad;
    z = z*0.35;
  }
  return new THREE.Vector3(x*8,y*8,z*8);
}

function clearNodeLabels(){
  for(const el of nodeLabelEls) scene.remove(el);
  nodeLabelEls=[];
}

function buildNodes(){
  if(points) scene.remove(points);
  clearNodeLabels();
  const geo = new THREE.BufferGeometry();
  const pos = new Float32Array(nodes.length*3);
  const col = new Float32Array(nodes.length*3);

  for(let i=0;i<nodes.length;i++){
    const p = getPos(nodes[i]);
    pos[i*3]=p.x; pos[i*3+1]=p.y; pos[i*3+2]=p.z;
    const c = colorForCluster(nodes[i].cluster);
    col[i*3]=c.r; col[i*3+1]=c.g; col[i*3+2]=c.b;
  }

  geo.setAttribute('position', new THREE.BufferAttribute(pos,3));
  geo.setAttribute('color', new THREE.BufferAttribute(col,3));

  const mat = new THREE.PointsMaterial({size:0.06, vertexColors:true, sizeAttenuation:true});
  points = new THREE.Points(geo, mat);
  scene.add(points);

  // Always-visible compact labels (capped for performance)
  const maxLabels = Math.min(nodes.length, 220);
  for(let i=0;i<maxLabels;i++){
    const div=document.createElement('div');
    div.className='node-label';
    div.textContent = (nodes[i].title||'').slice(0,36);
    const obj=new THREE.CSS2DObject(div);
    obj.position.set(pos[i*3],pos[i*3+1],pos[i*3+2]);
    scene.add(obj);
    nodeLabelEls.push(obj);
  }
}

function clearEdgeLabels(){
  for(const el of edgeLabelEls) scene.remove(el);
  edgeLabelEls=[];
}

function rebuildEdges(){
  clearEdgeLabels();
  if(lineSegments) scene.remove(lineSegments);
  if(!points || !document.getElementById('toggleEdges').checked){return;}

  const mstOnly = document.getElementById('toggleMst').checked;
  const showLabels = document.getElementById('toggleLabels').checked;
  const positions = points.geometry.attributes.position.array;

  const verts=[]; const cols=[];
  const segs = 10;
  for(const e of edges){
    if(e.sim < simThreshold) continue;
    if(mstOnly && e.type!=='mst') continue;
    const a=e.source,b=e.target;
    const p0 = new THREE.Vector3(positions[a*3],positions[a*3+1],positions[a*3+2]);
    const p2 = new THREE.Vector3(positions[b*3],positions[b*3+1],positions[b*3+2]);
    const mid = p0.clone().add(p2).multiplyScalar(0.5);
    const dir = p2.clone().sub(p0);
    const curveLift = Math.min(0.9, dir.length()*0.06);
    const perp = new THREE.Vector3(-dir.y, dir.x, dir.z*0.15).normalize().multiplyScalar(curveLift);
    const p1 = mid.add(perp);

    const alpha = Math.max(0.08, Math.min(0.9, (e.sim-simThreshold)/(1-simThreshold+1e-6)));

    let prev = p0;
    for(let s=1;s<=segs;s++){
      const t = s/segs;
      const u = 1-t;
      const pt = new THREE.Vector3(
        u*u*p0.x + 2*u*t*p1.x + t*t*p2.x,
        u*u*p0.y + 2*u*t*p1.y + t*t*p2.y,
        u*u*p0.z + 2*u*t*p1.z + t*t*p2.z
      );
      verts.push(prev.x,prev.y,prev.z, pt.x,pt.y,pt.z);
      cols.push(alpha,alpha*0.55,alpha*0.45, alpha,alpha*0.55,alpha*0.45);
      prev = pt;
    }

    if(showLabels && e.label_short){
      const div=document.createElement('div');
      div.className='edge-label';
      div.textContent=e.label_short;
      const obj=new THREE.CSS2DObject(div);
      obj.position.set((p0.x+p2.x)/2,(p0.y+p2.y)/2,(p0.z+p2.z)/2);
      scene.add(obj);
      edgeLabelEls.push(obj);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(verts,3));
  geo.setAttribute('color', new THREE.Float32BufferAttribute(cols,3));
  const mat = new THREE.LineBasicMaterial({vertexColors:true, transparent:true, opacity:0.72, blending:THREE.AdditiveBlending});
  lineSegments = new THREE.LineSegments(geo, mat);
  scene.add(lineSegments);
}

function applyLayout(){ buildNodes(); rebuildEdges(); applySearch(); }

function applySearch(){
  if(!points || !points.geometry) return;
  const q=((document.getElementById('search').value)||'').trim().toLowerCase();
  const colors = points.geometry.attributes.color.array;
  const positions = points.geometry.attributes.position.array;
  let firstHit=-1, hitCount=0;

  for(let i=0;i<nodes.length;i++){
    const hit=!q || nodes[i].title.toLowerCase().includes(q) || nodes[i].excerpt.toLowerCase().includes(q) || nodes[i].path.toLowerCase().includes(q);
    if(hit){
      if(firstHit===-1) firstHit=i;
      hitCount++;
      const c = colorForCluster(nodes[i].cluster);
      colors[i*3]=c.r; colors[i*3+1]=c.g; colors[i*3+2]=c.b;
    } else {
      colors[i*3]=0.08; colors[i*3+1]=0.08; colors[i*3+2]=0.08;
    }
  }

  points.geometry.attributes.color.needsUpdate=true;
  for(let i=0;i<nodeLabelEls.length;i++){
    const hit=!q || nodes[i].title.toLowerCase().includes(q) || nodes[i].excerpt.toLowerCase().includes(q) || nodes[i].path.toLowerCase().includes(q);
    nodeLabelEls[i].element.style.opacity = hit ? '0.9' : '0.12';
  }
  stats.textContent = q ? `${baseStatsText} · MATCHES ${hitCount}` : baseStatsText;

  if(firstHit>=0){
    const target = new THREE.Vector3(positions[firstHit*3],positions[firstHit*3+1],positions[firstHit*3+2]);
    controls.target.lerp(target, 0.35);
  }
}

function pickNodeIndex(ev){
  const rect = renderer.domElement.getBoundingClientRect();
  mouse.x = ((ev.clientX-rect.left)/rect.width)*2-1;
  mouse.y = -((ev.clientY-rect.top)/rect.height)*2+1;
  raycaster.setFromCamera(mouse,camera);
  const hits = raycaster.intersectObject(points);
  if(!hits.length) return -1;
  return hits[0].index;
}

function neighborRows(id, limit=12){
  const rows=[];
  for(const e of edges){
    if(e.source===id || e.target===id){
      const other = e.source===id ? e.target : e.source;
      const n = nodeById.get(other);
      rows.push({sim:e.sim, short:e.label_short||'', title:n?.title||String(other)});
    }
  }
  rows.sort((a,b)=>b.sim-a.sim);
  return rows.slice(0,limit);
}

function onClick(ev){
  const i = pickNodeIndex(ev);
  if(i < 0) return;
  const n = nodes[i];
  const url = `obsidian://open?vault=Second%20Brain&file=${encodeURIComponent(n.path)}`;
  const conn = neighborRows(n.id).map(r=>`<li>${escapeHtml(r.short || 'related')} — ${escapeHtml(r.title)} <small>(${r.sim.toFixed(2)})</small></li>`).join('');
  panel.innerHTML = `
    <h3>${escapeHtml(n.title)}</h3>
    <p><code>${escapeHtml(n.path)}</code></p>
    <p>${escapeHtml(n.excerpt||'')}</p>
    <p>Cluster ${n.cluster} · Core ${(n.core_score||0).toFixed(3)}</p>
    <p><a href="${url}">Open in Obsidian</a></p>
    <p><small>Double-click node to open directly.</small></p>
    <p><b>Connections</b></p>
    <ul>${conn || '<li>No visible connections</li>'}</ul>
  `;
}

function onDoubleClick(ev){
  const i = pickNodeIndex(ev);
  if(i < 0) return;
  const n = nodes[i];
  const url = `obsidian://open?vault=Second%20Brain&file=${encodeURIComponent(n.path)}`;
  window.location.href = url;
}

function onKeydown(ev){
  if(ev.key === 'm' || ev.key === 'M'){
    const el = document.getElementById('toggleMst');
    el.checked = !el.checked;
    rebuildEdges();
  } else if(ev.key === 'e' || ev.key === 'E'){
    const el = document.getElementById('toggleEdges');
    el.checked = !el.checked;
    rebuildEdges();
  } else if(ev.key === '/'){
    ev.preventDefault();
    document.getElementById('search').focus();
  } else if(ev.key === '1' || ev.key === '2' || ev.key === '3'){
    const map = {'1':'centralized','2':'decentralized','3':'distributed'};
    currentLayout = map[ev.key];
    document.querySelectorAll('.mode').forEach(b=>b.classList.toggle('active', b.dataset.layout===currentLayout));
    applyLayout();
  }
}

function escapeHtml(s){return (s||'').replace(/[&<>"]/g,m=>({"&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;"}[m]));}
function onResize(){camera.aspect=window.innerWidth/window.innerHeight;camera.updateProjectionMatrix();renderer.setSize(window.innerWidth,window.innerHeight);labelRenderer.setSize(window.innerWidth,window.innerHeight);}
function animate(){
  requestAnimationFrame(animate);
  controls.update();
  if(lineSegments && lineSegments.material){
    const t = performance.now()*0.001;
    lineSegments.material.opacity = 0.56 + 0.18*Math.sin(t*1.7);
  }
  renderer.render(scene,camera);
  labelRenderer.render(scene,camera);
}