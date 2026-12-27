"use strict";
const $ = id => document.getElementById(id);
const $$ = sel => [...document.querySelectorAll(sel)];
const setText = (node, value) => {
  const text=String(value);
  if(node.textContent!==text)node.textContent=text;
};
const show = (id, value) => setText($(id),value);
const num = (x, d=2) => Number.isFinite(x) ? x.toFixed(d) : "—";
const teal="#81d8c4", amber="#ffc47b", blue="#92cafa", muted="#b0bbc4";
function selectButton(button,selected){
  button.classList.toggle("selected",selected);
  if(button.getAttribute("aria-pressed")!==String(selected))button.setAttribute("aria-pressed",String(selected));
}
const vehicle=JSON.parse(document.body.dataset.vehicle||"null");
let sensorCount=vehicle?3:4; const hasPool=(!vehicle||vehicle.pool)&&document.body.dataset.viser!=="unavailable";
const viewerMode=document.body.dataset.viewer||"none";
$("nativeViewer").hidden=!!vehicle||viewerMode!=="mujoco";
$("view3").hidden=!hasPool;
const setupPicker=$("setupPicker"), setupFields={vehicle:$("setupVehicle"),tool:$("setupTool"),sonar:$("setupSonar"),dvl:$("setupDvl"),world:$("setupWorld")};
let setupGeneration=null, draftGeneration=null, echoSequence=null, toolDraftDirty=false, jawTimer=null, jawActive=false;
// visual_v1 adds presentation data only. Never derive sensor validity from a sample rate.
let cameraOpen=false, selectedKind="rgb", frameKey="", currentRun=null, lastSeq=-1;
let previousRuns=new Set(), requireReady=false, jawOwner=null;
const legacyTilt=world=>["pool","pipeline","farm"].includes(world)?5:20;
const supplied=x=>typeof x==="string"&&x.trim()?x:"Unknown";
const whole=x=>Number.isSafeInteger(x)&&x>=0;
function activeReport(s){
  const v=s?.visual_v1;
  return v&&typeof v.run==="string"&&v.run.trim()&&whole(v.seq)?v:null;
}
function channelsOK(s){
  if(!s?.setup)return s?.visual_v1===undefined;
  const n={standard:6,heavy:8,scout:3}[s.setup.vehicle];
  const count=activeReport(s)?.motor_count;
  if(s.visual_v1!==undefined&&count!==n)return false;
  return !!n&&Array.isArray(s.channels)&&s.channels.length===n&&
    new Set(s.channels).size===n&&s.channels.every(x=>typeof x==="string"&&x.trim())&&
    (count==null||count===n)&&[s.pwm,s.force].every(v=>v==null||
      (Array.isArray(v)&&v.length===n&&v.every(Number.isFinite)));
}
function mayControl(s){
  return channelsOK(s)&&!requireReady&&(s?.visual_v1===undefined||activeReport(s)?.can_control===true);
}
let decoding=null, queuedFrame=null, streamKey="", awaitedJoints=null, previousTool=null, armSettled=false;
function decodeNext(){
  if(decoding||!queuedFrame)return;
  const job=decoding=queuedFrame;queuedFrame=null;
  const {frame,key,credit,enqueued}=job;
  const img=new Image();img.id="cameraFrame";img.alt=credit;
  const finish=success=>{
    if(decoding!==job)return; // Reset, disconnect and view changes revoke pending decodes.
    decoding=null;
    if(cameraOpen&&key===streamKey&&success&&performance.now()-enqueued<500){
      $("cameraFrame").replaceWith(img);$("cameraEmpty").hidden=true;
      show("imageSource",credit);
    }else if(!queuedFrame){resetFrame("Frame expired or failed to decode");return}
    decodeNext();
  };
  img.onload=()=>finish(true);img.onerror=()=>finish(false);img.src=frame.src;
}
function observeArm(s){
  const t=s.tool_state;
  if(s.setup?.tool!=="arm"||!t||s.phase!=="Manual"||!s.mine){
    previousTool=null;armSettled=false;awaitedJoints=null;return;
  }
  if(![t.targets,t.joints].every(a=>Array.isArray(a)&&a.length===4&&a.every(Number.isFinite))||!whole(t.seq)){
    armSettled=false;return;
  }
  if(t.seq===previousTool?.seq)return;
  const acknowledged=!awaitedJoints||t.targets.every((v,i)=>Math.abs(v-awaitedJoints[i])<.1);
  if(acknowledged)awaitedJoints=null;
  // Static shoulder sag is visible even at rest. Require stable measured positions
  // over several distinct tool reports as well as an acknowledged setpoint.
  const steady=acknowledged&&previousTool&&t.seq>previousTool.seq&&t.joints.every((v,i)=>
      Math.abs(v-previousTool.joints[i])<.24&&Math.abs(v-t.targets[i])<4);
  const samples=steady?previousTool.samples+1:0;
  previousTool={seq:t.seq,joints:t.joints,samples};armSettled=samples>=3;
}
function resetFrame(reason="No current frame"){
  frameKey=streamKey="";decoding=queuedFrame=null;
  const im=$("cameraFrame");im.hidden=true;im.removeAttribute("src");
  $("cameraEmpty").hidden=false;show("cameraEmpty",reason);show("imageSource","Source unavailable");
}
function resetRun(){
  photos.stop();
  clearInterval(jawTimer);jawTimer=null;jawActive=false;jawOwner=null;
  awaitedJoints=previousTool=null;armSettled=false;
  manual=pending=toolDraftDirty=false;modeRequest=null;noReplyUntil=0;
  pads.forEach(center);resetFrame();clearEcho();clearSeries();
  for(const id of ["modePicker","setupPicker","toolControls","missionPicker"])if($(id).matches(":popover-open"))$(id).hidePopover();
  setupGeneration=-1;
}
function acceptReport(s){
  const v=activeReport(s);
  if(s.visual_v1!==undefined&&!v)return false;
  if(!v&&state&&whole(state.generation)&&(!whole(s.generation)||s.generation<state.generation))return false;
  if(v){
    if(state?.playback?.can_exit&&!s.playback&&v.seq>lastSeq)previousRuns.delete(v.run);
    if(previousRuns.has(v.run)||(currentRun===v.run&&v.seq<=lastSeq))return false;
    if(currentRun!==null&&currentRun!==v.run){previousRuns.add(currentRun);resetRun();requireReady=true}
    currentRun=v.run;lastSeq=v.seq;
  }else if(currentRun!==null)return false;
  if(state&&s.generation!==state.generation)resetRun();
  if(s.online&&s.phase==="Ready"&&s.armed===false)requireReady=false;
  return true;
}
function visualRequest(d){
  if(activeReport(state)?.capabilities?.request!==true)return null;
  const req={};
  if(d.tool!=="none")Object.assign(req,{asset_id:"newton-r3",quality:$("jawChoice").value});
  if(d.sonar==="echo")req.echo_tilt_deg=Number($("tiltChoice").value);
  return Object.keys(req).length?req:null;
}
function validFrameSource(src){
  if(typeof src!=="string")return false;
  if(/^data:image\/(png|jpeg);base64,[A-Za-z0-9+/]+=*$/.test(src))return true;
  try{return src.startsWith("/")&&!src.startsWith("//")&&new URL(src,location.origin).origin===location.origin}
  catch{return false}
}
const cameraNames={recorded_rtx:"Recorded RTX",inspection_forward:"Comparison · 70° H",stereo_left:"Stereo left",stereo_right:"Stereo right",
  subsea_cam:"Subsea · 10° down",jaw_cam:"Gripper",tool_cam:"Wrist",comparison_observer:"Comparison · external",observer:"External observer",chase:"External chase"};
function paintCamera(s){
  const v=activeReport(s), picker=$("cameraSource"), camera=picker.value;
  const ids=Array.isArray(v?.camera_ids)?v.camera_ids.filter(id=>Object.hasOwn(cameraNames,id)):[];
  const choices=[...new Set([camera,...ids])];
  const signature=JSON.stringify([choices,ids]);
  if(picker.dataset.signature!==signature){
    picker.replaceChildren(...choices.map(id=>new Option(cameraNames[id]+(ids.includes(id)?"":" · unavailable"),id)));
    picker.value=camera;picker.dataset.signature=signature;
  }
  const rtx=camera==="recorded_rtx";
  $("depthMode").disabled=rtx;
  const depth=!rtx&&selectedKind==="depth",kind=rtx?"rgb":depth?"depth":$("waterMode").checked?"wet":"rgb";
  selectButton($("rgbMode"),!depth);selectButton($("depthMode"),depth);$("waterMode").disabled=depth||rtx;
  $("waterProfile").disabled=$("cameraLamps").disabled=kind!=="wet";
  if(!s.online||s.configuring||!ids.includes(camera))return resetFrame(!s.online||s.configuring?
    "Waiting for the current run":(!v&&s.setup&&hasPool?"No camera feed on this run. For a local preview, open Viser 3D, expand Connected (+) and select Camera.":"Camera unavailable on this run. Use Viser 3D for the external view."));
  let frame=Array.isArray(v.frames)&&v.frames.find(f=>f&&f.run===v.run&&f.seq===v.seq&&f.camera===camera&&f.kind===kind);
  if(!frame||!validFrameSource(frame.src))return resetFrame("No matching "+(depth?"depth":kind==="wet"?"underwater":"RGB")+" frame for this run.");
  if(kind==="wet"&&frame.src.startsWith("/camera.jpg?")){
    const water=$("waterProfile").value;
    frame={...frame,src:frame.src+(water?"&water="+water:"")+"&lamps="+Number($("cameraLamps").checked)};
  }
  const next=JSON.stringify([v.run,v.seq,camera,kind]);
  if(next===frameKey)return;
  const key=JSON.stringify([v.run,s.generation,camera,kind]);
  if(key!==streamKey){resetFrame("Loading frame");streamKey=key}
  frameKey=next;
  const range=depth&&Number.isFinite(frame.depth_min_m)&&frame.depth_min_m>=0&&frame.depth_max_m>frame.depth_min_m&&Number.isFinite(frame.depth_max_m)
      ?" · "+frame.depth_min_m+"–"+frame.depth_max_m+" m":"";
  const credit=(rtx?"Recorded RTX":kind==="wet"?"Water approximation":depth?"Depth preview":"Simulated RGB")+range+" · "+v.run+" / "+v.seq;
  queuedFrame={frame,key,credit,enqueued:performance.now()};decodeNext();
}
function runtimeDetails(s){
  if(!$("runSheet").matches(":popover-open"))return;
  mountedReport(s);
  const v=activeReport(s),cfg=s.setup;
  const details=[v?.backend||s.engine,v?.profile,v?.device||s.device];
  if(v?.controller)details.push(v.controller);
  show("runEngine",details.map(supplied).join(" · "));
  show("runId",v?(s.playback?.run||v.run)+" / "+v.seq:"Unknown"+(whole(s.generation)?" · setup "+s.generation:""));
  show("runControl",!s.online?"Offline":!mayControl(s)?"Blocked":s.mine&&s.phase==="Manual"?"In control":
    s.phase==="Ready"&&s.enabled&&s.armed===false&&!s.missions_open?"Ready":"Observer");
  show("runMotors",cfg&&channelsOK(s)?$("motorType").textContent:cfg?"Invalid channel count":"Unknown");
  const asset=v?.asset_id==="newton-r3"?"Newton R3":"Unknown";
  const quality=["precise","proxy"].includes(v?.quality)?v.quality:"unknown";
  const status=["ready","missing","rejected"].includes(v?.asset_status)?v.asset_status:"unknown";
  show("runAsset",!cfg?"Unknown":cfg.tool==="none"?"Not installed":asset+" · "+status+" · "+quality);
  $("runAsset").classList.toggle("warn",!!cfg&&cfg.tool!=="none"&&status!=="ready");
  show("runTilt",!cfg?"Unknown":cfg.sonar!=="echo"?"Not installed":[5,20].includes(v?.echo_tilt_deg)?v.echo_tilt_deg+"° down":
    v?"Unknown":legacyTilt(cfg.world)+"° down · legacy map rule");
  if(cfg?.sensor_mounts?.some(m=>m.kind==="echo"&&m.role==="primary"))show("runTilt","Custom sensor pose");
  const isResearch=cfg?.vehicle==="standard"&&cfg.world==="pool"&&cfg.tool==="none"&&cfg.dvl&&cfg.sonar==="ping360";
  const pool=v?"Pool · geometry from active model":isResearch?"Pool · 10 × 5 m, no pilings, spawn (−3.25, 0, −2) m":"Pool · 9.9 × 5.9 m inside, 3 pilings, spawn (0, 0, −3.2) m";
  const maps={pool,pipeline:"Pipe, supports and valve",farm:"Fixed net surface",
    harbor:"Quay and piles",wind:"Foundation and seabed cable",cave:"Rock passage",
    reef:"Coral",wreck:"Loose debris"};
  const decor=["reef","wreck"].includes(cfg?.world);
  show("runMap",cfg?maps[cfg.world]+(decor?" · non-contact, ECHO ray candidate":"")+" · Z up, surface 0 m":"Unknown");
  const view=cfg?.world==="pool"?"Pool · 0.59 rad follow · Underwater in Connected (+)":"External Viser view";
  show("runObserver",view+" · Water tint is a separate display filter. Pipeline and Valve RTX are recordings.");
  const table=$("sensorReports"),names=["imu","bar30",...(cfg?.dvl?["dvl"]:[]),...(cfg&&cfg.sonar!=="off"?[cfg.sonar]:[])];
  const ms=x=>Number.isFinite(x)&&x>=0?num(x,1):"—";
  const rows=names.map(id=>{
    const item=v?.sensors?.[id];
    return [id.toUpperCase(),item?.valid===true?"Valid":item?.valid===false?"Invalid":"Unknown",
      ms(item?.age_ms),ms(item?.delay_ms),whole(item?.lost)?item.lost:"—"];
  });
  if(table.dataset.rows===JSON.stringify(rows))return;
  table.dataset.rows=JSON.stringify(rows);
  table.replaceChildren(...rows.map(values=>{
    const tr=document.createElement("tr");for(const x of values)tr.insertCell().textContent=x;return tr;
  }));
}

// Optical photos are display history. Never change state, received or control ownership here.
const photos=(()=>{
  const panel=$("runSheet"), slots=new Map(), limit=550;
  let feed=null,identity=null,clock=-1,timer,retry=0;
  const optical=m=>m.kind==="camera"&&["optical","optical-hd"].includes(m.camera_mode);
  function retire(slot){
    clearTimeout(slot.shown?.deadline);
    slot.shown?.figure.remove();
    slot.shown=null;
  }
  function clear(slot){
    if(slot.pending)slot.pending.removeAttribute("src");
    slot.pending=null;
    retire(slot);
  }
  function stop(){
    const old=feed;
    feed=null;identity=null;clock=-1;clearInterval(timer);
    slots.forEach(clear);slots.clear();
    old?.close();
  }
  function live(){
    return panel.matches(":popover-open")&&!document.hidden&&socket?.readyState===1&&
      state?.online&&!state.configuring&&!state.playback&&performance.now()-received<500;
  }
  function age(photo){
    return Math.max(photo.initial+performance.now()-photo.start,(clock-photo.capture)/1e6);
  }
  function paint(slot){
    const p=slot.shown;
    if(!p)return;
    const ms=age(p);
    if(ms>=limit){retire(slot);return}
    setText(p.caption,"Last delivered photo · Historical · display only · "+Math.floor(ms)+" ms old\n"+p.title);
  }
  function tick(){
    if(!live()||feed?.readyState>=2){stop();return}
    slots.forEach(paint);
  }
  function accept(ws,e){
    if(ws!==feed||ws.readyState!==1)return;
    if(!live()){stop();return}
    let p;
    try{p=JSON.parse(e.data)}catch{stop();return}
    const slot=slots.get(p?.id),v=activeReport(state);
    if(!slot||p.run!==v?.run||p.setup!==state.generation||p.epoch!==v.photo_clock[0]||
       p.generation!==v.photo_clock[1]||p.frame!==slot.frame||!whole(p.seq)||p.seq<=slot.seq)return;
    slot.seq=p.seq;
    const capture=Math.round(p.capture_s*1e9);
    if(![p.capture_s,p.arrival_s,p.delivered_s,p.elapsed_ms].every(Number.isFinite)||
       p.elapsed_ms<0||!whole(capture)||!whole(p.sim)||!whole(p.sent_ms)||!(p.capture_s<=p.arrival_s&&p.arrival_s<=p.delivered_s)||
       Math.round(p.delivered_s*1e9)>p.sim||p.sim<capture||p.sim-capture>=200000000||
       typeof p.jpeg!=="string"||!p.jpeg.length||p.jpeg.length>2000000){clear(slot);return}
    if(capture<=slot.capture)return;
    slot.capture=capture;
    const start=performance.now(),initial=Math.max((p.sim-capture)/1e6,p.elapsed_ms)+Math.max(0,Date.now()-p.sent_ms);
    const photo={start,initial,capture};
    if(age(photo)>=limit){clear(slot);return}
    const image=new Image();
    slot.pending?.removeAttribute("src");slot.pending=image;
    image.alt=p.id+" · last delivered photo";
    image.dataset.seq=String(p.seq);
    image.src="data:image/jpeg;base64,"+p.jpeg;
    image.decode().then(()=>{
      if(ws!==feed||ws.readyState!==1||slot.pending!==image)return;
      slot.pending=null;
      if(!live()){stop();return}
      if(age(photo)>=limit)return;
      const figure=document.createElement("figure"),caption=document.createElement("figcaption");
      figure.id="frame-"+p.id;figure.append(image,caption);
      const title=p.id+" #"+p.seq+" · captured "+num(p.capture_s,4)+" s · epoch "+p.epoch+" / gen "+p.generation;
      figure.className="deliveredPhoto";
      caption.title=p.run+" / setup "+p.setup+" / "+p.frame;
      if(slot.shown)slot.shown.figure.replaceWith(figure);
      else $("mountImages").append(figure);
      // Charge decode time to this exposure. Do not wait for the next caption tick.
      clearTimeout(slot.shown?.deadline);
      const remaining=limit-initial-(performance.now()-start);
      const deadline=setTimeout(()=>{if(slot.shown?.figure===figure)retire(slot)},remaining);
      slot.shown={...photo,figure,caption,title,deadline};
      paint(slot);
    }).catch(()=>{if(ws===feed&&slot.pending===image)clear(slot)});
  }
  function update(s,mounts){
    const cameras=mounts.filter(optical),v=activeReport(s),c=v?.photo_clock;
    if(!cameras.length||!live()||!whole(s.sim)||!whole(s.generation)||
       !Array.isArray(c)||c.length!==2||!c.every(whole)){stop();return}
    const key=JSON.stringify([v.run,s.generation,c,cameras]);
    if(key!==identity||s.sim<clock)stop();
    clock=s.sim;
    if(!feed&&performance.now()>=retry){
      identity=key;
      const ws=feed=new WebSocket((location.protocol==="https:"?"wss:":"ws:")+"//"+location.host+"/photos");
      for(const m of cameras)slots.set(m.id,{seq:-1,capture:-1,frame:m.role==="primary"?"subsea_cam":"sensor_"+m.id});
      ws.onmessage=e=>accept(ws,e);
      ws.onclose=ws.onerror=()=>{if(feed===ws){stop();retry=performance.now()+1000}};
      timer=setInterval(tick,25);
    }
    for(const [id,slot] of slots){
      const sample=Object.hasOwn(s.sensor_samples||{},id)?s.sensor_samples[id]:null;
      if(sample&&(!sample.valid||!sample.image||sample.epoch!==c[0]||sample.generation!==c[1])){
        if(whole(sample.seq))slot.seq=Math.max(slot.seq,sample.seq);
        clear(slot);
      }
    }
    tick();
  }
  panel.addEventListener("beforetoggle",e=>{if(e.newState==="closed")stop()});
  document.addEventListener("visibilitychange",()=>{if(document.hidden)stop()});
  return {update,stop,optical};
})();

function mountedReport(s){
  const mounts=s.setup?.sensor_mounts||[];
  $("mountReport").hidden=!mounts.length;
  const samples=s.sensor_samples||{};
  const byId=id=>Object.hasOwn(samples,id)?samples[id]:null;
  const images=$("mountImages"),run=activeReport(s)?.run;
  const visible=new Set();
  photos.update(s,mounts);
  for(const m of mounts){
    if(photos.optical(m)&&!s.playback){
      const key="frame-"+m.id;
      if($(key)?.classList.contains("deliveredPhoto"))visible.add(key);
      continue;
    }
    const sample=byId(m.id);
    if(!run||!sample?.image)continue;
    const key="frame-"+m.id;
    visible.add(key);
    let figure=$(key);
    if(!figure){
      figure=document.createElement("figure");figure.id=key;
      const caption=document.createElement("figcaption"),image=new Image();
      caption.textContent=image.alt=m.id+" · "+m.kind;
      image.onerror=()=>image.hidden=true;image.onload=()=>image.hidden=false;
      figure.append(image,caption);images.append(figure);
    }
    const url="/mounted.jpg?"+new URLSearchParams({run,id:m.id,epoch:sample.epoch,seq:sample.seq});
    const image=figure.firstChild;
    if(image.getAttribute("src")!==url)image.src=url;
  }
  for(const figure of [...images.children])if(!visible.has(figure.id))figure.remove();
  const format=x=>x==null?"—":typeof x==="number"?String(Number(x.toPrecision(6))):Array.isArray(x)?x.map(format).join(", "):String(x);
  function reading(key,value,units){
    if(key==="profile"&&value&&typeof value==="object"){
      return value.range_m+" m · "+value.hz+" Hz · "+value.fov_deg+"° · "+value.beams+" × "+value.bins;
    }
    const name=key.replace(/_(pa|rad_s|m_s2|m_s|m|grad)$/,"").replaceAll("_"," ");
    return name[0].toUpperCase()+name.slice(1)+"  "+format(value)+(units?.[key]?" "+units[key]:"");
  }
  show("mountSamples",mounts.map(m=>{
    const sample=byId(m.id), title=m.id+" · "+m.kind+" · "+m.role;
    if(photos.optical(m)&&!s.playback){
      const status=sample?(sample.valid?"Valid":"Invalid")+" #"+sample.seq+" · "+num(sample.capture_s,4)+
        " s · "+sample.values.width+" × "+sample.values.height+" px":"No current measurement";
      return title+" · "+(m.role==="primary"?"subsea_cam":"sensor_"+m.id)+"\n"+status;
    }
    if(!sample)return title+"\nWaiting for a current sample";
    const readings=Object.entries(sample.values).map(([k,x])=>reading(k,x,sample.units));
    return [title,(sample.valid?"Valid":"Invalid")+" · #"+sample.seq+" · "+num(sample.capture_s,4)+" s · "+sample.frame,...readings].join("\n");
  }).join("\n\n"));
}

// Drafts never replace the active setup until the normal, disarmed handoff.
const mounts=(()=>{
  const index=$("mountIndex"), id=$("mountId"), kind=$("mountKind"), role=$("mountRole");
  function vector(container,axes){
    return [...axes].map(axis=>{
      const label=document.createElement("label"), input=document.createElement("input");
      Object.assign(input,{type:"number",step:"any",required:true});
      label.append(axis,input);$(container).append(label);
      return input;
    });
  }
  const xyz=vector("mountPosition","XYZ"), quat=vector("mountRotation","WXYZ");
  let rows=[], original="[]", accepted=[], token=0, timer, importing=false;
  const label=(m,i)=>(i+1)+" · "+(m.id||"Unnamed")+" / "+m.kind;
  function status(text,error=false){
    show("mountStatus",text);
    $("mountStatus").classList.toggle("warn",error);
    $("saveMounts").disabled=!accepted;
    setupEditor();
  }
  function select(i){
    index.selectedIndex=i;
    const m=rows[i];
    $("mountFields").hidden=!m;
    if(!m)return;
    id.value=m.id;kind.value=m.kind;role.value=m.role;
    xyz.forEach((field,n)=>field.value=m.position_m[n]??"");
    quat.forEach((field,n)=>field.value=m.quaternion_wxyz[n]??"");
  }
  function list(i){
    show("mountCount",rows.length||"Factory");
    index.replaceChildren(...rows.map((m,n)=>new Option(label(m,n),n)));
    select(i);
  }
  function preview(candidate=rows,load=false){
    clearTimeout(timer);
    const preview=++token;
    importing=load;accepted=null;
    const setup={...setupDraft(),sensor_mounts:candidate};
    if(new Blob([JSON.stringify(setup)]).size>63000)return status("Layout too large for station setup.",true);
    status("Checking mounts…");
    timer=setTimeout(()=>send("preview_mounts",{preview,setup}),120);
  }
  function reply(packet){
    if(packet.preview!==token||draftGeneration!==state?.generation)return;
    if(packet.error)return status(packet.error,true);
    accepted=packet.sensor_mounts;
    if(importing){rows=structuredClone(accepted);list(0)}
    status(accepted.length?"Validated · "+accepted.map(m=>m.id).join(", "):"Using factory mounts.");
  }
  function reset(active){
    clearTimeout(timer);token++;
    rows=structuredClone(active||[]);original=JSON.stringify(rows);accepted=active||[];
    list(0);
    status(rows.length?"Current layout. Edit a sensor or add another.":"Using factory mounts.");
  }
  index.onchange=()=>select(index.selectedIndex);
  $("mountFields").oninput=e=>{
    if(e.target===index)return;
    const i=index.selectedIndex;
    // Keep optical settings imported through the sensor layout on pose edits.
    rows[i]={...(kind.value==="camera"?rows[i]:{}),id:id.value,kind:kind.value,role:role.value,
      position_m:xyz.map(x=>x.valueAsNumber),quaternion_wxyz:quat.map(x=>x.valueAsNumber)};
    index.options[i].textContent=label(rows[i],i);
    preview();
  };
  $("addMount").onclick=()=>{
    let n=1;while(rows.some(m=>m.id==="device_"+n))n++;
    rows.push({id:"device_"+n,kind:"imu",role:"auxiliary",position_m:[0,0,0],quaternion_wxyz:[1,0,0,0]});
    list(rows.length-1);preview();id.select();
  };
  $("deleteMount").onclick=()=>{
    const i=index.selectedIndex;
    rows.splice(i,1);list(Math.min(i,rows.length-1));preview();
  };
  $("loadMounts").onclick=()=>$("mountFile").click();
  $("mountFile").onchange=async e=>{
    const file=e.target.files[0];e.target.value="";
    if(!file)return;
    const attempt=++token;
    clearTimeout(timer);accepted=null;
    if(file.size>65536)return status("Choose a JSON file up to 64 KiB.",true);
    status("Reading JSON…");
    try{
      const data=JSON.parse(new TextDecoder("utf-8",{fatal:true}).decode(await file.arrayBuffer()));
      if(attempt===token)preview(data,true);
    }catch{if(attempt===token)status("Choose a valid UTF-8 JSON list.",true)}
  };
  $("saveMounts").onclick=()=>{
    if(!accepted)return;
    const link=document.createElement("a");
    link.href=URL.createObjectURL(new Blob([JSON.stringify(accepted)+"\n"],{type:"application/json"}));
    link.download="sensor-layout.json";link.click();setTimeout(()=>URL.revokeObjectURL(link.href),1000);
  };
  return {reset,reply,check:()=>{if(rows.length)preview()},get valid(){return !!accepted},
    get changed(){return JSON.stringify(accepted)!==original},get value(){return accepted}};
})();

function setupDraft(){return Object.fromEntries(Object.entries(setupFields).map(([k,v])=>[k,k==="dvl"?v.value==="true":v.value]))}
const flowFields=["currentE","currentN","currentU"].map($);
function runtimeDraft(){
  if(!state?.runtime_options)return null;
  const device=$("setupDevice").value;
  const runtime={device,fixture:$("setupFixture").value,seed:$("setupSeed").valueAsNumber};
  if(!$("currentSettings").hidden)runtime.current=flowFields.map(field=>field.valueAsNumber);
  if(setupFields.sonar.value==="echo"&&!$("echoSettings").hidden){
    runtime.echo_range_m=$("echoRange").valueAsNumber;
    runtime.echo_hz=$("echoHz").valueAsNumber;
  }
  return runtime;
}
function setupChanged(){
  const draft=setupDraft();
  return Object.keys(draft).some(key=>draft[key]!==state?.setup?.[key])||
    Object.entries(visualRequest(draft)||{}).some(([key,value])=>activeReport(state)?.[key]!==value)||
    Object.entries(runtimeDraft()||{}).some(([key,value])=>Array.isArray(value)?
      value.some((component,i)=>component!==state.runtime_options[key]?.[i]):state.runtime_options[key]!==value);
}
function setupEditor(){
  const scout=setupFields.vehicle.value==="scout";
  for(const option of setupFields.tool.options)option.disabled=scout&&option.value!=="none";
  if(scout)setupFields.tool.value="none";
  const preview="/maps/"+encodeURIComponent(setupFields.world.value)+".jpg";
  if($("mapPreview").getAttribute("src")!==preview)$("mapPreview").src=preview;
  const draft=setupDraft();
  const ext=activeReport(state),supported=ext?.capabilities?.request===true;
  $("echoRequest").hidden=draft.sonar!=="echo";$("jawRequest").hidden=draft.tool==="none";
  $("tiltChoice").disabled=$("jawChoice").disabled=!supported;
  $("echoRequest").hidden ||= !!mounts.value?.some(m=>m.kind==="echo"&&m.role==="primary");
  const notes=[];
  if(draft.sonar==="echo"&&!supported){
    $("tiltChoice").value=String(legacyTilt(draft.world));
    notes.push("Legacy mount follows map · "+legacyTilt(draft.world)+"° down.");
  }
  if(draft.tool!=="none"&&!supported){
    $("jawChoice").selectedIndex=-1;
    notes.push("Newton R3 · contact quality unreported. Asset requests unavailable.");
  }
  if(supported&&draft.tool!=="none")notes.push("Newton R3 · "+($("jawChoice").value==="precise"?"Precise jaw contact":"Contact proxy"));
  show("assetRequest",notes.join(" "));$("assetRequest").hidden=!notes.length;
  const fixture=$("setupFixture").value;
  $("echoSettings").hidden=draft.sonar!=="echo"||!Number.isFinite(state?.runtime_options?.echo_range_m);
  const runtime=runtimeDraft();
  const current=runtime?.current;
  if(current)show("currentSummary",current.map(x=>num(x,2)).join(" / "));
  const span=runtime?.echo_range_m, rate=runtime?.echo_hz;
  const issue=current?.some(x=>!Number.isFinite(x)||Math.abs(x)>3)?"Enter current components from −3 to 3 m/s.":
    span!==undefined&&!(span>.2&&span<=200)?"ECHO range must exceed 0.2 m and be at most 200 m.":
    rate!==undefined&&!(rate>0&&rate<=25&&2*span*rate<=1500)?"Choose a positive ECHO rate up to "+(Math.floor(Math.min(25,750/span)*1000)/1000)+" Hz for this range.":
    fixture==="lift"&&(draft.world!=="pool"||draft.tool==="none")?"Lift requires Pool and a gripper or arm.":
    ["valve","inspection"].includes(fixture)&&(draft.world!=="pipeline"||draft.tool!=="arm")?"Select Pipeline and the 4-axis arm"+(fixture==="inspection"?" with ECHO.":"."):
    fixture==="inspection"&&draft.sonar!=="echo"?"Inspection requires ECHO imaging sonar.":"";
  const unavailable=state?.assembly_supported===false;
  const frame={standard:"VECTORED",heavy:"VECTORED_6DOF",scout:"SIMPLEROV_3"}[draft.vehicle];
  show("setupMessage",issue||(unavailable?"Select CPU or CUDA for Newton SolverMuJoCo.":
    frame+" · "+(scout?"No lateral thrust. ":"")+"Apply resets the pose and restarts ArduSub disarmed."));
  const locked=performance.now()-received>=250||!mayControl(state)||!state?.setup_allowed||
    state?.configuring||draftGeneration!==state?.generation;
  const changed=setupChanged()||mounts.changed;
  $("applySetup").disabled=!!issue||unavailable||locked||!changed||!mounts.valid||!$("setupSeed").checkValidity();
  $("resetSimulation").disabled=locked||!state?.runtime_options||changed;
}
[...Object.values(setupFields),$("tiltChoice"),$("jawChoice"),$("setupDevice"),$("setupFixture")].forEach(field=>field.onchange=setupEditor);
for(const field of [setupFields.sonar,setupFields.dvl])field.addEventListener("change",mounts.check);
for(const input of [$("setupSeed"),$("echoRange"),$("echoHz"),...flowFields])input.oninput=setupEditor;
$("zeroCurrent").onclick=()=>{for(const input of flowFields)input.value="0";setupEditor()};
setupPicker.addEventListener("beforetoggle",e=>{
 if(e.newState!=="open"||!state?.setup)return;
 for(const [key,field] of Object.entries(setupFields))field.value=String(state.setup[key]);
 const ext=activeReport(state);
 $("tiltChoice").value=ext?.echo_tilt_deg===20?"20":"5";
 $("jawChoice").value=ext?.quality==="precise"?"precise":"proxy";
 const r=state.runtime_options;
 $("currentSettings").hidden=!Array.isArray(r?.current);
 if(!$("currentSettings").hidden)flowFields.forEach((field,i)=>field.value=r.current[i]);
 $("echoRange").value=r?.echo_range_m??"";
 $("echoHz").value=r?.echo_hz??"";
 for(const field of ["setupDevice","setupSeed","setupFixture"])$(field).parentElement.hidden=!r;
 if(r){
   $("setupDevice").value=r.device;
   $("setupFixture").value=r.fixture;
   $("setupSeed").value=String(r.seed);
 }
 draftGeneration=state.generation;mounts.reset(state.setup.sensor_mounts);
});
$("applySetup").onclick=()=>{
  if($("applySetup").disabled)return;
  const setup=setupDraft(),request=visualRequest(setup),runtime=runtimeDraft();
  if(mounts.changed)setup.sensor_mounts=mounts.value;
  send("configure",{setup,generation:draftGeneration,...(request?{visual_request:request}:{}),...(runtime?{runtime}:{})});
  setupPicker.hidePopover();
};
$("resetSimulation").onclick=()=>{
  if($("resetSimulation").disabled)return;
  send("reset",{generation:draftGeneration});
  setupPicker.hidePopover();
};
const joints=[[-68,68],[-57,57],[-80,80],[-171,171]].map(([min,max],i)=>{
 const label=document.createElement("label"), title=document.createElement("span"), current=document.createElement("small"), target=document.createElement("output");
 title.textContent=["Yaw", "Shoulder", "Elbow", "Roll"][i];current.textContent="Current —";
 const input=document.createElement("input");Object.assign(input,{type:"range",min,max,value:0,step:1});
 target.textContent="Target 0°";input.oninput=()=>{toolDraftDirty=true;target.textContent="Target "+input.value+"°";updateTool(state,manual)};
 label.append(title,current,input,target);$("toolJoints").append(label);return {input,current,target};
});
function toolCommand(pwm=1500,values=null){if(manual&&mayControl(state)&&performance.now()-received<500)send("tool",{joints:values,pwm})}
$("toolSend").onclick=()=>{if(!jawActive&&!$("toolSend").disabled){awaitedJoints=joints.map(j=>Number(j.input.value));armSettled=false;previousTool=null;toolCommand(1500,awaitedJoints);toolDraftDirty=false;updateTool(state,manual)}};
function releaseJaw(){
 clearInterval(jawTimer);jawTimer=null;
 if(jawActive){jawActive=false;jawOwner=null;toolCommand(1500);updateTool(state,manual)}
}
function holdJaw(id,pwm){
 if(jawActive||!manual||$(id).disabled||!mayControl(state)||performance.now()-received>=250)return;
 jawActive=true;jawOwner=id;updateTool(state,manual);toolCommand(pwm);
 jawTimer=setInterval(()=>{
   if(!manual||performance.now()-received>=250||!mayControl(state)){releaseJaw();return}
   toolCommand(pwm);
 },100);
}
for(const [id,pwm] of [["jawClose",1100],["jawOpen",1900]]){
 const button=$(id);
 button.onpointerdown=e=>{if(button.disabled||jawActive||e.button!==0)return;e.preventDefault();button.setPointerCapture(e.pointerId);holdJaw(id,pwm)};
 button.onpointerup=button.onpointercancel=button.onlostpointercapture=()=>{if(jawOwner===id)releaseJaw()};
 button.onkeydown=e=>{if((e.key===" "||e.key==="Enter")&&!e.repeat&&!button.disabled){e.preventDefault();holdJaw(id,pwm)}};
 button.onkeyup=e=>{if(jawOwner===id&&[" ","Enter"].includes(e.key))releaseJaw()};
 button.onblur=()=>{if(jawOwner===id&&!button.matches(":active"))releaseJaw()};
}
$("toolControls").addEventListener("toggle",e=>{if(e.newState==="closed"){releaseJaw();toolDraftDirty=false}});

if(vehicle){
  document.title="UUV-SIM · "+vehicle.name;
  document.querySelector(".vehicle").textContent=vehicle.name;
  document.querySelector(".calibration-link").hidden=true;
  document.querySelector("nav").hidden=true;
  $("scan").parentElement.hidden=$("sonar").hidden=true;
  show("motorType",vehicle.channels.length+" thrusters");
}
let commandId=0, socket, state, received=-Infinity, manual=false, pending=false, paused=null;
let seconds=10, cursor=null, raf=0, display3;
function send(action, more={}) {
  if(socket?.readyState===1 && state) {
    const v=activeReport(state);
    const identity=v?{run:v.run,generation:state.generation,seq:v.seq}:{};
    socket.send(JSON.stringify({action,stamp:state.stamp,...identity,command_id:++commandId,...more}));
  }
}
function connect() {
  const ws=socket=new WebSocket((location.protocol==="https:"?"wss:":"ws:")+"//"+location.host+"/control");
  socket.onclose=()=>{
    if(ws!==socket)return;
    received=-Infinity;resetRun();state=null;requireReady=true;
    currentRun=null;lastSeq=-1;previousRuns.clear();
    update();
    setTimeout(connect,1200);
  };
  socket.onmessage=e=>{
    if(ws!==socket)return;
    let packet;try{packet=JSON.parse(e.data)}catch{return}
    if(whole(packet?.preview)){mounts.reply(packet);return}
    if(!packet||!Number.isFinite(packet.stamp)||!acceptReport(packet))return;
    state=packet;
    received=performance.now();
    // Acknowledge each fresh mission frame before expensive view or graph work.
    if(!document.hidden&&state.mine&&state.mission?.active)send("mission_keep");
    update();
    record(state);
  };
}
const axes=[0,0,0,0], pads=["left","right"];
const held=new Map();
function values(){
  const pct=i=>Math.round(axes[i]*Number($("gain").value))+"%";
  show("leftValue","Yaw "+pct(3)+"  ·  Heave "+pct(2));
  show("rightValue",(state?.setup?.vehicle==="scout"?"":"Sway "+pct(1)+"  ·  ")+"Surge "+pct(0));
}
function transmit() {
  if(manual)send("sticks",{axes:axes.map((v,i)=>state?.setup?.vehicle==="scout"&&i===1?0:Math.max(-1,Math.min(1,v*Number($("gain").value)/100)))});
}
function center(id){
  const el=$(id), pointer=held.get(id);
  held.delete(id);
  if(pointer!==undefined && el.hasPointerCapture(pointer))el.releasePointerCapture(pointer);
  el.firstElementChild.style.transform="translate(-50%,-50%)";
  if(id==="left")axes[2]=axes[3]=0;
  else axes[0]=axes[1]=0;
  values();
}
function neutral(){
  pads.forEach(center);
  transmit();
}
function stop(){
  releaseJaw();neutral();
  send("Stop");
}
function deactivate(){
  if(manual || (state?.mine && (state?.manual || state?.mission?.active)) || pending)stop();
}
for(const id of pads){
  const el=$(id);
  function move(e){
    if(!manual || held.get(id)!==e.pointerId)return;
    const r=el.getBoundingClientRect(), radius=r.width*.385;
    let x=(e.clientX-r.left-r.width/2)/radius, y=(r.top+r.height/2-e.clientY)/radius;
    if(id==="right"&&state?.setup?.vehicle==="scout")x=0;
    const norm=Math.max(1,Math.hypot(x,y));
    x/=norm;y/=norm;
    const axis=v=>Math.sign(v)*Math.max(0,(Math.abs(v)-.055)/.945);
    if(id==="left"){axes[2]=axis(y);axes[3]=axis(x)}
    else {axes[0]=axis(y);axes[1]=axis(x)}
    el.firstElementChild.style.transform="translate(-50%,-50%) translate("+x*radius+"px,"+(-y*radius)+"px)";
    values();
  }
  el.onpointerdown=e=>{
    if(!manual || held.has(id) || e.button!==0 || state?.mode_pending || modeRequest)return;
    e.preventDefault();
    el.setPointerCapture(e.pointerId);
    held.set(id,e.pointerId);
    move(e);transmit();
  };
  el.onpointermove=move;
  el.onpointerup=el.onpointercancel=el.onlostpointercapture=e=>{
    if(held.get(id)===e.pointerId){center(id);transmit()}
  };
  el.oncontextmenu=e=>e.preventDefault();
}
$("gain").oninput=()=>{show("gainValue",$("gain").value+"%");values()};
$("arm").onclick=()=>{
  if(manual){neutral();return}
  pending=true;send("Manual");
};
$("missionStart").onclick=()=>{
  if($("missionStart").disabled)return;
  releaseJaw();neutral();
  send("mission_start",{mission:$("missionKind").value});
  $("missionPicker").hidePopover();
};
$("missionManual").onclick=()=>{
  if($("missionManual").disabled)return;
  send("mission_manual");$("missionPicker").hidePopover();
};
function updateMission(s,fresh,changing){
  const m=s.mission, running=!!m?.active, mine=s.mine&&fresh&&s.online&&s.armed;
  const ready=mine&&s.enabled&&!changing&&s.missions_allowed&&["MANUAL","STABILIZE"].includes(s.flight_mode);
  $("missionButton").hidden=!m?.available;
  show("missionButton",running?"Mission · "+num(m.elapsed_s,1)+" s":"Mission");
  const picker=$("missionKind"),fixture=s.runtime_options?.fixture;
  const name=({inspection:"Pipeline inspection",valve:"Pipeline valve",lift:"Pool lift",survey:"Survey"})[fixture];
  picker.options[0].disabled=!name;
  if(!name&&picker.value==="reference"&&s.setup)picker.value="survey";
  setText(picker.options[0],"Full · "+(name||"Unavailable"));
  picker.disabled=running;
  const full=picker.value==="reference",blocked=full&&s.flight_mode!=="MANUAL";
  $("missionStart").disabled=!ready||running||jawActive||blocked;
  $("missionManual").disabled=!running||!mine;
  show("missionNote",running?(mine?"Guidance active. Return to manual or stop and disarm.":"Observing a live mission."):
    m?.error||(!mine?"Start control, then hand over this vehicle. Configure changes the full mission and resets the simulation.":
    blocked?"Select MANUAL flight mode for the full mission.":
    !ready?"Choose MANUAL or STABILIZE and wait for fresh instruments.":
    full?"Starts at the current pose. Automatically disarms on completion or failure.":
    "Uses the current pose and pressure. Stops and disarms after 6 seconds."));
  const result=m?.score||m?.observation;
  const detail=[m?.name==="reference"?name:m?.name,running?m?.stage:m?.reason,
    running&&Array.isArray(m?.goal)&&m.goal.length===3?"Target XYZ "+m.goal.map(value=>num(value,2)).join(", ")+" m":"",Number.isFinite(result?.coverage)?Math.round(result.coverage*100)+"% coverage":"",
    Array.isArray(result?.targets)?"Detections "+result.targets.length:"",
    Array.isArray(result?.detections_m)?"Detections "+result.detections_m.length:"",
    Number.isFinite(result?.angle_deg)?num(result.angle_deg,1)+"° valve":"",
    m?.success===false?"Failed":m?.success===true?"Completed":"",m?.error].filter(Boolean).join(" · ");
  $("missionProgress").hidden=!detail;
  show("missionProgress",detail);
  $("missionProgress").classList.toggle("warn",m?.success===false||!!m?.error);
  $("recordButton").hidden=s.recording==null||!!s.saved;
  $("recordButton").disabled=!fresh||!s.online||!s.record_allowed||s.configuring||s.record_pending||s.saving||!!s.record_error;
  $("recordButton").classList.toggle("recording",!!s.recording);
  show("recordButton",s.record_error?"Save failed":s.saving?"Saving…":s.record_pending?"Starting…":s.recording?"Stop recording":"Record");
  $("replayButton").hidden=!s.saved;
  $("replayButton").disabled=!fresh||!s.setup_allowed||s.configuring;
}
$("recordButton").onclick=()=>send(state.recording?"record_stop":"record_start");
$("replayButton").onclick=()=>send("replay_open");
$("stop").onclick=$("stopTest").onclick=stop;
document.addEventListener("keydown",e=>{if(e.key==="Escape")stop()});
window.addEventListener("pagehide",deactivate);
window.addEventListener("blur",()=>{
  releaseJaw();neutral();
  // Clicking the embedded 3D orbit view focuses its child document.
  setTimeout(()=>{if(!document.hasFocus())deactivate()},0);
});
document.addEventListener("visibilitychange",()=>{if(document.hidden)deactivate()});
setInterval(()=>{
  const gap=performance.now()-received;
  if(gap>250 && manual) neutral();
  if(gap>=250)$("applySetup").disabled=true;
  if(gap>=250 && openedMode)$("setMode").disabled=true;
  if(gap>500)update();
  else if(!document.hidden && gap<250){
    if(manual)transmit();
  }
},50);
// Changing the pilot tab never changes the FCU. Only Set mode submits a command.
const modePicker=$("modePicker"), modeButton=$("flightMode");
const modeChoices=$$("#modePicker input");
let modeRequest=null, openedMode=null, noReplyUntil=0;
function positionModes(){
  if(!openedMode)return;
  const r=modeButton.getBoundingClientRect(), first=document.querySelector("header").getBoundingClientRect().bottom+6;
  modePicker.style.maxHeight=Math.max(0,innerHeight-first-8)+"px";
  modePicker.style.left=Math.max(8,Math.min(r.right,innerWidth-8)-modePicker.offsetWidth)+"px";
  modePicker.style.top=Math.max(first,Math.min(innerHeight-8,r.top-6)-modePicker.offsetHeight)+"px";
}
modePicker.addEventListener("beforetoggle",e=>{
  openedMode=e.newState==="open"?state.flight_mode:null;
  if(!openedMode)return;
  for(const choice of modeChoices)choice.checked=choice.value===openedMode;
  $("setMode").disabled=true;
});
modePicker.addEventListener("toggle",positionModes);
window.addEventListener("resize",positionModes);
window.addEventListener("scroll",positionModes,{passive:true});
function syncModeChoice(){
  const mode=modeChoices.find(c=>c.checked)?.value;
  $("setMode").disabled=modeButton.disabled || !mode || mode===openedMode || performance.now()-received>=250;
}
modePicker.onchange=syncModeChoice;
$("setMode").onclick=()=>{
  const mode=modeChoices.find(c=>c.checked)?.value;
  if(!mode || mode===state?.flight_mode || modeButton.disabled || held.size || performance.now()-received>=250)return;
  modePicker.hidePopover();
  neutral();
  noReplyUntil=0;
  modeRequest={mode,at:performance.now(),stamp:state.stamp};
  send("set_mode",{mode});
  update();
};
function updateModes(s,ready,active){
  if(state)modeButton.hidden=!("flight_mode" in state);
  const now=performance.now();
  if(modeRequest){
    if(!s.online || s.mode_pending || s.mode_stamp>=modeRequest.stamp || s.flight_mode===modeRequest.mode){
      modeRequest=null;
    }else if(now-modeRequest.at>1500){
      noReplyUntil=now+4000;
      modeRequest=null;
    }
  }
  const target=s.mode_pending||modeRequest?.mode;
  const current=s.online && s.flight_mode || "—";
  show("currentMode",current);
  show("modeActive",s.online && s.flight_mode?"Current · "+current:"Waiting for telemetry");
  modeButton.disabled=!(ready||active) || !s.enabled || !s.flight_mode || !!target || !!held.size;
  modeButton.title=held.size?"Center both sticks to change mode":"ArduSub flight mode reported by the autopilot";
  // Keep the draft through a delayed frame. Never submit it against another mode or operator.
  if(openedMode){
    if(s.online && (s.flight_mode!==openedMode || !(ready||active) || target))modePicker.hidePopover();
    else syncModeChoice();
  }
  const error=now<noReplyUntil?"No reply to mode request":s.mode_error;
  for(const id of ["hint","testStatus"])$(id).classList.toggle("mode-error",!!error&&!target&&(ready||active));
  if(ready||active)return target?"Waiting for "+target+"…":error;
}

const moves=["Forward","Reverse","Left","Right","Up","Down","Yaw L","Yaw R","Roll L","Roll R"];
for(const id of moves){
  const b=document.createElement("button");b.textContent=id;b.disabled=true;
  b.onclick=()=>send(id);$("moves").append(b);
}
$("all").onclick=()=>send("Test all");
function testTab(test){
  $("manual").hidden=test;$("auto").hidden=!test;
  $("stop").hidden=test;$("stopTest").hidden=!test;
  selectButton($("manualTab"),!test);
  selectButton($("testTab"),test);
}
$("manualTab").onclick=()=>testTab(false);
$("testTab").onclick=()=>testTab(true);
function switchView(is3D,camera=false){
  if((is3D===display3&&cameraOpen===camera)||is3D&&!hasPool)return;
  cameraOpen=camera;
  $("opticalPanel").hidden=$("opticalLight").hidden=!camera;
  $("observerBar").hidden=!is3D;
  $("scene").classList.toggle("tinted",is3D&&$("waterGrade").checked);
  selectButton($("viewCamera"),camera);
  if(camera)paintCamera(performance.now()-received<500&&state||{});else resetFrame();
  display3=is3D;
  selectButton($("view3"),is3D);selectButton($("view2"),!is3D&&!camera);
  $("views").hidden=!is3D;$("gauges").hidden=is3D||camera;
  $("loading").hidden=!is3D;
  if(is3D){
    const frame=document.createElement("iframe");
    frame.title="Viser · "+(vehicle?.name||"BlueROV2");frame.src="/scene?hideViserLogo&darkMode";
    frame.addEventListener("load",()=>{
      frame.contentWindow.addEventListener("keydown",e=>{if(e.key==="Escape")stop()});
    });
    $("scene").append(frame);
  }else{
    $("scene").querySelector("iframe")?.remove();
  }
  if(vehicle&&hasPool)localStorage.setItem("uuv-view",is3D?"3":"2");
  drawSoon();
}
$("viewCamera").onclick=()=>switchView(false,true);
$("cameraLamps").onchange=$("waterProfile").onchange=$("cameraSource").onchange=$("waterMode").onchange=()=>{resetFrame();update()};
$("waterGrade").onchange=()=>$("scene").classList.toggle("tinted",display3&&$("waterGrade").checked);
for(const [id,kind] of [["rgbMode","rgb"],["depthMode","depth"]])$(id).onclick=()=>{selectedKind=kind;update()};
$("runSheet").ontoggle=()=>update();
$("view3").onclick=()=>switchView(true);
$("view2").onclick=()=>switchView(false);
$$("[data-camera]").forEach(b=>b.onclick=()=>send(b.dataset.camera));
$("trail").onclick=()=>send("trail",{value:!state?.trail});

let rows=[];
function buildRows(channels){ $("rows").replaceChildren(); rows=channels.map((label,i)=>{
  const row=document.createElement("div");row.className="row";
  row.innerHTML="<span>T"+(i+1)+"<em></em></span><span class='track'><i></i></span><span>—</span><span>—</span>";
  row.querySelector("em").textContent=label;
  row.title=vehicle||channels.length!==6?label:["Front right","Front left","Rear right","Rear left","Vertical right","Vertical left"][i];
  $("rows").append(row);return row;
});}
buildRows(vehicle?.channels||["FR","FL","RR","RL","VR","VL"]);
const engineNames={"newton-mujoco":"SolverMuJoCo"};
function deviceName(s){
  if(s.device==="cpu")return "CPU";
  if(s.device!=="cuda")return "—";
  return "GPU · CUDA"+(s.cuda_graph===true?" Graph":s.cuda_graph===false?" Plain":"");
}
function simTime(ns){
  if(!Number.isFinite(ns))return "--:--:--";
  const t=Math.floor(ns/1e9);
  return [Math.floor(t/3600),Math.floor(t/60)%60,t%60].map(v=>String(v).padStart(2,"0")).join(":");
}
// Null sensor components must stay missing through unit conversions.
const degrees=(value,sign=1)=>Number.isFinite(value)?sign*value*180/Math.PI:null;
const pressureKPa=s=>Number.isFinite(s.pressure)?s.pressure/1000:null;
const velocity=s=>Array.isArray(s.frd)&&s.frd.length===3&&s.frd.every(Number.isFinite)?s.frd:null;
function unavailable(s){
  // Both update and the canvas pass use an empty panel after the telemetry timeout.
  return s!==state && state ? "Stale" : "No data";
}
function measure(id,text,s){
  const node=$(id), unit=node.nextElementSibling, missing=text==="—";
  if(!unit.dataset.unit)unit.dataset.unit=unit.textContent;
  setText(node,text);
  setText(unit,missing?unavailable(s):unit.dataset.unit);
  node.parentElement.classList.toggle("missing",missing);
}
const controls=$$("#moves button,#all");
function clearSeries(){
  for(const c of charts){c.samples.length=0;c.last=null}
  if(paused)freeze();
  cursor=null;
  clearEcho();
}
function clearEcho(){
  for(const id of ["echoImage","echoLarge"])$(id).removeAttribute("src");
  show("echoStatus","Waiting for ECHO");show("echoProfile","Waiting for ECHO");
  echoSequence=null;
}
function echoSource(s){
  let src="/echo.jpg?run="+s.generation+"&seq="+s.echo_seq;
  const gain=Number($("echoGain").value),filter=$("echoFilter").checked,mono=$("echoMono").checked;
  if(gain!==8||filter||mono)src+="&gain="+gain+(filter?"&floor=-42":"")+"&mono="+Number(mono);
  return src;
}
function echoLabels(profile){
  const part=(key,unit)=>Number.isFinite(profile?.[key])?profile[key]+unit:"";
  const short=[part("range_m"," m"),part("fov_deg","°")].filter(Boolean).join(" · ");
  const dimensions=whole(profile?.beams)&&whole(profile?.bins)?profile.beams+" × "+profile.bins:"";
  const detail=[short,part("hz"," Hz"),part("frequency_khz"," kHz"),dimensions].filter(Boolean).join(" · ");
  show("echoStatus",short||"Profile unavailable");
  show("echoProfile",detail||"Profile unavailable");
}
$("echoGain").oninput=()=>{
  const gain=Number($("echoGain").value);
  show("echoGainValue",(gain>0?"+":"")+gain+" dB");
};
for(const id of ["echoGain","echoFilter","echoMono"])$(id).onchange=()=>{
  clearEcho();update();
};
function syncSetup(s){
  const config=s.setup, scout=config.vehicle==="scout", echo=config.sonar==="echo";
  if(setupGeneration!==s.generation){
    const prior=setupGeneration;
    setupGeneration=s.generation;
    clearSeries();
    if(setupPicker.matches(":popover-open"))setupPicker.hidePopover();
    if($("toolControls").matches(":popover-open"))$("toolControls").hidePopover();
    if(prior!==null){
      const frame=document.querySelector("#scene iframe");
      if(frame)frame.src=frame.src;
      testTab(false);
    }
    toolDraftDirty=false;
    buildRows(channelsOK(s)?s.channels:[]);
    const title=document.createElement("span"),detail=document.createElement("small");
    title.textContent=({standard:"BlueROV2 Standard",heavy:"BlueROV2 Heavy",scout:"Scout AUV"})[config.vehicle];
    detail.textContent=[...setupFields.world.options].find(o=>o.value===config.world)?.textContent;
    document.querySelector(".vehicle").replaceChildren(title,detail);
    document.title="UUV-SIM · "+title.textContent+" · "+detail.textContent;
    sensorCount=2+Number(config.dvl)+Number(config.sonar!=="off");
    $("toolButton").hidden=$("toolView").hidden=config.tool==="none";
    $("toolJoints").hidden=$("toolSend").hidden=config.tool!=="arm";
    show("toolButton",config.tool==="gripper"?"Gripper":"Manipulator");
    show("toolTitle",config.tool==="gripper"?"Newton gripper":"4-axis arm + Newton");
    for(const id of ["dvlGauge","dvlSpeed","dvlAlt","dvlReadings"])$(id).hidden=!config.dvl;
    charts[0].canvas.closest(".chart").hidden=!config.dvl;
    $("right").classList.toggle("no-sway",scout);
    $("right").title=scout?"Scout has no lateral thruster.":"";
    $("right").setAttribute("aria-label",scout?"Surge":"Surge and sway");
    $("scan").parentElement.hidden=config.sonar!=="ping360";
    $("echoPanel").hidden=$("echoTab").hidden=!echo;
    show("trendsTab",echo?"Trends":"Sensor trends");
    const stats=document.querySelector(".stats");
    stats.classList.toggle("sparse",!config.dvl);
    stats.style.setProperty("--count","2");
    $("gauges").classList.toggle("sparse",sensorCount<4);
    $("gauges").style.setProperty("--count",String(sensorCount-1));
    setText(document.querySelector('[data-camera="Pool"]'),config.world==="pool"?"Pool":"Map");
    sensorTab(echo&&display3?"echo":"trends");
    values();
  }
  // PWM can arrive after the setup frame or disappear while the link recovers.
  const motors=document.querySelector(".motors");
  const allocated=config.vehicle!=="standard"&&!s.mixer;
  const label=allocated?" thrusters · allocated":s.mixer?" thrusters · "+s.mixer:" × T200";
  const valid=channelsOK(s);
  if(valid&&rows.length!==s.channels.length)buildRows(s.channels);
  if(!valid&&rows.length)buildRows([]);
  show("motorType",valid?s.channels.length+label:"Invalid motor channels");
  $("motorType").classList.toggle("warn",!valid);
  motors.classList.toggle("reallocated",allocated);
  motors.querySelector(".power").hidden=s.generation>0&&s.power==null;
  if(echo && s.online&&!s.configuring&&whole(s.echo_seq)&&(echoSequence===null||s.echo_seq>echoSequence||s.playback&&s.echo_seq!==echoSequence)){
    echoSequence=s.echo_seq;
    $("echoImage").src=$("echoLarge").src=echoSource(s);
    echoLabels(s.echo?.profile);
  }else if(echo&&(!s.online||s.configuring||s.echo_seq==null)&&echoSequence!=null)clearEcho();
  if(setupPicker.matches(":popover-open"))setupEditor();
}
function foldMargin(s){
  const limit=Number.isFinite(s.arm_min_fold_rad)?s.arm_min_fold_rad:-2;
  return Number(joints[1].input.value)+Number(joints[2].input.value)-limit*180/Math.PI;
}
function updateTool(s,active){
  const hasArm=s.setup?.tool==="arm", live=active&&s.tool_state&&!s.mode_pending&&!modeRequest;
  const margin=hasArm?foldMargin(s):0;
  const unsafe=live&&toolDraftDirty&&margin<0;
  $("toolSend").disabled=!live||!hasArm||!toolDraftDirty||unsafe||jawActive||s.tool_state?.pwm!==1500;
  for(const id of ["jawOpen","jawClose"])$(id).disabled=!live||(jawActive?id!==jawOwner:(hasArm&&!armSettled)||s.tool_state?.pwm!==1500);
  if(!live){releaseJaw();toolDraftDirty=false}
  if(!$("toolControls").matches(":popover-open"))return;
  $("toolHint").classList.toggle("clearance-warning",!!unsafe);
  for(const i of [1,2])joints[i].input.setAttribute("aria-invalid",String(!!unsafe));
  const hint=jawActive?"Release the jaw control before moving the arm.":hasArm&&!armSettled?"Waiting for joint feedback to settle.":hasArm?"Apply joint targets or hold a gripper button.":"Hold a button to move the jaws.";
  show("toolHint",unsafe?"Hull clearance · Increase shoulder or elbow by "+Math.ceil(-margin)+"°."
    :s.playback?"Recorded manipulator state.":live?hint:"Start control to move the tool.");
  const contact=s.tool_state?.grip_n;
  show("jawContact","Contact "+(Number.isFinite(contact)?num(contact,1)+" N":"—"));
  const aperture=s.tool_state?.aperture_mm;
  show("toolAperture","Gap "+(Number.isFinite(aperture)?num(aperture,1)+" mm":"—"));
  joints.forEach((j,i)=>{
    const angle=s.tool_state?.joints?.[i],target=s.tool_state?.targets?.[i]??angle;
    j.input.disabled=!live||jawActive;
    setText(j.current,"Current "+(Number.isFinite(angle)?num(angle,1)+"°":"—"));
    if(!toolDraftDirty&&Number.isFinite(target)){
      j.input.value=target;
      setText(j.target,"Target "+num(target,1)+"°");
    }
  });
}
let scrubbing=false,seekId=null;
$("replayRate").onchange=e=>send("replay_rate",{value:Number(e.target.value)});
$("replayPlay").onclick=()=>send("replay_play",{value:!state.playback.playing});
$("replayExit").onclick=()=>send("replay_exit");
$("replaySeek").oninput=()=>{scrubbing=true};
$("replaySeek").onchange=e=>{
  scrubbing=false;
  const {start,end}=state.playback;
  send("replay_seek",{value:Math.max(start,Math.min(end,e.target.valueAsNumber))});
};
$("replaySeek").onblur=()=>{scrubbing=false};
for(const key of ["chase","valve"])$(key+"Replay").onclick=()=>{
  $("runSheet").hidePopover();send("replay_open",{source:key});
};
function playbackDisplay(s){
  const replay=s.playback;
  document.body.classList.toggle("playback",!!replay);
  $("replayControls").hidden=!replay;
  $("referenceClips").hidden=!s.has_reference;
  $("chaseReplay").disabled=$("valveReplay").disabled=!s.setup_allowed;
  show("attitudeSource",replay?"Recorded pose":"ArduSub");
  show("commandUnits",replay?"Target N":"PWM µs");
  if(!replay){$("nativeViewer").hidden=!!vehicle||viewerMode!=="mujoco";return}
  if(seekId!==replay.seek_id){clearSeries();resetFrame();seekId=replay.seek_id}
  const rate=$("replayRate");
  rate.disabled=!Number.isFinite(replay.rate);
  if(document.activeElement!==rate)rate.value=String(replay.rate??1);
  const seek=$("replaySeek");
  seek.min=replay.start;seek.max=replay.end;
  if(!scrubbing)seek.value=replay.position;
  show("replayTime",num(replay.position,3)+" / "+num(replay.end,3)+" s · "+replay.phase);
  show("replayPlay",replay.playing?"Pause":replay.position===replay.end?"Restart":"Play");
  $("replayExit").hidden=!replay.can_exit;
  show("armStatus","Read-only");show("connection","Replay");show("link","Recorded");
  show("pilotState",replay.clip?"RTX · "+replay.clip:"Recorded instruments");
  $("nativeViewer").hidden=true;
}
function update(){
  const fresh=performance.now()-received<500;
  const s=fresh?state:{};
  const viewerText={starting:"starting",running:"open",closed:"closed",unavailable:"unavailable",off:"off"};
  const viewerLabel="MuJoCo Viewer · "+(viewerText[s.native_viewer]||"waiting");
  if($("nativeViewer").textContent!==viewerLabel)show("nativeViewer",viewerLabel);
  $("nativeViewer").classList.toggle("viewer-ready",s.native_viewer==="running");
  const ok=!!s.online, armed=s.armed, inMissions=!!s.missions_open;
  if(s.setup)syncSetup(s);
  else if(echoSequence!=null)clearEcho();
  observeArm(s);
  const allowed=mayControl(s);
  $("scene").classList.toggle("obsolete",!ok||!!s.configuring);
  if(cameraOpen)paintCamera(s);
  runtimeDetails(s);
  updateTool(s,allowed&&ok&&s.mine&&s.phase==="Manual"&&armed&&!s.configuring);
  const ready=allowed&&ok && !inMissions && s.enabled && s.phase==="Ready" && armed===false;

  if(s.mine || !ok || s.phase==="Ready")pending=false;
  const active=allowed&&ok && !s.configuring && s.mine && s.phase==="Manual" && armed;
  if(manual && (!active || (s.mode_pending && held.size)))neutral();
  manual=!!active;
  const modeMessage=updateModes(s,ready,active);
  const changing=!!s.mode_pending||!!modeRequest;
  updateMission(s,fresh,changing);
  $("configure").hidden=!!vehicle||!state?.setup;
  if(!fresh)$("applySetup").disabled=true;
  const status=s.setup_error||(s.configuring?"Preparing the vehicle, sensors and ArduSub…":"");
  show("setupStatus",status);
  $("setupStatus").hidden=!status;
  $("setupStatus").classList.toggle("warn",!!s.setup_error);
  $("configure").disabled=!allowed||!s.setup_allowed||!!s.configuring||changing;
  $("configure").title=$("configure").disabled?"Wait for a connected, disarmed pilot":
    "Choose a vehicle, payload and environment";
  $("manual").classList.toggle("active",manual&&!changing);
  $("arm").disabled=(!ready||changing||!!s.configuring)&&!manual;
  show("arm",manual?"Center sticks":s.phase==="Arming"?"Arming…":"Start control");
  show("hint",!fresh&&state?"Telemetry stale · Waiting for updates":!ok?"Waiting for local SITL":
    inMissions?"Mission active · Open Mission to return":!allowed?"Control unavailable · Check run details":
    modeMessage?modeMessage:
    manual?"Release to center · Disarms after 30 s idle":
    s.phase==="Arming"?"Waiting for ArduSub":s.phase==="Disarming"?"Disarming…":
    s.phase==="Warmup"?"Waiting for ArduSub":
    s.configuring?"Starting the new simulation…":s.setup?.vehicle==="scout"?"Scout has no lateral thruster. Sway input is ignored.":
    s.device==="cuda"&&!s.enabled&&s.armed===false?s.status||"Waiting for the CUDA simulation clock":
    !ready&&!s.mine?"Another client has control":"Start control, then drag a stick");
  $("testTab").disabled=!ready&&(!!s.manual||inMissions||s.phase==="Disarming");
  $("manualTab").disabled=!ready&&!s.manual&&ok;
  controls.forEach(b=>{b.disabled=!ready||changing||!!s.configuring||(!!s.setup&&(s.setup.vehicle!=="standard"||!s.setup.dvl));b.title=s.setup&&(s.setup.vehicle!=="standard"||!s.setup.dvl)?"Motion tests require Standard and DVL":""});
  for(const id of ["stop","stopTest"])$(id).disabled=!fresh||(!armed&&s.phase!=="Arming"&&s.phase!=="Manual");
  // Disarming clears the command source. Keep the tab selected by the last active phase.
  if(ok&&!s.playback&&!s.configuring){
    if(s.phase==="Mission"||s.phase==="Manual")testTab(false);
    else if(s.phase==="Arming")testTab(!s.manual);
    else if(s.phase==="Settle"||s.phase==="Moving")testTab(true);
  }
  show("testStatus",inMissions?"Mission active":
    s.setup&&(s.setup.vehicle!=="standard"||!s.setup.dvl)?"Tests require Standard with DVL":modeMessage||s.status||"—");
  const r=s.result;
  show("lastResult",r?(r.passed?"Pass · ":"Check · ")+r.motion+" "+num(r.delta,3)+" "+r.unit:"Choose a direction to test it separately");
  const count=s.sensor_seq?.filter(v=>v!=null).length||0;
  show("armStatus",!ok?"Offline":armed?"Armed":s.phase==="Warmup"?"Warming up":armed===false?"Disarmed":"Unknown");
  $("armStatus").classList.toggle("warn",!!armed);
  show("connection",ok?"Connected":socket?.readyState===3?"Offline":!state?"Connecting":!fresh?"Stale":"Offline");
  $("connection").classList.toggle("good",ok);
  $("connection").classList.toggle("warn",!ok);
  show("link",ok?"Zenoh "+count+"/"+sensorCount:"Zenoh —");
  $("link").classList.toggle("warn",ok&&count!==sensorCount);
  const role=inMissions?"Mission active":manual?"In control":ready?"Ready":s.phase==="Arming"?"Arming":
    s.phase==="Disarming"?"Disarming":s.phase==="Warmup"?"Warming up":
    armed?(s.mine?"Testing":"Observer"):"Waiting";
  show("pilotState",ok?"ArduSub SITL · "+role:armed?"ArduSub SITL · Armed":"ArduSub SITL");
  $("pilotState").classList.toggle("active",manual);
  show("engine",engineNames[s.engine]||s.engine||"—");
  show("device",deviceName(s));
  show("time",simTime(s.sim));
  show("rtf",num(s.rtf,3));
  const frd=velocity(s);
  measure("speed",frd?num(Math.hypot(...frd),3):"—",s);
  measure("pressure",num(pressureKPa(s)),s);
  measure("alt",num(s.alt),s);
  measure("yaw",num(degrees(s.gyro?.[2],-1),1),s);
  show("power",s.power==null?"—":num(s.power,1)+" W");
  show("battery",num(s.volts,1)+" V · "+num(s.amps,2)+" A");
  const sonar=state?.setup?.sonar;
  show("sonar",sonar==="off"?"Sonar off":sonar==="echo"?
    "ECHO · "+(Number.isFinite(s.rates?.[3])?num(s.rates[3],1)+" Hz":s.echo_seq!=null?(s.playback?"Recorded":"Live"):unavailable(s)):
    "Ping360 · "+(Number.isFinite(s.ping)?num(s.ping,1)+"°":unavailable(s)));
  const peak=channelsOK(s)&&Array.isArray(s.force)?Math.max(...s.force.map(Math.abs)):0;
  const scale=peak<=6?6:peak<=15?15:Math.max(60,Math.ceil(peak));
  show("negative","−"+scale+" N");show("positive","+"+scale+" N");
  rows.forEach((row,i)=>{
    const f=s.force?.[i], width=Math.min(Math.abs(f||0)/scale*50,50);
    const bar=row.querySelector("i"),tone=!f?muted:f<0?amber:teal;
    bar.style.left=(f<0?50-width:50)+"%";bar.style.width=width+"%";bar.style.color=tone;
    row.children[2].style.color=tone;setText(row.children[2],num(f));
    setText(row.children[3],s.playback?num(s.demand?.[i]):s.pwm?.[i]??"—");
  });
  $$("[data-camera]").forEach(b=>selectButton(b,s.view===b.dataset.camera));
  selectButton($("trail"),!!s.trail);
  playbackDisplay(fresh?s:state||{});
  drawSoon();
}
// The current sensor components remain live even when plot history is paused.
function axisReadout(id,labels){
  const nodes=[...labels].map(axis=>{
    const cell=document.createElement("span"), value=document.createElement("b");
    cell.append(axis+" ",value);
    $(id).append(cell);
    return value;
  });
  return values=>nodes.forEach((node,i)=>setText(node,num(values?.[i],3)));
}
const showGyro=axisReadout("gyroAxes","XYZ");
const showAccel=axisReadout("accelAxes","XYZ");
const showVelocity=axisReadout("frdAxes","FRD");
function readings(s){
  for(const [index,id] of ["imuRate","barRate","dvlRate"].entries()){
    const missing=s.sensor_seq?.[index]==null;
    $(id).classList.toggle("missing",missing);
    show(id,missing?unavailable(s):num(s.rates?.[index],1)+" Hz");
  }
  showGyro(s.gyro);showAccel(s.accel);showVelocity(s.frd);
  show("dvlAltitude",Number.isFinite(s.alt)?num(s.alt)+" m":unavailable(s));
  show("barPressure",Number.isFinite(s.pressure)?num(pressureKPa(s))+" kPa":unavailable(s));
}
function sensorTab(tab){
  selectButton($("trendsTab"),tab==="trends");
  selectButton($("readingsTab"),tab==="readings");
  selectButton($("echoTab"),tab==="echo");
  $("chartList").hidden=$("period").hidden=$("freeze").hidden=tab!=="trends";
  $("readings").hidden=tab!=="readings";
  $("echoLive").hidden=tab!=="echo";
  cursor=null;
  drawSoon();
}
$("trendsTab").onclick=()=>sensorTab("trends");
$("readingsTab").onclick=()=>sensorTab("readings");
$("echoTab").onclick=()=>sensorTab("echo");
const canHover=window.matchMedia("(hover:hover)");
const charts=[
  ["DVL",2,teal,[["Forward","m/s",s=>s.frd?.[0]],["Right","m/s",s=>s.frd?.[1]],["Down","m/s",s=>s.frd?.[2]],["Altitude","m",s=>s.alt]]],
  ["IMU",0,blue,[["Yaw","°/s",s=>degrees(s.gyro?.[2],-1)],["Roll","°/s",s=>degrees(s.gyro?.[0])],["Pitch","°/s",s=>degrees(s.gyro?.[1],-1)],
    ...["X","Y","Z"].map((k,i)=>["Accel. "+k,"m/s²",s=>s.accel?.[i]])]],
  ["Bar30",1,amber,[["Abs. pressure","kPa",pressureKPa]]]
].map(([name,index,color,signals])=>{
  const div=document.createElement("div");div.className="chart";
  div.innerHTML="<div class='chartHead'><span>"+name+"</span><select aria-label='"+name+" signal'></select><small></small><b></b></div><div class='plot'><canvas></canvas></div>";
  const select=div.querySelector("select");
  signals.forEach(([text])=>select.add(new Option(text)));
  select.onchange=drawSoon;
  if(signals.length===1)select.disabled=true;
  const box=div.querySelector(".plot");
  box.onpointerdown=box.onpointermove=e=>{
    const r=box.getBoundingClientRect();
    cursor=Math.min(1,Math.max(0,(e.clientX-r.left)/(r.width-54)));
    drawSoon();
  };
  box.onpointercancel=box.onpointerleave=()=>{cursor=null;drawSoon()};
  $("chartList").append(div);
  return {name,index,color,signals,select,canvas:div.querySelector("canvas"),rate:div.querySelector("small"),value:div.querySelector("b"),samples:[],last:null};
});
function record(s){
  if(s.sim==null)return;
  const t=s.sim/1e9;
  for(const chart of charts){
    const i=chart.index, ts=s.capture?.[i];
    if(chart.last>t+.01){chart.samples.length=0;chart.last=null;if(paused)freeze()}
    if(i===0){
      for(const [time,gyro,accel] of s.imu_batch||[]){
        if(chart.last!==null && time<=chart.last)continue;
        chart.samples.push([time,...chart.signals.map(a=>a[2]({gyro,accel}))]);
        chart.last=time;
      }
    }else if(ts!=null && chart.last!==ts){
      chart.samples.push([ts,...chart.signals.map(a=>a[2](s))]);chart.last=ts;
    }
    while(chart.samples[0]?.[0]<t-61)chart.samples.shift();
  }
}
function freeze(){
  paused=paused?null:{t:(state?.sim??0)/1e9,data:charts.map(c=>c.samples.slice())};
  selectButton($("freeze"),!!paused);
  $("freeze").title=paused?"Resume plots":"Pause plots";
  $("freeze").setAttribute("aria-label",$("freeze").title);
  drawSoon();
}
$("freeze").onclick=freeze;
const divisions=5;
function timeAxis(){
  const labels=[];
  for(let i=0;i<=divisions;i++){
    const tick=document.createElement("span");
    tick.style.left=i*100/divisions+"%";
    tick.textContent=i===divisions?"0 s":"−"+(seconds*(divisions-i)/divisions)+(i===0?" s":"");
    labels.push(tick);
  }
  $("timeAxis").replaceChildren(...labels);
}
timeAxis();
$$("#period button").forEach(btn=>btn.onclick=()=>{
  seconds=parseInt(btn.textContent);
  $$("#period button").forEach(b=>selectButton(b,b===btn));
  timeAxis();
  drawSoon();
});
function context(canvas){
  const w=canvas.clientWidth,h=canvas.clientHeight,d=Math.min(2,devicePixelRatio);
  if(canvas.width!==Math.round(w*d)||canvas.height!==Math.round(h*d)){
    canvas.width=Math.round(w*d);canvas.height=Math.round(h*d);
  }
  const c=canvas.getContext("2d");c.setTransform(d,0,0,d,0,0);c.clearRect(0,0,w,h);
  return [c,w,h];
}
function stroke(c,x,y,a,b,color,width=1){
  c.beginPath();c.moveTo(x,y);c.lineTo(a,b);c.strokeStyle=color;c.lineWidth=width;c.stroke();
}
function circle(c,x,y,r,color,fill=false){
  c.beginPath();c.arc(x,y,r,0,2*Math.PI);
  if(fill){c.fillStyle=color;c.fill()}
  else {c.strokeStyle=color;c.lineWidth=1;c.stroke()}
}
function plot(chart,k,s,t){
  const {canvas,signals,color,select,index}=chart;
  const [c,total,h]=context(canvas),w=total-54;
  if(w<10||h<10)return;
  const i=select.selectedIndex+1, unit=signals[i-1][1];
  const samples=paused?paused.data[k]:chart.samples;
  const start=t-seconds,end=t+.01;
  let lo=Infinity,hi=-Infinity;
  for(const row of samples){
    if(row[0]>start && row[0]<=end && Number.isFinite(row[i])){
      lo=Math.min(lo,row[i]);hi=Math.max(hi,row[i]);
    }
  }
  if(lo===Infinity)lo=hi=0;
  const range=unit==="kPa" ? .05 : unit==="m/s" ? .05 : unit==="°/s" ? 1 : .1;
  if(unit==="m/s"||unit==="°/s"){lo=Math.min(lo,0);hi=Math.max(hi,0)}
  const mid=(lo+hi)/2,half=Math.max((hi-lo)*.61,range);
  lo=mid-half;hi=mid+half;
  const y=v=>h-8-(v-lo)/(hi-lo)*(h-16),x=v=>(v-t+seconds)/seconds*w;
  for(let j=0;j<=divisions;j++)stroke(c,w*j/divisions,8,w*j/divisions,h-8,"#303941");
  for(const v of [lo,mid,hi])stroke(c,0,y(v),w,y(v),"#303941");
  if(lo<0 && hi>0)stroke(c,0,y(0),w,y(0),"#596671");
  c.fillStyle=muted;c.font="12px monospace";c.textAlign="right";c.textBaseline="middle";
  for(const v of [lo,hi])c.fillText(num(v,Math.abs(v)>10?1:2),total-1,y(v));
  const at=cursor==null?t:t-(1-cursor)*seconds;
  let prev=null,point=null;
  c.beginPath();
  for(const row of samples){
    if(!(row[0]>start && row[0]<=end))continue;
    if(!Number.isFinite(row[i])){prev=null;continue}
    if(!prev||row[0]-prev[0]>.24)c.moveTo(x(row[0]),y(row[i]));
    else c.lineTo(x(row[0]),y(row[i]));
    if(!point||Math.abs(row[0]-at)<Math.abs(point[0]-at))point=row;
    prev=row;
  }
  c.lineWidth=1.7;c.strokeStyle=color;c.stroke();
  if(cursor!=null)stroke(c,cursor*w,3,cursor*w,h-2,"#92aec8");
  const valid=point&&Math.abs(point[0]-at)<.16&&(paused||s.sensor_seq?.[index]!=null)&&(cursor!=null||paused||Number.isFinite(signals[i-1][2](s)));
  if(valid)circle(c,x(point[0]),y(point[i]),3,color,true);
  chart.value.style.color=valid?color:muted;
  setText(chart.value,(valid?num(point[i],unit==="m/s"?3:2):"—")+" "+unit);
  const missing=!paused&&(s.sensor_seq?.[index]==null||!Number.isFinite(signals[i-1][2](s)));
  chart.rate.classList.toggle("missing",missing);
  setText(chart.rate,paused?"Paused":missing?unavailable(s):num(s.rates?.[index],1)+" Hz");
}
function horizon(c,r,roll,pitch){
  c.save();c.rotate(-roll*Math.PI/180);c.translate(0,pitch*r/45);
  c.fillStyle="#315b75";c.fillRect(-2*r,-3*r,4*r,3*r);
  c.fillStyle="#604b3e";c.fillRect(-2*r,0,4*r,3*r);
  stroke(c,-r,0,r,0,"#eff8ff",2);
  for(let angle=-80;angle<=80;angle+=5){
    if(!angle||Math.abs(angle-pitch)>39)continue;
    const y=-angle*r/45, width=angle%10===0?.17*r:.085*r;
    stroke(c,-width,y,width,y,"#dcecf4");
    if(r>80&&angle%10===0&&Math.abs(angle-pitch)>7){
      c.fillStyle="#e5f4ff";c.font="10px monospace";c.textBaseline="middle";c.textAlign="left";
      c.fillText(Math.abs(angle),width+5,y);
    }
  }
  c.restore();
  for(const side of [-1,1]){
    stroke(c,side*.56*r,0,side*.18*r,0,amber,3);
    stroke(c,side*.18*r,0,side*.18*r,.08*r,amber,3);
  }
  circle(c,0,0,3,amber,true);
}
function velocityPlot(c,r,forward,right){
  const valid=Number.isFinite(forward)&&Number.isFinite(right);
  const limit=valid?Math.max(1,Math.ceil(Math.max(Math.abs(forward),Math.abs(right)))):1;
  const edge=r-(r<73?11:17);
  if(edge<=0)return;
  for(let i=-4;i<=4;i++){
    const p=edge*i/4, color=i===0?"#81909e":"#354049";
    stroke(c,p,-edge,p,edge,color);stroke(c,-edge,p,edge,p,color);
  }
  const pad=edge+(r<73?8:11);
  c.font=(r<73?10:12)+"px monospace";c.textAlign="center";c.textBaseline="middle";c.fillStyle=muted;
  c.fillText("F",0,-pad);c.fillText("R",pad,0);c.fillText("B",0,pad);c.fillText("L",-pad,0);
  if(!valid)return;
  c.textAlign="right";c.fillText("±"+limit+(edge>62?" m/s":""),edge,pad);
  const x=right*edge/limit,y=-forward*edge/limit;
  stroke(c,0,0,x,y,blue,2.5);
  circle(c,0,0,2.5,blue,true);circle(c,x,y,4.5,blue,true);
}
function dialGrid(c,r){
  for(let j=1;j<=3;j++)circle(c,0,0,j*r/4,"#354049");
  const reach=.72*r;
  stroke(c,-reach,0,reach,0,"#56636e");stroke(c,0,-reach,0,reach,"#56636e");
  if(r<85)return;
  c.font="11px monospace";c.textAlign="center";c.textBaseline="middle";c.fillStyle=muted;
  ["0°","90°","180°","270°"].forEach((label,i)=>{
    const angle=i*Math.PI/2;
    c.fillText(label,Math.sin(angle)*r*.81,-Math.cos(angle)*r*.81);
  });
}
function gauges(s){
  if(display3)return;
  const [roll,pitch]=s.attitude||[],[vx,vy]=s.frd||[];
  const attitude=Number.isFinite(roll)&&Number.isFinite(pitch);
  const horizontal=Number.isFinite(vx)&&Number.isFinite(vy);
  function readout(id,valid,text){
    show(id,valid?text:unavailable(s));
    $(id).classList.toggle("missing",!valid);
  }
  readout("rpy",attitude,"R "+num(roll,1)+"°  P "+num(pitch,1)+"°");
  readout("uv",horizontal,num(vx)+" / "+num(vy)+" m/s");
  readout("bearing",Number.isFinite(s.ping),num(s.ping,1)+"°");
  for(const id of ["att","vel","scan"]){
    const [c,w,h]=context($(id)),r=Math.min(w,h)/2-3;
    if(r<5)continue;
    c.translate(w/2,h/2);
    if(id==="vel"){velocityPlot(c,r,vx,vy);continue}
    c.save();
    circle(c,0,0,r,"#161c22",true);c.clip();
    if(id==="att"){
      if(attitude)horizon(c,r,roll,pitch);
    }else{
      dialGrid(c,r);
      if(Number.isFinite(s.ping)){
        c.rotate(s.ping*Math.PI/180);
        stroke(c,0,0,0,-r,teal,2);
        circle(c,0,0,3,teal,true);
      }
    }
    c.restore();circle(c,0,0,r,"#547085");
    for(let i=0;i<36;i++){
      const length=Math.min(r*.08,i%3?4:9);
      stroke(c,0,-r,0,-r+length,i%3?"#7791a6":"#ccdeed",i%3?1:1.5);c.rotate(Math.PI/18);
    }
  }
}
function drawSoon(){
  if(raf)return;
  raf=requestAnimationFrame(()=>{
    raf=0;const s=performance.now()-received<500?state:{};
    const t=paused?paused.t:(state?.sim||0)/1e9;
    if(!$("echoLive").hidden){
      show("cursor","ECHO · Imaging sonar");
    }else if($("readings").hidden){
      charts.forEach((ch,i)=>plot(ch,i,s,t));
      const hint=canHover.matches?"Hover to compare samples":"Drag to compare samples";
      show("cursor",cursor==null?(paused?"Plots paused":hint):"Sim time "+num(t-(1-cursor)*seconds,2)+" s");
    }else{
      readings(s);
      show("cursor",s.sim==null?unavailable(s):paused?"Readings · Plots paused":"Latest readings");
    }
    gauges(s);
  });
}
window.addEventListener("resize",drawSoon);
switchView(hasPool&&(vehicle?localStorage.getItem("uuv-view")!=="2":viewerMode==="viser"));
values();update();connect();
