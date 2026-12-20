"use strict";
// Browser protocol test only. No physical simulation, firmware or network listener.
const assert=require("node:assert/strict"),fs=require("node:fs"),path=require("node:path");
const {chromium}=require(process.env.PLAYWRIGHT_MODULE || "playwright");
const station=path.resolve(__dirname,"../uuv_mujoco/station");
const origin="http://127.0.0.1:24299";
(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME_BIN,
   args:["--disable-dev-shm-usage","--disable-background-networking","--disable-gpu"]});
 const errors=[];
 try{
  const p=await browser.newPage({viewport:{width:1440,height:900}});
  p.on("pageerror",e=>errors.push(e.message));
  const img=Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=","base64");
  await p.route("**/*",async r=>{
    const u=new URL(r.request().url());
    if(u.origin!==origin)return r.abort();
    if(["/","/station.css","/station.js"].includes(u.pathname))
      return r.fulfill({path:path.join(station,u.pathname==="/"?"index.html":u.pathname.slice(1))});
    if(u.pathname==="/frame")await new Promise(ok=>setTimeout(ok,70));
    await r.fulfill({body:img,contentType:"image/png"});
  });
  await p.addInitScript(()=>{
    window.sent=[];
    window.WebSocket=class{readyState=1;send(x){sent.push(JSON.parse(x))}};
  });
  await p.goto(origin);
  await p.evaluate(()=>{
    window.packet=(run,seq,changes={})=>{
      const visual={run,seq,backend:"test",profile:"fixture",device:"cpu",motor_count:6,can_control:true,
        camera_ids:["inspection_forward","stereo_left"],capabilities:{request:true},
        sensors:{imu:{valid:true,age_ms:12,delay_ms:0,lost:0},bar30:{valid:false,lost:-1}},
        frames:["rgb","depth","wet"].map(kind=>({run,seq,camera:"inspection_forward",kind,src:"/frame?r="+run+"&s="+seq+"&k="+kind})),
        ...changes};
      socket.onmessage({data:JSON.stringify({online:true,phase:"Ready",armed:false,enabled:true,stamp:performance.now(),
        generation:1,setup_allowed:true,setup:{vehicle:"standard",world:"pool",sonar:"ping360",dvl:true,tool:"none"},
        channels:["FR","FL","RR","RL","VR","VL"],force:[0,0,0,0,0,0],visual_v1:visual})});
    };
    packet("alpha",0);$("viewCamera").click();
  });
  const proof=await p.evaluate(async()=>{
    const shown=new Set();
    for(let i=1;i<=20;i++){
      packet("alpha",i);
      await new Promise(ok=>setTimeout(ok,20));
      if(!$("cameraFrame").hidden)shown.add($("imageSource").textContent);
    }
    return [...shown];
  });
  assert(proof.length>=2,JSON.stringify(proof));console.log("PASS active slow-decoder stream",proof.length,"frames");
  await p.evaluate(()=>{packet("beta",1,{frames:[]});packet("alpha",99);packet("beta",0)});
  await p.waitForTimeout(170);
  assert(await p.evaluate(()=>$("cameraFrame").hidden&&state.visual_v1.run==="beta"&&state.visual_v1.seq===1));
  await p.evaluate(()=>packet("beta",2,{frames:[{run:"alpha",seq:2,kind:"rgb",camera:"inspection_forward",src:"/frame?wrong"}]}));
  assert(await p.locator("#cameraFrame").isHidden());
  assert(await p.evaluate(()=>!validFrameSource("//elsewhere/image")&&!validFrameSource("/\\elsewhere/x")&&!validFrameSource("javascript:x")&&!validFrameSource("data:image/svg+xml;base64,YQ==")));
  console.log("PASS previous run, stale sequence, missing frames and foreign URL rejection");
  for(const bad of [8,3,undefined,"6"]){
    await p.evaluate(x=>packet("beta",state.visual_v1.seq+1,{motor_count:x}),bad);
    assert(await p.locator("#arm").isDisabled());assert.equal(await p.locator("#rows .row").count(),0);
  }
  await p.evaluate(()=>packet("beta",12,{can_control:false}));
  assert(await p.locator("#arm").isDisabled());
  await p.evaluate(()=>{packet("beta",13);$("inspectRun").click();runtimeDetails(state)});
  assert.match(await p.locator("#sensorReports").innerText(),/Invalid/);
  assert.match(await p.locator("#sensorReports").innerText(),/Unknown/);
  assert(!await p.locator("#arm").isDisabled());
  const request=await p.evaluate(()=>{
    $("runSheet").hidePopover();$("configure").click();$("setupTool").value="arm";$("setupSonar").value="echo";
    $("tiltChoice").value="20";$("jawChoice").value="precise";setupEditor();$("applySetup").click();return sent.at(-1);
  });
  assert.deepEqual(request.visual_request,{asset_id:"newton-r3",quality:"precise",echo_tilt_deg:20});
  assert.equal(request.setup.vehicle,"standard");
  console.log("PASS motor count, control permission, missing sensor data, explicit mount request");
  await p.evaluate(()=>{packet("beta",14);$("depthMode").click()});
  await p.waitForFunction(()=>$("imageSource").textContent.includes("Depth preview"));
  await p.evaluate(()=>{$("rgbMode").click();$("waterMode").click();packet("beta",15)});
  await p.waitForFunction(()=>$("imageSource").textContent.includes("Water approximation"));
  await p.selectOption("#cameraSource","stereo_left");
  await p.evaluate(()=>packet("beta",16,{camera_ids:["inspection_forward"]}));
  assert.equal(await p.locator("#cameraSource").inputValue(),"stereo_left");
  assert(await p.locator("#cameraFrame").isHidden());
  await p.evaluate(()=>{socket.onclose()});
  assert(await p.evaluate(()=>!state&&!manual&&!jawActive&&$("cameraFrame").hidden&&$("arm").disabled));
  assert.deepEqual(errors,[]);console.log("PASS camera selection preserved, water and depth controls, disconnect reset");
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
