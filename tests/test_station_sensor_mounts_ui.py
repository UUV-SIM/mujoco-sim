"""Exercise the station editor in a browser without opening a control connection."""
from pathlib import Path
import shutil
import subprocess

import pytest


def test_sensor_mount_drafts_and_live_details(tmp_path):
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    if not chrome:
        pytest.skip("Chrome unavailable for the mount editor regression")
    station = Path(__file__).parents[1] / "uuv_mujoco" / "station"
    page = (station / "index.html").read_text().replace('href="/station.css"', 'href="station.css"')
    page = page.replace('<script defer src="/station.js"></script>', '''
    <script>
      window.WebSocket=class {readyState=1;send(raw){window.sent=JSON.parse(raw)}};
      window.onerror=msg=>document.body.dataset.failure=msg;
    </script>
    <script defer src="station.js"></script>
    <script defer src="exercise.js"></script>''')
    (tmp_path / "index.html").write_text(page)
    for asset in ("station.css", "station.js"):
        shutil.copyfile(station / asset, tmp_path / asset)
    (tmp_path / "exercise.js").write_text("""
    function assert(ok,msg){if(!ok)throw Error(msg)}
    function report(rows=[],samples={}){
      socket.onmessage({data:JSON.stringify({
        stamp:performance.now(),phase:"Ready",online:true,armed:false,enabled:true,setup_allowed:true,
        generation:1,setup:{vehicle:"standard",world:"pool",sonar:"ping360",dvl:true,tool:"none",sensor_mounts:rows},
        channels:["FR","FL","RR","RL","VR","VL"],force:[0,0,0,0,0,0],sensor_samples:samples,
        runtime_options:{engine:"newton-mujoco",device:"cpu",fixture:"survey",seed:0,current:[0,0,0]}
      })});
    }
    function edit(field,value){
      field.value=value;field.dispatchEvent(new Event("input",{bubbles:true}));
    }
    const pause=()=>new Promise(resolve=>setTimeout(resolve,140));
    function reply(extra={}){
      assert(sent.action==="preview_mounts","missing preview");
      socket.onmessage({data:JSON.stringify({preview:sent.preview,sensor_mounts:sent.setup.sensor_mounts,...extra})});
      report();
    }
    (async()=>{
      report();$("configure").click();$("mountEditor").open=true;
      $("addMount").click();edit($("mountId"),"fore");edit($("mountKind"),"bar30");
      edit($("mountPosition").firstChild.lastChild,"0.25");
      $("addMount").click();edit($("mountId"),"fore");
      await pause();reply({error:"Duplicate sensor id fore"});
      assert($("applySetup").disabled&&$("mountStatus").textContent.includes("Duplicate"),"invalid draft accepted");
      edit($("mountId"),"rear");await pause();reply();
      assert(!$("applySetup").disabled&&!$("saveMounts").disabled,"valid draft blocked");
      let saved;
      URL.createObjectURL=file=>{saved=file;return "blob:fixture"};
      HTMLAnchorElement.prototype.click=function(){assert(this.download==="sensor-layout.json","wrong filename")};
      $("saveMounts").click();
      $("deleteMount").click();
      await $("mountFile").onchange({target:{files:[saved]}});
      await pause();reply();
      assert($("mountIndex").options.length===2&&$("mountId").value==="fore","JSON round trip failed");
      $("applySetup").click();
      const rows=sent.setup.sensor_mounts;
      assert(sent.action==="configure"&&rows.length===2&&rows[0].position_m[0]===.25,"wrong setup");
      report(rows,{fore:{valid:true,values:{pressure_pa:120000},units:{pressure_pa:"Pa"},seq:4,capture_s:1.1,frame:"fore"}});
      $("inspectRun").click();update();
      assert($("mountSamples").textContent.includes("120000 Pa")&&$("mountSamples").textContent.includes("rear"),"missing details");
      report([{...rows[0],id:"constructor"}]);update();
      assert($("mountSamples").textContent.includes("Waiting"),"inherited property treated as telemetry");
      report(rows);update();
      $("runSheet").hidePopover();$("configure").click();
      $("deleteMount").click();$("deleteMount").click();
      await pause();reply();$("applySetup").click();
      assert(sent.action==="configure"&&!sent.setup.sensor_mounts.length,"removal lost");
      const optical={...rows[0],kind:"camera",camera_mode:"optical-hd",camera_water:"clear"};
      report([optical]);update();$("configure").click();
      edit($("mountId"),"bow");await pause();reply();
      assert(sent.setup.sensor_mounts[0].camera_mode==="optical-hd"&&
        sent.setup.sensor_mounts[0].camera_water==="clear","camera settings lost on edit");
      edit($("mountKind"),"imu");await pause();reply();
      assert(!("camera_mode" in sent.setup.sensor_mounts[0]),"camera settings leaked to IMU");
      document.body.dataset.result="passed";
    })().catch(e=>document.body.dataset.failure=e.message);
    """)
    result = subprocess.run([
        chrome, "--headless=new", "--disable-background-networking", "--disable-sync", "--disable-gpu",
        "--no-first-run", "--disable-component-update", "--no-default-browser-check",
        "--host-resolver-rules=MAP * ~NOTFOUND", f"--user-data-dir={tmp_path / 'profile'}",
        "--virtual-time-budget=1600", "--dump-dom", (tmp_path / "index.html").as_uri(),
    ], capture_output=True, text=True, timeout=20, check=True)
    assert 'data-result="passed"' in result.stdout, result.stdout.split("<body", 1)[-1][:250]


def test_display_only_photo_lifecycle(tmp_path):
    """Control delivery, photo arrival and decode complete on independent schedules."""
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    if not chrome:
        pytest.skip("Chrome unavailable for the photo panel regression")
    station = Path(__file__).parents[1] / "uuv_mujoco" / "station"
    page = (station / "index.html").read_text().replace('href="/station.css"', 'href="station.css"')
    page = page.replace('<script defer src="/station.js"></script>', '''
    <script>
      window.WebSocket=class {
        constructor(url){this.readyState=1;if(url.endsWith("/photos"))window.observer=this}
        send(){throw Error("unexpected command")}
        close(){this.readyState=3}
      };
      window.onerror=msg=>document.body.dataset.failure=msg;
    </script>
    <script defer src="station.js"></script>
    <script defer src="exercise.js"></script>''')
    (tmp_path / "index.html").write_text(page)
    for asset in ("station.css", "station.js"):
        shutil.copyfile(station / asset, tmp_path / asset)
    (tmp_path / "exercise.js").write_text("""
    const check=(ok,msg)=>{if(!ok)throw Error(msg)};
    const pause=ms=>new Promise(r=>setTimeout(r,ms));
    const mount={id:"bow",kind:"camera",camera_mode:"optical-hd",role:"primary"};
    const panel=$("runSheet"), photo=()=>$("frame-bow");
    let count=0;
    function report(sim=1000000000,extra={}){
      socket.onmessage({data:JSON.stringify({
        stamp:performance.now(),sim,phase:"Ready",online:true,armed:false,enabled:true,
        generation:7,visual_v1:{run:"test",seq:++count,photo_clock:[2,3],motor_count:6},
        setup:{vehicle:"standard",world:"pool",sonar:"ping360",dvl:true,tool:"none",sensor_mounts:[mount]},
        channels:["FR","FL","RR","RL","VR","VL"],force:[0,0,0,0,0,0],sensor_samples:{},...extra
      })});
    }
    const jpeg=document.createElement("canvas").toDataURL("image/jpeg").split(",")[1];
    const deliver=(seq,extra={},ws=observer)=>ws.onmessage({data:JSON.stringify({
      run:"test",id:"bow",frame:"subsea_cam",setup:7,epoch:2,generation:3,seq,sim:1000000000,
      capture_s:.8+seq*.01,arrival_s:.98,delivered_s:.99,elapsed_ms:175,sent_ms:Date.now(),jpeg,...extra
    })});
    (async()=>{
      // Resolve decode promises explicitly, including a superseded job finishing last.
      const pending=[];
      HTMLImageElement.prototype.decode=function(){return new Promise(resolve=>pending.push(resolve))};
      async function finish(){pending.pop()();await Promise.resolve()}
      report();check(!window.observer,"closed panel subscribed");
      panel.showPopover();report();
      const stamp=received,oldState=state;
      for(const bad of [{run:"other"},{setup:8},{epoch:1},{generation:4},{frame:"other"}])deliver(1,bad);
      deliver(0);check(!pending.length,"wrong source or expired frame");
      deliver(1);deliver(2);await finish();await finish();
      check(photo().firstChild.dataset.seq==="2","decode order");
      check(photo().textContent.includes("Historical"),"history label missing at decode");
      deliver(2);deliver(1);check(!pending.length,"duplicate");
      check(received===stamp&&state===oldState&&!state.sensor_samples.bow,"control freshness changed");
      await pause(60);check(photo().textContent.includes("Historical"),"unlabeled history");
      report();deliver(2);await pause(320);
      check(!photo(),"duplicate or frozen clock extended history");
      report();deliver(3);await finish();deliver(4,{jpeg:null});check(!photo(),"invalid retained");
      deliver(5);const retired=observer;panel.hidePopover();await finish();
      check(!photo()&&retired.readyState===3,"closed with pending decode");
      panel.showPopover();report();deliver(6,{},retired);check(!pending.length,"retired connection");
      deliver(6);await finish();report(900000000);check(!photo(),"rewind");
      report();deliver(7);await finish();report(undefined,{generation:8});check(!photo(),"setup");
      for(const clock of [[3,3],[2,4]]){
        report();deliver(8);await finish();
        report(undefined,{visual_v1:{run:"test",seq:count+1,photo_clock:clock,motor_count:6}});
        check(!photo(),"epoch or generation retained");
      }
      report();deliver(8);await finish();report(undefined,{playback:{}});check(!photo(),"replay");
      report();deliver(9);await finish();report(undefined,{setup:{...state.setup,sensor_mounts:[]}});
      check(!photo(),"mount removed");
      report();deliver(10);await finish();
      Object.defineProperty(document,"hidden",{value:true,configurable:true});
      document.dispatchEvent(new Event("visibilitychange"));check(!photo(),"hidden tab");
      delete document.hidden;
      report();deliver(11);await finish();observer.onclose();check(!photo(),"photo disconnect");
      await pause(1050);report();deliver(12);await finish();await pause(530);
      check(!photo()&&observer.readyState===3,"stale telemetry");
      report();deliver(13,{elapsed_ms:null});check(!pending.length,"missing receipt");
      deliver(14,{elapsed_ms:530});await pause(30);await finish();
      check(!photo(),"reopened image expired during decode");
      deliver(15,{elapsed_ms:490});await pause(35);await finish();
      check(photo(),"still within original lifetime");
      await pause(30);check(!photo(),"decode restarted wall age");
      deliver(16);await finish();socket.onclose();check(!photo(),"control disconnect");
      document.body.dataset.result="passed";
    })().catch(e=>document.body.dataset.failure=e.message);
    """)
    result = subprocess.run([
        chrome, "--headless=new", "--disable-background-networking", "--disable-sync", "--disable-gpu",
        "--no-first-run", "--disable-component-update", "--no-default-browser-check",
        "--host-resolver-rules=MAP * ~NOTFOUND", f"--user-data-dir={tmp_path / 'profile'}",
        "--virtual-time-budget=2800", "--dump-dom", (tmp_path / "index.html").as_uri(),
    ], capture_output=True, text=True, timeout=20, check=True)
    assert 'data-result="passed"' in result.stdout, result.stdout.split("<body", 1)[-1][:250]
