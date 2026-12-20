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
      document.body.dataset.result="passed";
    })().catch(e=>document.body.dataset.failure=e.message);
    """)
    result = subprocess.run([
        chrome, "--headless=new", "--disable-background-networking", "--disable-sync", "--disable-gpu",
        "--no-first-run", "--disable-component-update", "--no-default-browser-check",
        "--host-resolver-rules=MAP * ~NOTFOUND", f"--user-data-dir={tmp_path / 'profile'}",
        "--virtual-time-budget=1000", "--dump-dom", (tmp_path / "index.html").as_uri(),
    ], capture_output=True, text=True, timeout=20, check=True)
    assert 'data-result="passed"' in result.stdout, result.stdout.split("<body", 1)[-1][:250]
