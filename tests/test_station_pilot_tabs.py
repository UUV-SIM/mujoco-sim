"""Drive the real pilot tab renderer with recorded phase transitions and no server."""
import os
from pathlib import Path
import shutil
import subprocess

import pytest


def test_station_disarm_preserves_pilot_source(tmp_path):
    chrome = os.getenv("CHROME_BIN") or shutil.which("google-chrome") or shutil.which("chromium")
    if not chrome:
        pytest.skip("Chrome unavailable for the local pilot tab regression")
    station = Path(__file__).parents[1] / "uuv_mujoco" / "station"
    page = (station / "index.html").read_text().replace('href="/station.css"', 'href="station.css"')
    page = page.replace('<script defer src="/station.js"></script>', '''
    <script>window.WebSocket=class {readyState=1;send(){}}</script>
    <script defer src="station.js"></script>
    <script defer src="test.js"></script>''')
    (tmp_path / "index.html").write_text(page)
    for asset in ("station.css", "station.js"):
        shutil.copyfile(station / asset, tmp_path / asset)
    (tmp_path / "test.js").write_text("""
    function phase(name, task=null) {
      socket.onmessage({data:JSON.stringify({
        stamp:performance.now(), phase:name, online:true, armed:name!=="Ready",
        mine:true, manual:name==="Manual", enabled:true, missions_open:name==="Mission",
        mission:task&&{name:task,active:name==="Mission",available:true}
      })});
    }
    function expectTab(test) {
      if ($("manual").hidden!==test || $("auto").hidden===test ||
          $("stop").hidden!==test || $("stopTest").hidden===test)
        throw Error("Wrong pilot tab during "+state.phase);
    }
    phase("Ready");
    for(const task of ["reference","survey","scan"]) {
      phase("Manual"); phase("Mission",task); expectTab(false);
      phase("Disarming",task); expectTab(false);
      phase("Ready",task); expectTab(false);
      if($("arm").disabled)throw Error("Start control unavailable");
      phase("Moving",task); expectTab(true);
      phase("Disarming",task); expectTab(true);
      phase("Ready",task); expectTab(true);
    }
    function recordingState(saving,saved) {
      socket.onmessage({data:JSON.stringify({
        stamp:performance.now(), phase:"Ready", online:true, armed:false, enabled:true,
        recording:false, record_allowed:true, setup_allowed:saved, saving,saved
      })});
    }
    recordingState(true,false);
    if(!$("recordButton").disabled||$("recordButton").textContent!=="Saving…"||!$("replayButton").hidden)
      throw Error("Recording available while saving");
    recordingState(false,true);
    if(!$("recordButton").hidden||$("replayButton").disabled||$("replayButton").hidden)
      throw Error("Replay not available after saving");
    document.body.dataset.testResult="passed";
    """)
    result = subprocess.run([
        chrome, "--headless=new", "--disable-background-networking", "--disable-sync",
        "--no-first-run", "--disable-gpu", "--disable-component-update", "--no-default-browser-check",
        "--host-resolver-rules=MAP * ~NOTFOUND", f"--user-data-dir={tmp_path / 'profile'}",
        "--dump-dom", (tmp_path / "index.html").as_uri(),
    ], capture_output=True, text=True, timeout=20, check=True)
    assert 'data-test-result="passed"' in result.stdout, result.stderr[-1000:]
