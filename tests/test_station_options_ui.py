"""Exercise presentation and setup options without a running browser or server."""
from html.parser import HTMLParser
from pathlib import Path
import shutil
import subprocess

import pytest


STATION = Path(__file__).parents[1] / "uuv_mujoco" / "station"


def test_station_exposes_environment_display_and_playback_options():
    fields, options = {}, {}

    class Controls(HTMLParser):
        selected = None

        def handle_starttag(self, tag, attrs):
            row = dict(attrs)
            if "id" in row:
                assert row["id"] not in fields
                fields[row["id"]] = row
            if tag == "select":
                self.selected = row.get("id")
            if tag == "option":
                options.setdefault(self.selected, []).append(row.get("value"))

    Controls().feed((STATION / "index.html").read_text())
    for axis in ("currentE", "currentN", "currentU"):
        assert (fields[axis]["min"], fields[axis]["max"]) == ("-3", "3")
    assert fields["echoRange"]["max"] == "200" and fields["echoHz"]["max"] == "25"
    assert (fields["echoGain"]["min"], fields["echoGain"]["max"]) == ("-18", "30")
    assert options["setupDevice"] == ["cpu", "cuda"]
    assert "setupSolver" not in fields
    assert options["replayRate"] == ["0.25", "0.5", "1", "2"]
    assert options["waterProfile"] == ["", "clear", "coastal", "dark"]
    assert {"echoFilter", "echoMono", "echoProfile", "cameraLamps", "jawContact"} <= fields.keys()


def test_setup_roundtrip_and_echo_adjustments_are_separate():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js required for the station option checks")
    script = (STATION / "station.js").read_text()
    subprocess.run([node, "--check", str(STATION / "station.js")], check=True)
    draft = script[script.index("function setupDraft()"):script.index("function setupEditor()")]
    echo = script[script.index("function echoSource("):script.index('$("echoGain").oninput')]
    subprocess.run([node, "-"], text=True, check=True, input="""
const assert=require("node:assert/strict"),fields={};
const $=id=>fields[id]??={},show=(id,text)=>$(id).textContent=text,whole=Number.isSafeInteger;
const state={runtime_options:{engine:"newton-mujoco",device:"cpu",fixture:"survey",seed:31,
             current:[0,.2,0],echo_range_m:60,echo_hz:10},setup:{sonar:"echo"}};
const setupFields={sonar:{value:"echo"}},visualRequest=()=>null;
$("setupDevice").value="cpu";
$("setupFixture").value="survey";
$("setupSeed").valueAsNumber=31;
$("echoRange").valueAsNumber=60;
$("echoHz").valueAsNumber=10;
""" + draft + echo + """
flowFields.forEach((f,i)=>f.valueAsNumber=state.runtime_options.current[i]);
assert.equal(setupChanged(),false);
assert(!("engine" in runtimeDraft()));
$("setupDevice").value="cuda";
assert.equal(setupChanged(),true);
assert.equal(runtimeDraft().device,"cuda");
$("setupDevice").value="cpu";
flowFields[2].valueAsNumber=-.1;
assert.equal(setupChanged(),true);
assert.deepEqual(runtimeDraft().current,[0,.2,-.1]);
setupFields.sonar.value="off";
assert(!("echo_range_m" in runtimeDraft())&&!('echo_hz' in runtimeDraft()));
const packet={generation:2,echo_seq:94};
$("echoGain").value="8";
assert.equal(echoSource(packet),"/echo.jpg?run=2&seq=94");
$("echoGain").value="-15";
$("echoFilter").checked=$("echoMono").checked=true;
assert.equal(echoSource(packet),"/echo.jpg?run=2&seq=94&gain=-15&floor=-42&mono=1");
echoLabels({range_m:60,hz:10,fov_deg:90,frequency_khz:400,bins:384,beams:192});
assert.equal($("echoStatus").textContent,"60 m · 90°");
assert.match($("echoProfile").textContent,/10 Hz · 400 kHz · 192 × 384/);
echoLabels(null);
assert.equal($("echoStatus").textContent,"Profile unavailable");
""")
