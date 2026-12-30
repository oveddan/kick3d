"""python3 pipeline/ronaldo/auto/viewer/build.py -> index.html (three.js, app.js and data.js all inside, so one file opens without a server). tri_fit.py runs it after writing data.js."""
import base64
import json
from pathlib import Path

H = Path(__file__).resolve().parent
url = lambda s: "data:text/javascript;base64," + base64.b64encode(s.encode()).decode()  # noqa: E731
v = lambda n: (H / "vendor" / n).read_text()  # noqa: E731
imp = {"three/core": url(v("three.core.js")), "three": url(v("three.module.js").replace("from './three.core.js'", "from 'three/core'")), "three/addons/controls/OrbitControls.js": url(v("OrbitControls.js"))}
page = (H / "page.html").read_text().replace("<!-- IMPORTMAP -->", f'<script type="importmap">{json.dumps({"imports": imp})}</script>').replace("<!-- APP -->", '<script type="module">\n' + (H / "app.js").read_text() + "\n</script>").replace('<script src="data.js"></script>', "<script>\n" + (H / "data.js").read_text() + "</script>")
(H / "index.html").write_text(page)
