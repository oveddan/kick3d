"""The `roboflow` Python SDK through keyhelper.py: the SDK never holds the key.

    import roboflow_sdk
    roboflow, rfapi, KEY = roboflow_sdk.load()       # before anything else imports roboflow
    workspace = roboflow.Roboflow(api_key=KEY).workspace()

The SDK reads its addresses from the environment when it is imported (roboflow/config.py: API_URL, SERVERLESS_URL and the like). load() points them at
the helper, http://127.0.0.1:PORT/sdk/<real host>, and gives a placeholder key, which the helper drops before it adds the real one as a header.
Only the calls in SDK_CALLS (keyhelper.py) work; others come back as 403. Signed upload and download addresses are used directly, without a key.
"""
import os
import sys

import client

KEY = "held-by-keyhelper"       # lower case on purpose: the SDK takes an all-capitals key for a dummy


def load():
    if any(name == "roboflow" or name.startswith("roboflow.") for name in sys.modules):
        raise RuntimeError("roboflow was imported before roboflow_sdk.load(): its addresses are already fixed")
    if not client.available("roboflow"):
        raise SystemExit("STOP: no key helper with the roboflow key answers at $%s. This script never reads a key itself." % client.ENV)
    base = client._base()
    for name, host in (("API_URL", "api"), ("SERVERLESS_URL", "serverless"), ("OBJECT_DETECTION_URL", "serverless"), ("INSTANCE_SEGMENTATION_URL", "serverless")):
        os.environ[name] = "%s/sdk/%s.roboflow.com" % (base, host)
    os.environ["ROBOFLOW_API_KEY"] = KEY                                     # so that no other key can be picked up from the environment
    os.environ["ROBOFLOW_CONFIG_DIR"] = os.devnull + "/none"                 # ... or from a saved login
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1,localhost"
    import roboflow
    from roboflow.adapters import rfapi
    import requests

    def send(session, method, url, **kwargs):
        if url.startswith(base + "/"):                                       # the helper refuses calls without this header (browser protection)
            kwargs["headers"] = dict(kwargs.get("headers") or {}, **{"X-Keyhelper": "1"})
        return plain(session, method, url, **kwargs)

    plain, requests.Session.request = requests.Session.request, send         # every SDK call ends here
    assert rfapi.API_URL.startswith(base)
    return roboflow, rfapi, KEY
