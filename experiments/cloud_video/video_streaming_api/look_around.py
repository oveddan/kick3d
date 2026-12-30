"""The Python block of time_stream.py that says where it runs.

Not imported by the Workflow: time_stream.py puts this text into the definition, and Roboflow's side
runs it. It returns names of environment variables, never their values, except those of regions.
"""
import os
import time

# parts of names that tell something about the machine or the service
PLACE_HINTS = ("MODAL", "WEBEXEC", "WEBRTC", "REGION", "SANDBOX", "GVISOR", "KUBERNETES", "CLOUD",
               "POD_", "CUSTOM_PYTHON")
REGION_HINT = "REGION"
MILLISECONDS = 1000             # in a second
CALLS = {"count": 0}            # kept between frames, wherever this code stays loaded


def look_around(self: object, image: "WorkflowImageData") -> dict[str, dict]:
    """How often this ran, how long it took and what hints there are of the place.

    count_on_self stays 1 if every call gets a new `self`, as in the external sandbox.
    """
    start = time.time()
    CALLS["count"] += 1
    self.kick3d_count = getattr(self, "kick3d_count", 0) + 1
    names = sorted(name for name in os.environ if any(hint in name for hint in PLACE_HINTS))
    return {"seen": {
        "count": CALLS["count"],
        "count_on_self": self.kick3d_count,
        "brightness": float(image.numpy_image.mean()),
        "environment_names": names,
        "regions": {name: os.environ[name] for name in names if REGION_HINT in name},
        "ms": round(MILLISECONDS * (time.time() - start), 2)}}
