"""Everything an eval needs on Roboflow before a run: dataset, Cases, checks, the eval itself.

Each is looked up by its name first, so that a second run makes nothing twice.
"""
import urllib.error
import urllib.parse
import urllib.request

from eval_cases import CASES_FOLDER, Case
from eval_service import (
    LONG_ERROR, SHORT_ERROR, Service, id_of_named, new_id, shorten, stop)
from eval_spec import DATASET, EVALS, PICTURE_INPUTS, binding, dataset_body, spec, subject

PICTURE_STORAGE = "storage.googleapis.com"       # the only place pictures are uploaded to
UPLOAD_TIMEOUT = 300             # seconds to wait for the upload of a picture


def check(service: Service, which: str) -> None:
    """Store what the service offers, and stop if it does not accept the checks of the eval."""
    service.call("GET", "/capabilities", save_as="capabilities.json")
    service.call("GET", "/openapi.json", save_as="openapi.json")
    service.call("GET", "/evaluators", save_as="evaluators.json")
    service.call("GET", "/schemas/subject", save_as="schema_subject.json")
    service.call("GET", "/schemas/case", save_as="schema_case.json")
    verdict = service.call(
        "POST", "/specs/validate", {"spec": spec(which)}, save_as="spec_validate.json")
    if verdict.get("valid") is False:
        stop("the checks are not accepted: " + shorten(verdict, LONG_ERROR))


def put_picture(upload_url: str, headers: dict[str, str], data: bytes, file_name: str) -> None:
    """Upload a picture to the signed address the service gave, straight to Google's storage."""
    address = urllib.parse.urlsplit(upload_url)
    host = address.hostname
    if address.scheme != "https" or not (host or "").endswith(PICTURE_STORAGE):
        stop("the upload address is on %s, not Google storage: nothing was uploaded" % host)
    request = urllib.request.Request(upload_url, data, headers, method="PUT")
    try:
        urllib.request.urlopen(request, timeout=UPLOAD_TIMEOUT).close()
    except urllib.error.HTTPError as error:
        # The address itself is never shown: it is a pass to the storage.
        stop("upload of %s: HTTP %d" % (file_name, error.code))


def upload(service: Service, dataset: str, file_name: str) -> str:
    """Upload a picture from cases/ to the dataset. Returns the id under which a Case names it."""
    data = (CASES_FOLDER / file_name).read_bytes()
    uploads = "/eval-datasets/%s/case-assets/uploads" % dataset
    upload_place = service.call("POST", uploads, {
        "assetName": file_name, "contentType": "image/jpeg", "expectedSize": len(data)})
    if service.dry_run:
        print("PUT  the signed address in the answer (Google storage, no key, not through the "
              "helper)  %d bytes" % len(data))
    else:
        put_picture(upload_place["uploadUrl"], upload_place.get("requiredHeaders") or {}, data,
                    file_name)
    stored = service.call("POST", "%s/%s/complete" % (uploads, upload_place["uploadId"]), {})
    if not stored.get("artifactId"):
        stop("no artifactId in the answer: " + shorten(stored, SHORT_ERROR))
    return stored["artifactId"]


def find_or_make_dataset(service: Service) -> str:
    """The id of the dataset, which is made if there is none with its name."""
    dataset = id_of_named(service.all_rows("/eval-datasets"), DATASET)
    if dataset:
        return dataset
    answer = service.call("POST", "/eval-datasets", dataset_body(), save_as="dataset.json")
    return new_id(answer, "evalDataset", "dataset")


def make_case(service: Service, dataset: str, case: Case) -> str:
    """Upload a Case's pictures and add it to the dataset. case: a line of cases.json."""
    pictures = {}
    for input_name in PICTURE_INPUTS:
        for index, file_name in enumerate(case[input_name]["files"]):
            # The inputs are called film, film_2, film_3, film_4 and strips, strips_2.
            numbered_name = input_name + ("_%d" % (index + 1) if index else "")
            pictures[numbered_name] = {"artifactId": upload(service, dataset, file_name)}
    # Slices are the groups by which the app can split the results.
    slices = [case["clip"], case["label"] + "-label",
              "tuned-on" if case["tuned_on"] else "not-tuned-on"]
    body = {"name": case["name"], "inputs": {**pictures, **case["inputs"]},
            "groundTruth": case["truth"], "slices": slices}
    answer = service.call("POST", "/eval-datasets/%s/cases" % dataset, body)
    case_id = new_id(answer, "case")
    if not service.dry_run:
        print("case", case["name"], flush=True)
    return case_id


def find_or_make_cases(service: Service, dataset: str, cases: list[Case]) -> dict[str, str]:
    """{case name: its id} for all Cases; those the dataset does not have yet are added."""
    rows = service.all_rows("/eval-datasets/%s/cases" % dataset)
    already_there = {row.get("name"): row["id"] for row in rows}
    ids = {}
    for case in cases:
        name = case["name"]
        if name not in already_there:
            already_there[name] = make_case(service, dataset, case)
        ids[name] = already_there[name]
    return ids


def find_or_make_checks(service: Service, which: str) -> str:
    """The id of the eval's checks, which are made if there are none with its name."""
    name = EVALS[which].name
    checks = id_of_named(service.all_rows("/specs"), name)
    if checks:
        return checks
    answer = service.call(
        "POST", "/specs", {"name": name, "spec": spec(which)}, save_as="spec.json")
    return new_id(answer, "spec")


def check_bindings(service: Service, workflows: list[str], checks: str, dataset: str) -> None:
    """Stop if the service finds that a Workflow does not fit the checks and the dataset."""
    for workflow in workflows:
        body = {"specId": checks, "evalDatasetId": dataset,
                "subject": subject(workflow), "bindingSet": binding(workflow)}
        verdict = service.call(
            "POST", "/bindings/validate", body, save_as="binding_%s.json" % workflow)
        if verdict.get("valid") is False:
            stop("%s does not fit the checks: %s" % (workflow, shorten(verdict, LONG_ERROR)))


def find_or_make_eval(service: Service, which: str, checks: str, dataset: str) -> str:
    """The id of the eval, which is made if there is none with its name."""
    name, workflows = EVALS[which]
    existing = id_of_named(service.all_rows(""), name)
    if existing:
        return existing
    body = {"name": name, "specId": checks, "evalDatasetId": dataset,
            "subject": subject(workflows[0])}
    return new_id(service.call("POST", "", body, save_as="eval.json"), "eval")
