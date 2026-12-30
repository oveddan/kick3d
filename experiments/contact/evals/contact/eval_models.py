"""The decision blocks and models that the hosted service has."""
import urllib.error
import urllib.request
from typing import Any

from eval_service import SHORT_ERROR, JsonObject, open_through_helper, stop

BLOCK_LIST = "serverless.roboflow.com/workflows/blocks/describe"
LIST_TIMEOUT = 120               # seconds to wait for the list of blocks


def list_models(helper: str) -> None:
    """Print every decision block and its models, from the hosted service's own list of blocks."""
    headers = {"X-Keyhelper": "1", "Accept": "application/json"}
    request = urllib.request.Request(helper + "/sdk/" + BLOCK_LIST, None, headers)
    try:
        blocks = open_through_helper(request, LIST_TIMEOUT)["blocks"]
    except urllib.error.HTTPError as error:
        text = error.read().decode("utf8", "replace")[:SHORT_ERROR]
        stop("the list of blocks: HTTP %d %s" % (error.code, text))
    show_models(blocks)


def fixed_values(schema: Any) -> list[Any]:
    """The fixed values a field takes, wherever its JSON schema keeps them; empty if any will do."""
    if isinstance(schema, list):
        values = []
        for part in schema:
            values += fixed_values(part)
        return values
    if not isinstance(schema, dict):
        return []
    if "enum" in schema:
        return schema["enum"]
    if "const" in schema:
        return [schema["const"]]
    return fixed_values(schema.get("anyOf") or schema.get("oneOf") or schema.get("allOf") or [])


def show_models(blocks: list[JsonObject]) -> None:
    """Print each block with "decision" in its type or name, and the values its fields take."""
    for block in blocks:
        schema = block.get("block_schema") or {}
        block_type = block.get("manifest_type_identifier", "?")
        name = block.get("human_friendly_block_name") or schema.get("name") or ""
        if "decision" not in (block_type + " " + name).lower():
            continue
        print(block_type, "-", name)
        fields = schema.get("properties", {})
        for field in ("model_version", "question_type", "task_type"):
            if field in fields:
                values = ", ".join(map(str, fixed_values(fields[field])))
                print("   %s: %s" % (field, values or "any (a selector or free text)"))
