import json

from forward import post


def init_context(context):
    pass


def handler(context, event):
    data = event.body
    status, out = post("/detect", {"image": data["image"], "threshold": float(data.get("threshold", 0.4))})
    return context.Response(body=json.dumps(out), headers={}, content_type="application/json",
                            status_code=200 if status == 200 else 500)
