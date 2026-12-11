import json

from forward import post


def init_context(context):
    pass


def handler(context, event):
    data = event.body
    status, out = post("/click", {"image": data["image"], "pos_points": data.get("pos_points", []),
                                  "neg_points": data.get("neg_points", [])})
    if status != 200:
        return context.Response(body=json.dumps(out), headers={}, content_type="application/json", status_code=500)
    shape = {"points": out["rle"], "group": 0, "source": "semi-auto", "attributes": [],
             "occluded": False, "rotation": 0, "type": "mask"}
    return context.Response(body=json.dumps({"shapes": [shape]}), headers={},
                            content_type="application/json", status_code=200)
