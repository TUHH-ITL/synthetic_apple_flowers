"""Dump CVAT polygon shapes (with image file and size) as JSON for build_real_wood_masks.py.

Runs inside the CVAT server's Django shell; prints JSON to stdout:

    docker exec -i cvat_server sh -c 'cd /home/django && TASKS=1,2 python3 manage.py shell' \
        < scripts/dump_cvat_shapes.py > SHAPES.json
"""
import json
import os
import sys

from cvat.apps.engine.models import LabeledShape, Task

out = []
for tid in [int(t) for t in os.environ.get("TASKS", "1,2").split(",")]:
    task = Task.objects.get(id=tid)
    ims = {im.frame: im for im in task.data.images.all()}
    for s in LabeledShape.objects.filter(job__segment__task_id=tid).select_related("label").order_by("id"):
        im = ims[s.frame]
        out.append(dict(id=s.id, task=tid, frame=s.frame, file=im.path, size=[im.width, im.height],
                        label=s.label.name, type=s.type, z=s.z_order, points=list(s.points),
                        source=s.source, occluded=s.occluded, outside=s.outside))
sys.stdout.write(json.dumps(out))
