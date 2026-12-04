#!/bin/bash
# Download the bark texture library for generate_dataset.py --bark-library:
# five CC0 barks from Poly Haven at 2k (diffuse, OpenGL normal, roughness, AO).
set -eo pipefail
cd "$(dirname "$0")/.."
for id in chinese_hackberry_bark japanese_zelkova_bark trident_maple_bark japanese_camphor_bark bark_bluegum; do
  d=assets/bark_library/$id
  mkdir -p $d
  json=$(curl -sf "https://api.polyhaven.com/files/$id")
  for pair in Diffuse:diffuse nor_gl:normal Rough:roughness AO:ao; do
    url=$(python3 -c "import json,sys; print(json.loads(sys.argv[1])[sys.argv[2]]['2k']['jpg']['url'])" "$json" "${pair%%:*}")
    [ -f $d/${pair##*:}.jpg ] || curl -sf "$url" -o $d/${pair##*:}.jpg
  done
  echo "https://polyhaven.com/a/$id (CC0)" > $d/SOURCE.txt
done
