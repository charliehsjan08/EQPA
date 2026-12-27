#!/bin/bash
# Run on the LOGIN node (needs internet). Downloads the GPT-2 weights (548 MB) into data/gpt2/
# and checks every model file against the SHA256 values in data/asset_manifest.json.
# WikiText-2 (13 MB) and the small tokenizer files are already in the package.
set -euo pipefail
cd "$(dirname "$0")"
BIN=data/gpt2/pytorch_model.bin
WANT=7c5d3f4b8b76583b422fcb9189ad6c89d5d97a094541ce8932dce3ecabde1421
if [ ! -f "$BIN" ] || [ "$(sha256sum "$BIN" | cut -d' ' -f1)" != "$WANT" ]; then
    echo "Downloading GPT-2 weights..."
    curl -fL --retry 4 -o "$BIN.part" https://huggingface.co/gpt2/resolve/main/pytorch_model.bin
    mv "$BIN.part" "$BIN"
fi
cat > /tmp/gpt2_sha_$$.txt <<SUMS
0daed7749b4f02b8f76240d5444551d7b08712dab4d0adb8239c56ba823bb7b4  data/gpt2/config.json
1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5  data/gpt2/merges.txt
5e04eb606e3a1583530a42e36c2a6b6615c86f34fe77e44d9ddeb43ff940931f  data/gpt2/tokenizer_config.json
196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783  data/gpt2/vocab.json
$WANT  $BIN
57947bc7b58df4b19662c0609cc30651bc84328dab5fd588860b752072911789  data/wikitext-2-raw-v1/train/data-00000-of-00001.arrow
8e136ab7130c5fca602eb406ce2557967a974d901b53c4f2992f87b873e0fe5b  data/wikitext-2-raw-v1/validation/data-00000-of-00001.arrow
2b8a3efac7b468cbe6432edba5f55c21e435d93873acc6727431f08d5ed328ea  data/wikitext-2-raw-v1/test/data-00000-of-00001.arrow
SUMS
sha256sum -c /tmp/gpt2_sha_$$.txt
rm -f /tmp/gpt2_sha_$$.txt
echo "Data OK."
