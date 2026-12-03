# DepthBridge

DepthBridge converts Hugging Face Qwen3 causal language models to DeepCrossAttention
with independent query, key, and value routing and a two-layer history window by default.
The Linux x86-64 environment uses PyTorch CUDA 13.0.

## Install and test

```bash
uv sync --locked
uv run --locked pytest -q
```

The tests cover initialization parity, router learning, checkpointing, model
serialization, and KV-cache decoding.

## Convert and save

```python
import depthbridge
from transformers import AutoModelForCausalLM, AutoTokenizer

source = "Qwen/Qwen3-0.6B-Base"
revision = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
destination = "checkpoints/qwen3-0.6b-2dca"

model = depthbridge.DCAQwen3ForCausalLM.from_base_pretrained(
    source, revision=revision, dca_window=2, dtype="bfloat16"
)
model.save_pretrained(destination)
AutoTokenizer.from_pretrained(source, revision=revision).save_pretrained(destination)
reloaded = AutoModelForCausalLM.from_pretrained(destination, dtype="bfloat16")
```

Import `depthbridge` before loading a saved DepthBridge model with the Transformers auto classes.

## Benchmark

```bash
uv run --locked python -m depthbridge.benchmark \
  --revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd --device cuda --dtype bfloat16

uv run --locked python -m depthbridge.benchmark \
  --revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd --device cuda --dtype bfloat16 \
  --sequence-length 2048 --batch-size 1 --warmup-steps 10 --steps 200
```

The first command checks whether the converted and original checkpoints produce
the same logits and next-token loss within the reported tolerances. The second
also runs paired optimizer steps on seeded synthetic token batches, reporting
effective tokens per second and peak PyTorch CUDA allocation per model.
Use `--model /path/to/checkpoint` to benchmark a local copy.

## Paired continued pretraining

Place the selected Parquet shards under `data/raw` and use a local copy of
the fixed Qwen3 Base snapshot. The GSM8K and MATH-500 test files supply the
decontamination filter.
[FineMath 4+](https://huggingface.co/datasets/HuggingFaceTB/finemath/tree/e92b25a616738fe95dc186b64dfb19f9c8525594/finemath-4plus)
[FineWeb-Edu 10BT](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT)
[GSM8K main/test](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866/main)
[MATH-500 test](https://huggingface.co/datasets/HuggingFaceH4/MATH-500/blob/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl)

```bash
db_model=/path/to/local/qwen3-0.6b-base

uv run --locked --offline python -m depthbridge.prepare \
  --model "$db_model" \
  --math 'data/raw/finemath/finemath-4plus/*.parquet' \
  --general data/raw/fineweb-edu/sample/10BT/013_00000.parquet \
  --gsm8k data/raw/gsm8k/main/test-00000-of-00001.parquet \
  --math500 data/raw/math500/test.jsonl \
  --output data/packed-30m-seed42

for db_arch in baseline dca; do
  uv run --locked --offline python -m depthbridge.train \
    --model "$db_model" --data data/packed-30m-seed42 \
    --arch "$db_arch" --output "runs/cpt-30m-seed42-$db_arch"
done

uv run --locked --offline python -m depthbridge.compare \
  --baseline runs/cpt-30m-seed42-baseline --dca runs/cpt-30m-seed42-dca
```

Preparation filters benchmark overlaps and removes exact and probable near
duplicates among retained documents across both corpora. It writes checksummed
packed arrays, document provenance, and a seeded 70/30 math and general
training order. Each arm uses the same packed arrays.

For a pilot, pass `--train-tokens 500000` and distinct output directories to
both training commands. Use `--stop-after-steps 8` to save and pause, and then
repeat the command with `--resume` in place of `--stop-after-steps 8`. The
runner keeps the latest resumable checkpoint in each arm's output directory
and logs math and general NLL at evaluation points. The comparison reports
separate estimates at the same training time and the same effective token budget.

For a DCA router learning-rate trial, pass `--router-learning-rate 3e-5` to the
DCA training command. `--learning-rate` sets the backbone peak. Both groups use
the same token-based warmup and decay. With sequence length 2048, batch size 1,
and gradient accumulation 4, `--train-tokens 30000000 --stop-after-steps 1222`
keeps the 30M schedule and saves a checkpoint at 10,005,736 effective tokens.
Pass `--allow-different-git-commits` to `depthbridge.compare` if the baseline was
trained on an earlier compatible revision. The report records both commits.

[DeepCrossAttention, Figure 3 and §3](https://arxiv.org/html/2502.06785v2)

## Upstream attribution

The Qwen3 attention and model wiring in `depthbridge/modeling.py` was adapted
from Hugging Face Transformers 4.57.1. Copyright 2025 The Qwen team, Alibaba
Group and the HuggingFace Inc. team.

<details>
<summary>Apache License 2.0 for the adapted Transformers code</summary>

```text
Copyright 2018- The Hugging Face team. All rights reserved.

                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright [yyyy] [name of copyright owner]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
```

</details>
