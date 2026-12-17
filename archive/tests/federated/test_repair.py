#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests of the archived repair.py. Not part of the normal test run.

python -m pytest archive/tests/federated/test_repair.py
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples" / "federated" / "vla_study"))

import repair  # noqa: E402


class _Policy:
    """Named parameters like the LoRA policy's: frozen base weights and trainable parts."""

    def __init__(self):
        import torch

        self.params = {
            name: torch.nn.Parameter(torch.zeros(2), requires_grad="lora" in name or "default" in name)
            for name in (
                "vlm.model.vision_model.encoder.layers.0.mlp.fc1.base_layer.weight",
                "vlm.model.vision_model.encoder.layers.0.mlp.fc1.lora_A.default.weight",
                "vlm.model.text_model.layers.0.mlp.up_proj.lora_B.default.weight",
                "vlm_with_expert.lm_expert.layers.0.mlp.up_proj.lora_A.default.weight",
                "model.state_proj.original_module.weight",
                "model.state_proj.modules_to_save.default.weight",
            )
        }

    def named_parameters(self):
        return self.params.items()


def test_repair_trains_only_the_chosen_parts():
    policy = _Policy()
    counts = repair.freeze_other_parts(policy, repair.RUNS["expert_proj"])
    assert counts == {"vision": 0, "language": 0, "expert": 2, "proj": 2}
    trainable = [n for n, p in policy.named_parameters() if p.requires_grad]
    assert len(trainable) == 2 and "lm_expert" in trainable[0] and "modules_to_save" in trainable[1]
    with pytest.raises(RuntimeError, match="nothing to train"):
        repair.freeze_other_parts(policy, ("vision",))  # already frozen


def test_repair_refuses_to_mix_settings(tmp_path):
    repair.fix_settings(tmp_path, {"start_md5": "a", "steps": 5000})
    repair.fix_settings(tmp_path, {"start_md5": "a", "steps": 5000})
    with pytest.raises(SystemExit, match="steps differ"):
        repair.fix_settings(tmp_path, {"start_md5": "a", "steps": 9000})
