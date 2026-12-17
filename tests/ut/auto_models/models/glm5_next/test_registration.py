# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Registration smoke test for the GLM model adapter."""

from types import SimpleNamespace
import unittest

import pytest

pytest.importorskip("transformers.models.glm5_next.modeling_glm5_next")

# The spec is declared with the optional Transformers model.
# pylint: disable=wrong-import-position
from hyper_parallel.models.glm5_next.glm5_next_training_spec import MODEL_SPEC
from hyper_parallel.models.module_build import resolve_effective_model_spec
from hyper_parallel.models.registry import get_model_adapter


class TestRegistration(unittest.TestCase):
    """Verify model-family lookup through lazy discovery."""

    def test_registration(self) -> None:
        """Feature: Coexisting GLM registrations.
        Description: Resolve by architecture and family.
        Expectation: Training and legacy keys resolve independently.
        """
        config = SimpleNamespace(model_type="glm5_next_training", architectures=[MODEL_SPEC.architecture])
        self.assertIs(resolve_effective_model_spec(config, MODEL_SPEC), MODEL_SPEC)
        self.assertIs(get_model_adapter("glm5_next_training"), MODEL_SPEC)
        self.assertIs(get_model_adapter("Glm5NextTrainingForConditionalGeneration"), MODEL_SPEC)
        legacy = get_model_adapter("glm5_next")
        self.assertIsNot(legacy, MODEL_SPEC)
        self.assertIs(get_model_adapter("Glm5NextForConditionalGeneration"), legacy)
        self.assertEqual(legacy.model_type, "glm5_next")
        self.assertIs(resolve_effective_model_spec(config), MODEL_SPEC)
        self.assertIs(resolve_effective_model_spec(SimpleNamespace(model_type="glm5_next")), legacy)
