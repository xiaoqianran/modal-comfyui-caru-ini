"""CPU gates for opt-in dual-resident checkpoint cache."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from vendor_nodes import ming_design_chain as nodes
from vendor_nodes.ming_design_chain.residency import (
    DualResidentModel, validate_admission, inspect_model, GIB
)


class DualResidentTests(unittest.TestCase):
    def cache(self):
        values = {}
        def loader(kind):
            obj = object()
            values[kind] = obj
            return obj
        load = Mock(side_effect=loader)
        admission = Mock(return_value={"free_bytes": 50*GIB})
        release = Mock()
        events = []
        cache = DualResidentModel(load, release, ".", (nodes.DESIGN, nodes.LAYER),
                                  admission, lambda value: {"model_id": id(value)},
                                  lambda path: 50*GIB, events.append)
        return cache, load, admission, release, events

    def test_two_loads_across_three_prompt_pairs(self):
        cache, load, admission, release, events = self.cache()
        for _ in range(3):
            for kind in (nodes.DESIGN, nodes.DESIGN, nodes.LAYER, nodes.LAYER):
                cache.get(kind)
                cache.verify(kind, "after_generation")
        self.assertEqual(load.call_count, 2)
        self.assertEqual(len(cache.values), 2)
        self.assertEqual(events[-1]["load_counts"], {nodes.DESIGN:1,nodes.LAYER:1})
        self.assertEqual(events[-1]["models"], events[7]["models"])
        self.assertEqual(admission.call_args_list[0].args[0],124*GIB)
        release.assert_not_called()

    def test_oom_poison_never_fallback_or_reload(self):
        cache, load, admission, release, events = self.cache()
        cache.get(nodes.DESIGN)
        load.side_effect = RuntimeError("CUDA out of memory")
        with self.assertRaisesRegex(RuntimeError, "out of memory"):
            cache.get(nodes.LAYER)
        self.assertTrue(cache.failed)
        self.assertEqual(cache.values,{})
        with self.assertRaisesRegex(RuntimeError,"poisoned"):
            cache.get(nodes.DESIGN)
        self.assertEqual(load.call_count,2)
        release.assert_called_once()

    def test_inference_failure_poison(self):
        cache, load, admission, release, events = self.cache()
        with patch.object(nodes, "_CACHE", cache), patch.object(nodes,"_run_impl",side_effect=RuntimeError("OOM")):
            with self.assertRaisesRegex(RuntimeError,"OOM"):
                nodes._run(nodes.DESIGN,prompt="x",seed=42)
        self.assertTrue(cache.failed)

    def test_identity_change_is_refused(self):
        cache,*_=self.cache()
        cache.get(nodes.DESIGN)
        cache.values[nodes.DESIGN]=object()
        with self.assertRaisesRegex(RuntimeError,"identity changed"):
            cache.get(nodes.DESIGN)
        self.assertTrue(cache.failed)

    def test_admission_rejects_wrong_device_or_headroom(self):
        validate_admission(178*GIB,140*GIB,"NVIDIA B200",1,True,134*GIB)
        validate_admission(280*GIB,200*GIB,"NVIDIA B300",1,True,134*GIB)
        for args in (
            (95*GIB,90*GIB,"RTX PRO 6000",1,True,50*GIB),
            (178*GIB,80*GIB,"NVIDIA B200",1,True,134*GIB),
            (178*GIB,170*GIB,"NVIDIA B200",2,True,134*GIB),
            (178*GIB,170*GIB,"NVIDIA B200",1,False,134*GIB),
        ):
            with self.assertRaises(RuntimeError):
                validate_admission(*args)

    def test_deployment_mode_requires_explicit_compatible_gpu(self):
        from runtime_policy import resolve_ming_residency
        workflow = "custom-ming-design-layer"
        self.assertEqual(resolve_ming_residency(workflow, "RTX-PRO-6000", {}), "single")
        self.assertEqual(resolve_ming_residency(workflow, "B200+", {}), "single")
        for gpu in ("B200", "B200+", "B300"):
            self.assertEqual(resolve_ming_residency(workflow, gpu, {"MING_RESIDENCY":"dual"}), "dual")
        for gpu in ("RTX-PRO-6000", "B200:2", "L40S"):
            with self.assertRaises(ValueError):
                resolve_ming_residency(workflow, gpu, {"MING_RESIDENCY":"dual"})
        self.assertEqual(resolve_ming_residency("custom-pika-relay-foley", "B300", {"MING_RESIDENCY":"dual"}), "single")

    def test_inspector_disallows_unexpected_parameter_device_and_offload(self):
        model=Mock()
        model.named_modules.return_value=[("root",SimpleNamespace(_hf_hook=SimpleNamespace(offload=True)))]
        with self.assertRaisesRegex(RuntimeError,"offload"):
            inspect_model((None,None,model,None))
        model.named_modules.return_value=[("root",SimpleNamespace(hf_device_map={"x":"cpu"}))]
        with self.assertRaisesRegex(RuntimeError,"device map"):
            inspect_model((None,None,model,None))
        model.named_modules.return_value=[("root",SimpleNamespace())]
        model.named_parameters.return_value=[("x",SimpleNamespace(device="cpu",is_meta=False))]
        with self.assertRaisesRegex(RuntimeError,"not on CUDA"):
            inspect_model((None,None,model,None))


if __name__ == "__main__":
    unittest.main()
