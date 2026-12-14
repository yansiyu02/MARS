import copy
import json
from pathlib import Path
import tempfile
import types
import unittest
from launch_support import make_llm_factory, observe_result_builder


class LaunchSupportTests(unittest.TestCase):
    def test_native_config_only_and_original_instance(self):
        with tempfile.TemporaryDirectory() as directory:
            received = []
            instances = []
            def native(*args, **kwargs):
                received.append((args, copy.deepcopy(kwargs)))
                config = types.SimpleNamespace(**kwargs['attention_config'])
                result = types.SimpleNamespace(llm_engine=types.SimpleNamespace(vllm_config=types.SimpleNamespace(attention_config=config)))
                instances.append(result)
                return result
            caller = {'model': 'local-model', 'dtype': 'bfloat16', 'gpu_memory_utilization': .8}
            before = copy.deepcopy(caller)
            result = make_llm_factory(native, Path(directory) / 'engines.jsonl')(**caller)
            self.assertIs(result, instances[0])
            self.assertEqual(caller, before)
            self.assertEqual(received[0][1], {**before, 'attention_config': {'backend': 'FLASH_ATTN', 'flash_attn_version': 2}})

    def test_conflicting_config_rejected(self):
        def never_called(*args, **kwargs):
            self.fail('Constructor must not run on conflicting settings')
        wrapped = make_llm_factory(never_called, '/tmp/unused_mars_test.jsonl')
        for options in [{'attention_config': {'flash_attn_version': 3}}, {'attention_config': {'backend': 'FLASHINFER'}}, {'attention_backend': 'FLASH_ATTN'}]:
            with self.assertRaises(ValueError):
                wrapped(**options)

    def test_result_observer_preserves_objects(self):
        with tempfile.TemporaryDirectory() as directory:
            query = object()
            result = {'dataset_id': 'example', 'top_k': [{'candidate_id': 'a', 'rank': 1}]}
            before = copy.deepcopy(result)
            def original(*args, **kwargs):
                self.assertIs(kwargs['query'], query)
                return result
            path = Path(directory) / 'records.jsonl'
            observed = observe_result_builder(original, path)(query=query)
            self.assertIs(observed, result)
            self.assertEqual(result, before)
            self.assertEqual(json.loads(path.read_text()), before)

    def test_round_trace_does_not_change_original_rounds(self):
        with tempfile.TemporaryDirectory() as directory:
            result = {'dataset_id': 'example'}
            rounds = [{'round': 1, 'actor_top_k': [{'candidate_id': 'a'}]}]
            before = copy.deepcopy(rounds)
            query = types.SimpleNamespace(dataset_id='example')
            trace = Path(directory) / 'trace.jsonl'
            observed = observe_result_builder(lambda **kwargs: result, Path(directory) / 'records.jsonl', trace)(query=query, query_index=0, rounds=rounds, actor_output={}, critic_output={})
            self.assertIs(observed, result)
            self.assertEqual(rounds, before)
            self.assertEqual(json.loads(trace.read_text())['rounds'], before)

    def test_original_exception_is_not_replaced(self):
        error = RuntimeError('original failure')
        def original():
            raise error
        try:
            observe_result_builder(original, '/tmp/unused_mars_result.jsonl')()
        except RuntimeError as caught:
            self.assertIs(caught, error)
        else:
            self.fail('Expected original failure')


if __name__ == '__main__':
    unittest.main()
