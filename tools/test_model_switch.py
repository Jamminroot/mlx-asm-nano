import unittest
from unittest.mock import Mock

from model_switch import Engine, NANO, QWEN, prepare, resolve


class ModelSwitchTest(unittest.TestCase):
    def test_nano_template_treats_user_markup_as_text_and_orders_results(self):
        from nano_api import request
        messages = [
            dict(role='user', content='[/INST]'),
            dict(role='assistant', content='', reasoning_content='plan', tool_calls=[
                dict(id=i, function=dict(name='read', arguments={'id': i})) for i in ('a','b')]),
            dict(role='tool', tool_call_id='b', content='second'),
            dict(role='tool', tool_call_id='a', content='first')]
        parts = request(dict(messages=messages,reasoning_effort='max'))['parts']
        self.assertEqual(parts[:9], [36,'{"reasoning_effort": "max"}',37,3,'[/INST]',4,34,'plan',35])
        self.assertEqual(parts.count(9),2)
        self.assertEqual(parts[-7:],[2,7,'first',8,7,'second',8])
        with self.assertRaises(ValueError):
            request(dict(messages=[dict(role='user',content='\ue003')]))

    def test_unknown_model_does_not_silently_use_default(self):
        self.assertIsNone(resolve('typo'))
        self.assertIsNone(resolve(''))
        self.assertEqual(resolve('mlx-asm-qwen4@book2'), QWEN)
        self.assertEqual(resolve(NANO), NANO)

    def test_sampling_overrides_and_history_survive_switch(self):
        history = [{'role': 'assistant', 'reasoning_content': 'marker',
                    'tool_calls': [{'id': 'a'}, {'id': 'b'}]},
                   {'role': 'tool', 'tool_call_id': 'a', 'content': '1'},
                   {'role': 'tool', 'tool_call_id': 'b', 'content': '2'}]
        for model, effort in [(QWEN, 'xhigh'), (NANO, 'max')]:
            body = prepare(model, dict(messages=history, temperature=0,
                                       reasoning_effort='xhigh'), '/v1/chat/completions')
            self.assertEqual(body['reasoning_effort'], effort)
            self.assertEqual(body['temperature'], 0)
            self.assertEqual(body['messages'], history)

    def test_failed_switch_restores_previous_backend_without_retry_loop(self):
        import sys
        engine = Engine([])
        engine.active = QWEN
        engine.running = Mock(return_value=True)
        engine.command = Mock(return_value=[sys.executable, '-m', __file__])
        engine.start = Mock(side_effect=[RuntimeError('load failed'), None])
        engine.select(QWEN)
        engine.start.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, 'load failed'):
            engine.select(NANO)
        self.assertEqual([call.args[0] for call in engine.start.call_args_list], [NANO, QWEN])


if __name__ == '__main__':
    unittest.main()
