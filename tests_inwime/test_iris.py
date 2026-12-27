"""Iris observes the real worker and M10 BF16 weights. No external tokenizer or network."""
import asyncio
from concurrent.futures import CancelledError
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from inwime import cli, server
from inwime.engine import Coordinatore
from inwime.iris import Iris, _rate
import tinyqwen


class TokenIds:
    eos = frozenset()

    def __init__(self, path):
        pass

    def encode(self, text):
        return [3, 4, 5]

    def decode(self, ids, **kwargs):
        return 'private-generated-text' * len(ids)


async def get(app, path, token=''):
    messages = []

    async def send(message):
        messages.append(message)

    async def receive():
        return {'type': 'http.request', 'body': b''}

    headers = [(b'authorization', b'Bearer '+token.encode())] if token else []
    await app(dict(type='http', http_version='1.1', method='GET', path=path, scheme='http',
                   query_string=b'', headers=headers), receive, send)
    return messages[0]['status'], messages[-1]['body']


class IrisTest(unittest.TestCase):
    def test_explicit_and_local_only(self):
        parser = cli.build_parser()
        self.assertFalse(parser.parse_args(['serve']).iris)
        self.assertTrue(parser.parse_args(['serve', '--iris']).iris)
        with self.assertRaisesRegex(server.ServeError, 'loopback'):
            server.serve('0.0.0.0', iris=True, allow_non_loopback=True)

    def test_routes_and_separate_capabilities(self):
        m = Iris()
        m.config = {}
        app = server.build_app(None, ['private-api'])
        self.assertEqual(asyncio.run(get(app, '/iris', 'private-api'))[0], 404)
        app.router.routes.extend(m.routes())
        shell = asyncio.run(get(app, '/iris'))[1]
        self.assertIn(b'Monitor inferenza', shell)
        self.assertNotIn(m.viewer.encode(), shell)
        for key in ('', 'private-api', 'wrong'):
            self.assertEqual(asyncio.run(get(app, '/iris/data', key))[0], 401)
        self.assertEqual(asyncio.run(get(app, '/v1/models', m.viewer))[0], 401)
        status, body = asyncio.run(get(app, '/iris/data', m.viewer))
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body), m.snapshot())
        self.assertNotIn(m.viewer.encode(), body)

    def run_engine(self, enabled, path):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, INWIME_COMPUTE_PATH=path), \
                patch('inwime.engine.LlamaTokenizer', TokenIds), patch('inwime.engine.chat.load', return_value=(None, '')):
            engine = Coordinatore('private-model', tinyqwen.generator().write(Path(tmp)/'tiny'), threads=1)
            m = Iris()
            try:
                if enabled:
                    engine.iris = m
                    m.start(engine)
                answers = []
                for n in (4, 4, 1):
                    request = engine.prepare_completion('private-input', n, {'temperature': 0, 'seed': 17},
                                                        context='private-context')
                    answers.append(engine.generate(request).future.result(timeout=30))
                return answers, m.snapshot() if enabled else None
            finally:
                m.close()
                engine.close()
                if enabled:
                    self.assertFalse(m.thread.is_alive())

    def parity(self, path):
        baseline, _ = self.run_engine(False, path)
        answers, data = self.run_engine(True, path)
        self.assertEqual(baseline, answers)
        self.assertNotIn('private-', json.dumps(data))
        self.assertNotIn('token_ids', json.dumps(data))
        self.assertEqual(data['totals']['ok'], 3)
        self.assertEqual(data['totals']['tokens'], 9)
        short, second, first = data['recent']
        self.assertIsNone(short['decode_tps'])
        self.assertGreater(first['first_ns'], 0)
        self.assertGreater(second['decode_tps'], 0)
        self.assertGreater(first['weight_bytes'], 0)
        self.assertEqual(first['weight_bytes'], first['logical_bytes'])
        self.assertLessEqual(second['weight_bytes'], first['weight_bytes'])
        self.assertEqual(second['reused'], answers[1]['diagnostics']['prefix_cache']['reused_tokens'])

    def test_additive_parity(self):
        self.parity('additive')

    def test_frozen_parity(self):
        self.parity('frozen')

    def test_window_errors_and_unavailable_counters(self):
        m = Iris()
        m.config = {}
        with patch('inwime.iris._fields', return_value={}):
            for _ in range(130):
                m._sample(type('Empty', (), {'waiting_count': lambda: 0}))
        self.assertEqual(len(m.samples), 120)
        self.assertIsNone(m.samples[-1]['rss_kib'])
        self.assertIsNone(m.samples[-1]['storage_Bps'])
        self.assertEqual(_rate(55, 5, 2), 25)
        self.assertIsNone(_rate(1, 2, 1))
        for _ in range(40):
            with m.observe(time.monotonic_ns(), 1):
                m.token(0)
        for exc in (CancelledError, RuntimeError):
            with self.assertRaises(exc), m.observe(time.monotonic_ns(), 1):
                raise exc('private-reason')
        self.assertEqual(len(m.recent), 32)
        self.assertEqual(m.totals, dict(ok=40, failed=1, cancelled=1, tokens=40, missed=0))
        self.assertIsNone(m.active)
        self.assertNotIn('private-', json.dumps(m.snapshot()))
