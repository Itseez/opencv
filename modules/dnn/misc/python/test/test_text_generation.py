#!/usr/bin/env python

'''
Self-contained Python binding tests for cv.dnn.TextGenerationModel.
'''

import os
import struct
import tempfile
import shutil
import cv2 as cv
import numpy as np

from tests_common import NewOpenCVTests


def _varint(v):
    out = bytearray()
    v &= 0xFFFFFFFFFFFFFFFF
    while v >= 0x80:
        out.append((v & 0x7F) | 0x80)
        v >>= 7
    out.append(v)
    return bytes(out)


def _field_varint(field, v):
    return _varint((field << 3) | 0) + _varint(v)


def _field_bytes(field, data):
    return _varint((field << 3) | 2) + _varint(len(data)) + data


def _value_info(name, elem_type, dims):
    shape = b""
    for d in dims:
        if isinstance(d, int):
            dim_msg = _field_varint(1, d)
        else:
            dim_msg = _field_bytes(2, d.encode("utf-8"))
        shape += _field_bytes(1, dim_msg)
    tensor_type = _field_varint(1, elem_type) + _field_bytes(2, shape)
    type_proto = _field_bytes(1, tensor_type)
    return _field_bytes(1, name.encode("utf-8")) + _field_bytes(2, type_proto)


def _float_tensor(name, dims, vals):
    msg = b"".join(_field_varint(1, d) for d in dims)
    msg += _field_varint(2, 1)  # FLOAT
    msg += _field_bytes(8, name.encode("utf-8"))
    raw = struct.pack("<" + "f" * len(vals), *vals)
    msg += _field_bytes(9, raw)
    return msg


def _int64_tensor(name, dims, vals):
    msg = b"".join(_field_varint(1, d) for d in dims)
    msg += _field_varint(2, 7)  # INT64
    msg += _field_bytes(8, name.encode("utf-8"))
    raw = struct.pack("<" + "q" * len(vals), *vals)
    msg += _field_bytes(9, raw)
    return msg


def _int_attr(name, val):
    return (
        _field_bytes(1, name.encode("utf-8"))
        + _field_varint(3, val)
        + _field_varint(20, 2)  # INT
    )


def _node(op_type, inputs, outputs, name, attrs=()):
    msg = b"".join(_field_bytes(1, s.encode("utf-8")) for s in inputs)
    msg += b"".join(_field_bytes(2, s.encode("utf-8")) for s in outputs)
    msg += _field_bytes(3, name.encode("utf-8"))
    msg += _field_bytes(4, op_type.encode("utf-8"))
    msg += b"".join(_field_bytes(5, a) for a in attrs)
    return msg


def _build_routed_kv_lm_onnx(next_map):
    vocab = len(next_map)
    table = [-10.0] * (vocab * vocab)
    for i, nxt in enumerate(next_map):
        table[i * vocab + nxt] = 10.0
    emb = [float(i + 1) if j == 0 else 0.25 for i in range(vocab) for j in range(4)]

    nodes = [
        _node("Gather", ["E", "input_ids"], ["emb"], "gather_emb", [_int_attr("axis", 0)]),
        _node("Unsqueeze", ["emb", "axis_1"], ["new_kv"], "unsq_kv"),
        _node("Concat", ["past_key_values.0.key", "new_kv"], ["present.0.key"],
              "concat_k", [_int_attr("axis", 2)]),
        _node("Concat", ["past_key_values.0.value", "new_kv"], ["present.0.value"],
              "concat_v", [_int_attr("axis", 2)]),
        _node("Gather", ["W", "input_ids"], ["base_logits"], "gather_logits", [_int_attr("axis", 0)]),
        _node("ReduceSum", ["present.0.key", "axes_123"], ["k_sum"], "sum_k", [_int_attr("keepdims", 0)]),
        _node("Mul", ["k_sum", "zero_scale"], ["k_zero"], "zero_k"),
        _node("Unsqueeze", ["k_zero", "axes_12"], ["k_zero_3d"], "unsq_k"),
        _node("Add", ["base_logits", "k_zero_3d"], ["logits"], "add_k"),
    ]
    graph = b"".join(_field_bytes(1, n) for n in nodes)
    graph += _field_bytes(2, b"py_kv_lm")
    graph += _field_bytes(5, _float_tensor("W", [vocab, vocab], table))
    graph += _field_bytes(5, _float_tensor("E", [vocab, 4], emb))
    graph += _field_bytes(5, _int64_tensor("axis_1", [1], [1]))
    graph += _field_bytes(5, _int64_tensor("axes_12", [2], [1, 2]))
    graph += _field_bytes(5, _int64_tensor("axes_123", [3], [1, 2, 3]))
    graph += _field_bytes(5, _float_tensor("zero_scale", [1], [0.0]))

    graph += _field_bytes(11, _value_info("input_ids", 7, ["batch", "seq"]))
    graph += _field_bytes(11, _value_info("past_key_values.0.key", 1, ["batch", 1, "past_seq", 4]))
    graph += _field_bytes(11, _value_info("past_key_values.0.value", 1, ["batch", 1, "past_seq", 4]))

    graph += _field_bytes(12, _value_info("logits", 1, ["batch", "seq", vocab]))
    graph += _field_bytes(12, _value_info("present.0.key", 1, ["batch", 1, "total_seq", 4]))
    graph += _field_bytes(12, _value_info("present.0.value", 1, ["batch", 1, "total_seq", 4]))

    opset = _field_bytes(1, b"") + _field_varint(2, 13)
    return _field_varint(1, 7) + _field_bytes(7, graph) + _field_bytes(8, opset)


class TextGenerationModelTest(NewOpenCVTests):
    def setUp(self):
        super(TextGenerationModelTest, self).setUp()
        self.tmp_dir = tempfile.mkdtemp(prefix="ocv_py_tgm_")
        with open(os.path.join(self.tmp_dir, "config.json"), "w", encoding="utf-8") as f:
            f.write('{"method": "BPE"}\n')
        # Vocab: a=0, b=1, c=2, d=3, e=4, U+00E2(0xE2)=5, U+0124(0x82)=6, U+00AC(0xAC)=7, x=8, <eos>=9
        tok_json = (
            '{\n'
            '  "added_tokens": [{"id": 9, "content": "<eos>", "special": true}],\n'
            '  "model": {\n'
            '    "type": "BPE",\n'
            '    "vocab": {\n'
            '      "a": 0, "b": 1, "c": 2, "d": 3, "e": 4,\n'
            '      "\\u00e2": 5, "\\u0124": 6, "\\u00ac": 7, "x": 8, "<eos>": 9\n'
            '    },\n'
            '    "merges": []\n'
            '  }\n'
            '}\n'
        )
        with open(os.path.join(self.tmp_dir, "tokenizer.json"), "w", encoding="utf-8") as f:
            f.write(tok_json)

        # a(0)->0xE2(5)->0x82(6)->0xAC(7)->b(1)-><eos>(9); d(3)->e(4)->x(8)-><eos>(9)
        self.onnx_path = os.path.join(self.tmp_dir, "tiny_lm.onnx")
        with open(self.onnx_path, "wb") as f:
            f.write(_build_routed_kv_lm_onnx([5, 9, 9, 4, 8, 6, 7, 1, 9, 9]))

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)
        super(TextGenerationModelTest, self).tearDown()

    def test_streaming_utf8_and_multiturn(self):
        model = cv.dnn.TextGenerationModel(self.onnx_path, self.tmp_dir, cv.dnn.ENGINE_OPENCV)
        model.setMaxNewTokens(8).setStopTokens([9]).setUseKVCache(True)

        model.start("a")
        ids, chunks = [], []
        while not model.isFinished():
            piece, tid = model.step()
            if tid >= 0:
                ids.append(tid)
                chunks.append(piece)

        self.assertEqual(ids, [5, 6, 7, 1])
        self.assertEqual(chunks, ["", "", "\u20ac", "b"])
        self.assertTrue(model.isFinished())

        # Multi-turn continuation reuses active KV-cache.
        model.appendPrompt("d")
        turn2 = ""
        while not model.isFinished():
            piece, _ = model.step()
            turn2 += piece
        self.assertEqual(turn2, "ex")

    def test_parallel_batch_generation_and_streaming(self):
        model = cv.dnn.TextGenerationModel(self.onnx_path, self.tmp_dir, cv.dnn.ENGINE_OPENCV)
        model.setMaxNewTokens(8).setStopTokens([9]).setPadToken(9).setUseKVCache(True)

        batch_out = list(model.generateBatch(["a", "cd"]))
        self.assertEqual(batch_out, ["\u20acb", "ex"])

        model.startBatch(["a", "cd"])
        streamed = ["", ""]
        while True:
            ok, ids, pieces = model.stepBatch()
            if not ok:
                break
            self.assertEqual(len(ids), 2)
            self.assertEqual(len(pieces), 2)
            streamed[0] += pieces[0]
            streamed[1] += pieces[1]
        self.assertEqual(streamed, batch_out)

    def test_token_api_and_getters(self):
        net = cv.dnn.readNetFromONNX(self.onnx_path, cv.dnn.ENGINE_OPENCV)
        model = cv.dnn.TextGenerationModel(net)
        model.setMaxNewTokens(6).setStopTokens([9]).setTemperature(0.0).setSeed(7)
        self.assertEqual(model.getMaxNewTokens(), 6)
        self.assertEqual(list(model.getStopTokens()), [9])
        self.assertEqual(model.getSeed(), 7)
        self.assertTrue(model.getUseKVCache())

        out_ids = list(model.generateTokens([3]))
        self.assertEqual(out_ids, [4, 8])

        with self.assertRaises(cv.error):
            model.generate("a")


if __name__ == "__main__":
    NewOpenCVTests.bootstrap()
