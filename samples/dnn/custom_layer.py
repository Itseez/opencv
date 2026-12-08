'''
This sample shows how to define a custom OpenCV deep learning layer in Python.
The layer computes y = scale * x + bias. It is used by a tiny ONNX model that is built
in this script, so no model files are needed.
'''

import struct

import cv2 as cv
import numpy as np

#! [ScaleBiasLayer]
class ScaleBiasLayer(object):
    def __init__(self, params, blobs):
        # Attributes of the ONNX node are passed in params
        self.scale = params['scale']
        self.bias = params['bias']

    # The output has the same shape and data type as the input
    def forward(self, inputs):
        return [inputs[0] * self.scale + self.bias]
#! [ScaleBiasLayer]

#! [Register]
cv.dnn_registerLayer('ScaleBias', ScaleBiasLayer)
#! [Register]


# Helpers that write an ONNX model (protobuf) without the onnx package
def varint(value):
    out = bytearray()
    while value > 0x7f:
        out.append((value & 0x7f) | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)

def integer(field, value):
    return varint(field << 3) + varint(value)

def message(field, *parts):
    body = b''.join(parts)
    return varint(field << 3 | 2) + varint(len(body)) + body

def string(field, value):
    return message(field, value.encode())

def attribute(name, value):
    # AttributeProto: name, f (float), type (1 is FLOAT)
    return message(5, string(1, name), varint(2 << 3 | 5) + struct.pack('<f', value),
                   integer(20, 1))

def value_info(name, shape):
    dims = [message(1, integer(1, size)) for size in shape]
    tensor_type = message(1, integer(1, 1), message(2, *dims))  # 1 is FLOAT
    return string(1, name) + message(2, tensor_type)

def scale_bias_model(shape, scale, bias):
    # A graph with one node Y = ScaleBias(X). ONNX has no such operation, so
    # the node is placed in the custom domain 'opencv.tutorial' and OpenCV
    # creates it using the layer registered above.
    node = message(1, string(1, 'X'), string(2, 'Y'), string(4, 'ScaleBias'),
                   attribute('scale', scale), attribute('bias', bias),
                   string(7, 'opencv.tutorial'))
    graph = message(7, node, string(2, 'graph'),
                    message(11, value_info('X', shape)),
                    message(12, value_info('Y', shape)))
    opset = message(8, integer(2, 13))
    custom_opset = message(8, string(1, 'opencv.tutorial'), integer(2, 1))
    return integer(1, 8) + opset + custom_opset + graph  # ir_version 8


#! [Run]
shape = (1, 3, 4, 4)
model = scale_bias_model(shape, scale=2.0, bias=0.5)
net = cv.dnn.readNetFromONNX(np.frombuffer(model, dtype=np.uint8))

inp = np.random.rand(*shape).astype(np.float32)
net.setInput(inp)
out = net.forward()
#! [Run]

#! [Unregister]
cv.dnn_unregisterLayer('ScaleBias')
#! [Unregister]

print('Output shape:', out.shape)
print('Max difference from scale * input + bias:', np.abs(out - (inp * 2.0 + 0.5)).max())
