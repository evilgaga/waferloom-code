"""template of a driver-format submission (agent/prompts/format_api.md)"""
import numpy as np
from kernelgen import DriverFormat


class MyFormat(DriverFormat):
    name = "myfmt"

    def pack(self, tile):
        raise NotImplementedError

    def csl_header(self, d):
        raise NotImplementedError

    def csl_loop(self, body):
        raise NotImplementedError

    def py_iter(self, s, d):
        raise NotImplementedError
