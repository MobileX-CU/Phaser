"""Stand-ins for the hardware that deploy.py talks to: the two cameras replay recorded images, the serial port of the
mirror records the commands. deploy.py, lib/mirror.py and the calibration code themselves run unmodified."""
import sys
import types

import cv2


class Replay:
    """Image pairs to replay and the mirror commands sent for each."""

    def __init__(self, pairs):
        self.pairs = pairs
        self.index = -1
        self.commands = {}
        self.wire = []


class FakeSerial:
    """serial.Serial of the Optotune mirror: answers OK and records 'xy= x;y'."""

    replay = None

    def __init__(self, *args, **kwargs):
        self.settings = (args, kwargs)

    def write(self, data):
        text = data.decode().strip()
        self.replay.wire.append(text)
        if text.startswith("xy=") and self.replay.index >= 0:
            x, y = text[3:].split(";")
            self.replay.commands.setdefault(self.replay.index, (float(x), float(y)))

    def readline(self):
        return b"OK\r\n"

    def reset_output_buffer(self):
        return None

    def reset_input_buffer(self):
        return None


def install(replay):
    """Register the stand-in modules vmbpy (camera SDK) and lib.vxcam (camera wrapper), and the fake serial port."""
    import serial

    FakeSerial.replay = replay
    serial.Serial = FakeSerial

    class VmbSystem:
        @classmethod
        def get_instance(cls):
            return cls()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def get_all_cameras(self):
            return ["left", "right"]

    class PixelFormat:
        Mono8 = "Mono8"
        Bgr8 = "Bgr8"

    class VXCam:
        def __init__(self, index=0):
            self.side = index
            self._latest = True

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def start(self):
            return None

        def pop(self, _pixel_format):
            if self.side == 0:
                if replay.index + 1 >= len(replay.pairs):
                    raise KeyboardInterrupt  # deploy.py ends its loop on Ctrl-C
                replay.index += 1
            return cv2.imread(replay.pairs[replay.index][self.side])

    vmbpy = types.ModuleType("vmbpy")
    vmbpy.VmbSystem = VmbSystem
    vmbpy.PixelFormat = PixelFormat
    vxcam = types.ModuleType("lib.vxcam")
    vxcam.VXCam = VXCam
    sys.modules["vmbpy"] = vmbpy
    sys.modules["lib.vxcam"] = vxcam
