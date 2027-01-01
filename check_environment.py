"""Verify the published dependency versions and the Tk desktop runtime."""
import sys
import struct
assert sys.version_info[:2] == (3, 12) and struct.calcsize('P') == 8, '64-bit Python 3.12 required'
if '--python-only' in sys.argv:
    print('Python 3.12 (64-bit) OK')
    raise SystemExit(0)
from importlib.metadata import version
import av
assert 'libx264' in av.codecs_available, 'H.264 encoder missing'
import cv2
import numpy as np
import tkinter as tk

assert sys.version_info[:2] == (3, 12) and struct.calcsize('P') == 8
for name, expected in [('av', '17.1.0'), ('numpy', '2.5.4'), ('opencv-python', '5.0.0.93')]:
    assert version(name) == expected, f'{name}: expected {expected}, got {version(name)}'
    print(f'{name}: {version(name)}')
root = tk.Tk()
root.withdraw()
if '--multi-disc' in sys.argv:
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure

    assert version('matplotlib') == '3.11.2', 'matplotlib 3.11.2 required'
    canvas = FigureCanvasTkAgg(Figure(figsize=(1, 1)), master=root)
    canvas.draw()
    canvas.get_tk_widget().destroy()
    print('Matplotlib and TkAgg checks passed.')
root.update_idletasks()
root.destroy()
image = np.zeros((32, 32, 3), np.uint8)
ok, encoded = cv2.imencode('.jpg', image)
assert ok and cv2.imdecode(encoded, cv2.IMREAD_COLOR).shape == image.shape
print('Python, NumPy, OpenCV, JPEG and Tk checks passed.')
