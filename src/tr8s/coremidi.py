"""
Layer 1b — CoreMIDI transport for macOS.

`transport.Transport` is written against an ALSA rawmidi file descriptor, which
does not exist on macOS. This subclass keeps every byte of the protocol layer
and replaces only the I/O: CoreMIDI input/output pairs through python-rtmidi.

The machine exposes two ports and their roles are not stable across driver
reloads: "TR-8S" carries clock and notes, while "TR-8S CTRL" is the editor port
that answers SysEx. After a power cycle the machine can answer SysEx on CTRL
only, so this class opens both: SysEx goes to CTRL, notes/clock go to the main
port, and both inputs are merged for the protocol reader.
"""

from __future__ import annotations

import os
import queue
import threading

from .transport import DEFAULT_DEVICE_ID, Transport, TransportError

DEFAULT_PORT = "TR-8S"
DEFAULT_SYSEX_PORT = "TR-8S CTRL"


class CoreMidiTransport(Transport):
    def __init__(self, port: str | None = None,
                 device_id: int = DEFAULT_DEVICE_ID,
                 sysex_port: str | None = None):
        super().__init__(
            path=port or os.environ.get("TR8S_MIDI_PORT") or DEFAULT_PORT,
            device_id=device_id)
        self.sysex_port = (sysex_port or os.environ.get("TR8S_SYSEX_PORT")
                           or DEFAULT_SYSEX_PORT)
        self._in = None
        self._out = None
        self._in_ctrl = None
        self._out_ctrl = None
        self._q: queue.Queue[bytes] = queue.Queue()
        self._send_lock = threading.Lock()

    # ------------------------------------------------------------ lifecycle

    def open(self):
        if self._in is not None:
            return
        try:
            import rtmidi
        except ImportError as e:
            raise TransportError(
                "python-rtmidi is needed for MIDI on macOS: "
                "pip install 'tr8s[macos]'") from e
        want = self.path or DEFAULT_PORT
        midi_in = rtmidi.MidiIn()
        midi_out = rtmidi.MidiOut()
        in_names = midi_in.get_ports()
        out_names = midi_out.get_ports()
        in_name = self._pick(in_names, want)
        out_name = self._pick(out_names, want)
        if in_name is None or out_name is None:
            midi_in.delete()
            midi_out.delete()
            raise TransportError(
                f"MIDI port {want!r} not found. CoreMIDI sees inputs "
                f"{in_names} and outputs {out_names}. Check that the TR-8S is "
                f"on, the Roland driver is installed, and no other app holds it.")
        ctrl_in = ctrl_out = None
        try:
            # Clock, active sensing and channel messages are all needed: the
            # studio follows playback from the clock and the notes.
            midi_in.ignore_types(sysex=False, timing=False, active_sense=False)
            midi_in.set_callback(self._on_midi)
            midi_in.open_port(in_names.index(in_name))
            midi_out.open_port(out_names.index(out_name))

            # The editor port, when present, is what answers SysEx.
            ctrl_want = self.sysex_port
            if ctrl_want and ctrl_want != in_name \
                    and ctrl_want in in_names and ctrl_want in out_names:
                ctrl_in = rtmidi.MidiIn()
                ctrl_out = rtmidi.MidiOut()
                ctrl_in.ignore_types(sysex=False, timing=False,
                                     active_sense=False)
                ctrl_in.set_callback(self._on_midi)
                ctrl_in.open_port(in_names.index(ctrl_want))
                ctrl_out.open_port(out_names.index(ctrl_want))
        except Exception as e:
            for port in (midi_in, midi_out, ctrl_in, ctrl_out):
                if port is not None:
                    try:
                        port.close_port()
                        port.delete()
                    except Exception:
                        pass
            raise TransportError(f"could not open MIDI ports: {e}") from e
        self._in, self._out = midi_in, midi_out
        self._in_ctrl, self._out_ctrl = ctrl_in, ctrl_out
        self.path = in_name
        self._q = queue.Queue()
        self._stop.clear()
        self._buf.clear()
        self._in_sysex = False
        self._thread = threading.Thread(target=self._reader, daemon=True,
                                        name="tr8s-coremidi")
        self._thread.start()

    def _pick(self, names: list[str], want: str) -> str | None:
        if want in names:
            return want
        # A TR-8S port that is not the CTRL port is the useful one.
        mains = [n for n in names
                 if "TR-8S" in n.upper() and "CTRL" not in n.upper()]
        return mains[0] if mains else None

    def _on_midi(self, event, data=None):
        # RtMidi calls this on its own thread with a complete message. Queue it
        # and let the protocol reader consume it in arrival order.
        message, _delta = event
        if message:
            self._q.put(bytes(message))

    def _reader(self):
        while not self._stop.is_set():
            try:
                chunk = self._q.get(timeout=0.05)
            except queue.Empty:
                continue
            if chunk:
                self._ingest(chunk)

    def close(self):
        self._stop.set()
        th = self._thread
        if th is not None:
            th.join(timeout=1.0)
            self._thread = None
        for port in (self._in, self._out, self._in_ctrl, self._out_ctrl):
            if port is None:
                continue
            try:
                port.close_port()
                port.delete()
            except Exception:
                pass
        self._in = self._out = None
        self._in_ctrl = self._out_ctrl = None

    # ------------------------------------------------------------------- io

    def send(self, msg: bytes):
        if not msg:
            return
        # SysEx is the editor protocol; notes, clock and transport go to the
        # performance port so the machine actually plays them.
        out = self._out_ctrl if (msg[0] == 0xF0 and self._out_ctrl is not None) \
            else self._out
        if out is None:
            raise TransportError("the MIDI port is not open")
        with self._send_lock:
            try:
                out.send_message(list(msg))
            except Exception as e:
                raise TransportError(f"MIDI send failed: {e}") from e
