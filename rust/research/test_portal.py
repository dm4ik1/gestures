"""Feed the Rust input test a fake portal on a new, private D-Bus. No devices."""
import os
import subprocess
import sys
from threading import Thread
import dbus
import dbus.service
from dbus.mainloop.glib import DBusGMainLoop
from gi.repository import GLib

BASE = '/org/freedesktop/portal/desktop'
REMOTE = 'org.freedesktop.portal.RemoteDesktop'
CAST = 'org.freedesktop.portal.ScreenCast'
PROPERTIES = 'org.freedesktop.DBus.Properties'
EVENTS = []


class Session(dbus.service.Object):
    @dbus.service.method('org.freedesktop.portal.Session', in_signature='', out_signature='')
    def Close(self):
        EVENTS.append(('close',))


class Request(dbus.service.Object):
    @dbus.service.signal('org.freedesktop.portal.Request', signature='ua{sv}')
    def Response(self, status, data):
        pass


class Desktop(dbus.service.Object):
    @dbus.service.method(PROPERTIES, in_signature='ss', out_signature='v')
    def Get(self, iface, name):
        return dbus.UInt32(7117 if iface == REMOTE else 5)

    @dbus.service.method(PROPERTIES, in_signature='s', out_signature='a{sv}')
    def GetAll(self, iface):
        return {'version': self.Get(iface, 'version')}

    def reply(self, opts, data=None):
        path = f"{BASE}/request/{self.sender}/{opts['handle_token']}"
        request = Request(self.connection, path)
        GLib.idle_add(request.Response, 0, data or {})
        return path

    @dbus.service.method(REMOTE, in_signature='a{sv}', out_signature='o', sender_keyword='sender')
    def CreateSession(self, opts, sender=None):
        self.sender = sender[1:].replace('.', '_')
        path = f"{BASE}/session/{self.sender}/{opts['session_handle_token']}"
        self.session = Session(self.connection, path)
        return self.reply(opts, {'session_handle': path})

    @dbus.service.method(REMOTE, in_signature='oa{sv}', out_signature='o')
    def SelectDevices(self, handle, opts):
        EVENTS.append(('devices', opts['types']))
        return self.reply(opts)

    @dbus.service.method(CAST, in_signature='oa{sv}', out_signature='o')
    def SelectSources(self, handle, opts):
        EVENTS.append(('monitor', opts['types'], opts['multiple']))
        return self.reply(opts)

    @dbus.service.method(REMOTE, in_signature='osa{sv}', out_signature='o')
    def Start(self, handle, window, opts):
        props = {'size': dbus.Struct((1280, 720), signature='ii')}
        streams = dbus.Array([(42, props)], signature='(ua{sv})')
        return self.reply(opts, {'devices': dbus.UInt32(3), 'streams': streams})

    @dbus.service.method(REMOTE, in_signature='oa{sv}udd', out_signature='')
    def NotifyPointerMotionAbsolute(self, handle, opts, stream, x, y):
        EVENTS.append(('move', stream, x, y))

    @dbus.service.method(REMOTE, in_signature='oa{sv}iu', out_signature='')
    def NotifyPointerButton(self, handle, opts, button, state):
        EVENTS.append(('button', button, state))

    @dbus.service.method(REMOTE, in_signature='oa{sv}ui', out_signature='')
    def NotifyPointerAxisDiscrete(self, handle, opts, axis, steps):
        EVENTS.append(('wheel', axis, steps))

    @dbus.service.method(REMOTE, in_signature='oa{sv}iu', out_signature='')
    def NotifyKeyboardKeycode(self, handle, opts, keycode, state):
        EVENTS.append(('key', keycode, state))


def exercise(address, test_binary):
    bus = dbus.bus.BusConnection(address)
    bus.request_name('org.freedesktop.portal.Desktop', dbus.bus.NAME_FLAG_DO_NOT_QUEUE)
    service = Desktop(bus, BASE)
    loop = GLib.MainLoop()
    thread = Thread(target=loop.run, daemon=True)
    thread.start()
    try:
        env = dict(os.environ, DBUS_SESSION_BUS_ADDRESS=address, HAND_CONTROL_MOCK_BUS=address)
        subprocess.run([test_binary, '--ignored', '--exact', 'input::portal::tests::isolated_portal'],
                       env=env, check=True, timeout=20)
        assert EVENTS == [('devices', 3), ('monitor', 1, False), ('move', 42, 300, 220),
                          ('button', 272, 1), ('button', 272, 0), ('wheel', 0, -2),
                          ('key', 125, 1), ('key', 30, 1), ('key', 30, 0), ('key', 125, 0),
                          ('button', 272, 1), ('button', 272, 0), ('close',)], EVENTS
        print('Portal: verified all', len(EVENTS), 'events on private D-Bus')
    finally:
        loop.quit()
        thread.join()
        service.remove_from_connection()
        bus.close()


if __name__ == '__main__':
    DBusGMainLoop(set_as_default=True)
    with subprocess.Popen(['dbus-daemon', '--session', '--print-address=1', '--nofork', '--nopidfile'],
                          stdout=subprocess.PIPE, text=True) as daemon:
        try:
            exercise(daemon.stdout.readline().strip(), sys.argv[1])
        finally:
            daemon.terminate()
