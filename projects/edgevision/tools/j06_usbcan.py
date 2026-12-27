#!/usr/bin/env python3
"""Read-only Jetson USB-CAN inventory. Never opens a CAN socket or changes link state."""
import json
from pathlib import Path
import platform

# Linux v5.15.148 drivers/net/can/usb/gs_usb.c, interface 0. Not a device guarantee.
IDS = {'1d50:606f', '1209:2323'}


def read(path):
    try:
        return path.read_text().strip()
    except (OSError, UnicodeError):
        return ''


def inventory(root=Path('/sys')):
    net = root / 'class/net'
    usb = root / 'bus/usb/devices'
    if not net.is_dir() or not usb.is_dir():
        raise ValueError('Linux sysfs network and USB device directories required')
    devices = {}
    for node in sorted(usb.iterdir()):
        vidpid = (read(node / 'idVendor') + ':' + read(node / 'idProduct')).lower()
        if vidpid in IDS:
            devices[node.resolve()] = dict(port=node.name, vid_pid=vidpid, links=[])
    others = []
    for iface in sorted(net.iterdir()):
        if read(iface / 'type') != '280':  # ARPHRD_CAN (also vcan)
            continue
        device = (iface / 'device').resolve()
        owner = next((devices[p] for p in (device, *device.parents) if p in devices), None)
        driver = device / 'driver'
        link = dict(name=iface.name, operstate=read(iface / 'operstate'),
                    driver=driver.resolve().name if driver.is_symlink() else '')
        if owner is None:
            others.append(link)
        else:
            owner['links'].append(link)
    for device in devices.values():
        bound = [link for link in device['links'] if link['driver'] == 'gs_usb']
        device['state'] = 'GS_USB_BOUND' if bound else 'USB_ID_ONLY'
    return dict(kernel=platform.release(), gs_usb_loaded=(root/'module/gs_usb').is_dir(),
                usb_candidates=list(devices.values()), other_can_links=others,
                physical_can_tested=False, frames_sent=0)


if __name__ == '__main__':
    print(json.dumps(inventory(), indent=2))
