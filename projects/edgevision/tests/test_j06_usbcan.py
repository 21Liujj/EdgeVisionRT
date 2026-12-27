"""Model Linux sysfs links without opening network or USB devices."""
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from j06_usbcan import inventory


@unittest.skipIf(sys.platform != 'linux', 'models Linux sysfs symlinks')
class Inventory(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.net = self.root/'class/net'
        self.net.mkdir(parents=True)
        self.usb = self.root/'bus/usb/devices'
        self.usb.mkdir(parents=True)
        self.adapter = self.root/'devices/usb1/1-4'
        self.iface = self.adapter/'1-4:1.0'
        self.iface.mkdir(parents=True)
        (self.adapter/'idVendor').write_text('1D50\n')
        (self.adapter/'idProduct').write_text('606f\n')
        (self.usb/'1-4').symlink_to(self.adapter)
        self.link('can0', self.root/'devices/platform/controller')

    def link(self, name, device, kind='280'):
        device.mkdir(parents=True, exist_ok=True)
        path = self.net/name
        path.mkdir()
        (path/'type').write_text(kind)
        (path/'operstate').write_text('down')
        (path/'device').symlink_to(device)

    def test_native_and_usb_enumeration_only(self):
        data = inventory(self.root)
        self.assertEqual(data['usb_candidates'][0]['state'], 'USB_ID_ONLY')
        self.assertEqual(data['other_can_links'][0]['name'], 'can0')
        self.assertFalse(data['physical_can_tested'])

    def test_match_by_parent_not_index(self):
        self.link('can9', self.iface)
        driver = self.root/'bus/usb/drivers/gs_usb'
        driver.mkdir(parents=True)
        (self.iface/'driver').symlink_to(driver)
        result = inventory(self.root)['usb_candidates'][0]
        self.assertEqual(result['state'], 'GS_USB_BOUND')
        self.assertEqual(result['links'], [dict(name='can9', operstate='down', driver='gs_usb')])

    def test_unknown_id_or_non_can_interface(self):
        self.link('eth7', self.iface, '1')
        self.assertFalse(inventory(self.root)['usb_candidates'][0]['links'])
        (self.adapter/'idProduct').write_text('0001')
        self.assertFalse(inventory(self.root)['usb_candidates'])


if __name__ == '__main__':
    unittest.main()
