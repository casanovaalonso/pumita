import unittest

from tools.quant_amd.device import select_device


def gpu(index, discrete=True):
    return dict(index=index, discrete=discrete, name="Same GPU", uuid=str(index + 1) * 32,
                pci=f"0000:0{index}:00.0", streaming=True, budget_bytes=512 << 20,
                limits=dict(storage_range=128 << 20, invocations=256, group_size_x=256,
                            shared_bytes=25600, storage_per_stage=9, storage_per_set=9,
                            push_bytes=128))


def inventory():
    return dict(vulkan=[gpu(0, False), gpu(1)],
                hip=[dict(index=0, pci="0000:01:00.0")],
                reader=[dict(name="Vulkan2", pci="0000:01:00.0")])


class DeviceIdentity(unittest.TestCase):
    def test_wrong_adapter(self):
        devices = inventory()
        devices["vulkan"][0]["discrete"] = True
        for request in ("auto", "Same GPU"):
            with self.assertRaisesRegex(ValueError, "ambiguous"):
                select_device(request, devices)
        report = select_device("uuid:" + "2" * 32, devices)
        self.assertEqual(report.hip_index, 0)
        self.assertEqual(report.reader_name, "Vulkan2")
        devices["hip"][0]["pci"] = "0000:00:00.0"
        with self.assertRaisesRegex(ValueError, "HIP"):
            select_device(report.selector, devices)

    def test_integrated_first(self):
        for request in ("auto", "", "Same GPU"):
            self.assertEqual(select_device(request, inventory()).selector, "uuid:" + "2" * 32)
        with self.assertRaises(ValueError):
            select_device("uuid:" + "1" * 32, inventory())

    def test_conflicting_pci_despite_common_luid(self):
        devices = inventory()
        luid = "3c00010000000000"
        devices["vulkan"][1].update(luid=luid, pci=None)
        devices["reader"][0].update(luid=luid, pci="0000:01:00.1")
        devices["hip"][0].update(luid=luid)
        with self.assertRaises(ValueError):
            select_device("auto", devices)

    def test_full_identifier_required(self):
        for backend in ("reader", "hip"):
            for pci in (None, "01:00.0", "0000:01:00", "0001:01:00.0", "0000:01:00.1"):
                devices = inventory()
                devices[backend][0]["pci"] = pci
                with self.subTest(backend=backend, pci=pci), self.assertRaises(ValueError):
                    select_device("auto", devices)

    def test_reject_repeated_luid_even_if_pci_disambiguates(self):
        for backend in ("reader", "hip"):
            devices = inventory()
            luid = "ab" * 8
            devices["vulkan"][1]["luid"] = luid
            devices[backend][0]["luid"] = luid
            devices[backend].append(dict(name="Vulkan7", index=7, luid=luid, pci="0000:01:00.1"))
            with self.subTest(backend=backend), self.assertRaisesRegex(ValueError, "ambiguous"):
                select_device("auto", devices)

    def test_no_conflict_or_alias(self):
        for backend in ("reader", "hip", "vulkan"):
            devices = inventory()
            devices[backend].append(devices[backend][-1].copy())
            with self.assertRaises(ValueError):
                select_device("auto", devices)
        devices = inventory()
        devices["hip"][0]["uuid"] = "1" * 32
        with self.assertRaises(ValueError):
            select_device("auto", devices)

    def test_uuid_and_luid(self):
        devices = inventory()
        devices["vulkan"][1].update(pci=None, luid="ab" * 8)
        devices["hip"][0].update(uuid="2" * 32)
        devices["reader"][0].update(luid="AB" * 8)
        self.assertEqual(select_device("auto", devices).hip_index, 0)

    def test_windows_without_vulkan_pci(self):
        devices = inventory()
        luid = "3c00010000000000"
        devices["vulkan"][1].update(pci=None, luid=luid)
        devices["reader"][0].update(pci=None, luid=luid)
        devices["hip"][0].update(luid=luid)
        self.assertEqual(select_device("auto", devices).hip_index, 0)
        for value in (None, "0" * 16, "ff" * 8):
            devices["hip"][0]["luid"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                select_device("auto", devices)
        devices["hip"][0]["luid"] = luid
        devices["vulkan"][0]["luid"] = luid
        with self.assertRaises(ValueError):
            select_device("auto", devices)

    def test_insufficient_budget_or_features(self):
        for change in (dict(budget_bytes=1), dict(budget_bytes=None), dict(streaming=False),
                       dict(uuid="0" * 32)):
            devices = inventory()
            devices["vulkan"][1].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                select_device("auto", devices)
        for key in gpu(0)["limits"]:
            devices = inventory()
            devices["vulkan"][1]["limits"][key] = 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                select_device("auto", devices)

    def test_only_loaded_torch_runtime(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from tools.quant_amd.device import _hip_devices

        torch = Mock()
        torch.version.hip = "7.2.26024-f6f897bd3d"
        torch.cuda.device_count.return_value = 1
        props = SimpleNamespace(pci_bus_id=3, pci_device_id=0, pci_domain_id=0)
        torch.cuda.get_device_properties.return_value = props

        def pci(out, length, index):
            out.value = b"0000:03:00.1"
            return 0

        def properties(out, index):
            import ctypes
            ctypes.memmove(out, bytes(272) + bytes.fromhex("3c00010000000000"), 280)
            return 0

        with patch("tools.quant_amd.device._loaded_runtime") as runtime:
            runtime.return_value.hipDeviceGetPCIBusId.side_effect = pci
            runtime.return_value.hipGetDevicePropertiesR0600.side_effect = properties
            self.assertEqual(_hip_devices(torch), [
                {"index": 0, "pci": "0000:03:00.1", "luid": "3c00010000000000"}])
            runtime.assert_called_once_with("amdhip64_7.dll")
            props.pci_bus_id = 15
            with self.assertRaisesRegex(ValueError, "PCI"):
                _hip_devices(torch)

    def test_certify_commands_and_activation(self):
        import json
        import sys
        from pathlib import Path
        from unittest.mock import Mock, patch
        from tools.quant_amd.device import certify_device

        torch = Mock()
        torch.cuda.current_device.return_value = 3
        devices = inventory()
        devices["hip"][0]["index"] = 3
        # Restoring os.environ via clear/update drops empty native variables on Windows.
        with (patch("tools.quant_amd.device.os") as config,
              patch.dict(sys.modules, torch=torch),
              patch("tools.quant_amd.device._hip_devices", return_value=devices["hip"]),
              patch("subprocess.check_output") as run):
            config.environ = {"QWEN_DOCTOR": "doctor.exe", "QWEN_LLAMA_BUILD": "reader"}
            run.side_effect = [json.dumps({"devices": devices[k]}) for k in ("vulkan", "reader")]
            report = certify_device()
            self.assertEqual(report.hip_index, 3)
            torch.cuda.set_device.assert_called_once_with(3)
            self.assertEqual(run.call_args_list[0].args[0], ["doctor.exe", "doctor", "--json"])
            self.assertEqual(run.call_args_list[1].args[0],
                             [Path("reader/bin/qwen3_choices.exe"), "--devices"])
