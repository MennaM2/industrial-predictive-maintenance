import pytest

from communication.machine_simulator import build_fleet, product_type_registry


def test_fleet_is_deterministic():
    a = [m.machine_id for m in build_fleet(4, seed=1, anomaly_probability=0.0)]
    b = [m.machine_id for m in build_fleet(4, seed=1, anomaly_probability=0.0)]
    assert a == b == ["M001", "M002", "M003", "M004"]
    assert product_type_registry(4, 1) == product_type_registry(4, 1)


def test_modbus_register_encoding_roundtrip():
    pytest.importorskip("pymodbus")
    from communication.modbus_server_sim import decode_registers, encode_reading

    reading = build_fleet(1, 1, 0.0)[0].step()
    registers = encode_reading(reading)
    assert all(0 <= r <= 65535 for r in registers)
    decoded = decode_registers(registers)
    assert decoded["torque_nm"] == pytest.approx(reading["torque_nm"], abs=0.01)
    assert decoded["vibration_mm_s"] == pytest.approx(reading["vibration_mm_s"], abs=0.001)
    assert decoded["cycle"] == reading["cycle"]


def test_direct_ingestion_rejects_invalid_payload(tmp_path):
    from communication.ingestion import process_reading

    class _NeverCalled:
        def assess(self, reading):
            raise AssertionError("invalid payload must not reach the model")

    assert process_reading(_NeverCalled(), tmp_path / "x.db", {"machine_id": "M1"}, "test") is None
