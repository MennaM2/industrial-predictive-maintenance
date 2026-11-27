"""Modbus TCP polling client (talks to the simulated server in modbus_server_sim.py)."""
from __future__ import annotations

from datetime import datetime, timezone

from pymodbus.client import ModbusTcpClient

from communication.modbus_server_sim import CYCLE_REGISTER, decode_registers
from src.logging_setup import get_logger

logger = get_logger(__name__)


def poll_machine(
    client: ModbusTcpClient, unit_id: int, machine_id: str, product_type: str
) -> dict | None:
    """Read one machine's registers and convert them to a sensor-reading dict."""
    response = client.read_holding_registers(0, CYCLE_REGISTER + 1, slave=unit_id)
    if response.isError():
        logger.warning("Modbus read error for unit %d: %s", unit_id, response)
        return None
    reading = decode_registers(list(response.registers))
    reading.update({
        "machine_id": machine_id,
        "product_type": product_type,  # static metadata, not carried over Modbus
        "timestamp": datetime.now(timezone.utc).isoformat(),
    })
    return reading
