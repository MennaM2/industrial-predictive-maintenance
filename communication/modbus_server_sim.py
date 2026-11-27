"""Simulated Modbus TCP server exposing machine sensors as holding registers.
(SIMULATION ONLY - this is not a PLC and not connected to real equipment.)

Run:  python -m communication.modbus_server_sim
Each machine is a Modbus unit id (M001 -> unit 1, ...). Register map (holding registers,
unsigned 16-bit, scaled integers):

  0 air temperature [K]      x100      4 tool wear [min]   x10
  1 process temperature [K]  x100      5 vibration [mm/s]  x1000
  2 rotational speed [rpm]   x1        6 pressure [bar]    x1000
  3 torque [Nm]              x100      7 cycle counter (mod 65536)

Tested against pymodbus 3.6.x (pinned in requirements.txt).
"""
from __future__ import annotations

import argparse
import asyncio
import os

from pymodbus.datastore import ModbusServerContext, ModbusSequentialDataBlock, ModbusSlaveContext
from pymodbus.server import StartAsyncTcpServer

from communication.machine_simulator import build_fleet
from src.config import get_settings
from src.logging_setup import get_logger, setup_logging

logger = get_logger(__name__)

REGISTER_MAP: list[tuple[str, int]] = [
    ("air_temperature_k", 100),
    ("process_temperature_k", 100),
    ("rotational_speed_rpm", 1),
    ("torque_nm", 100),
    ("tool_wear_min", 10),
    ("vibration_mm_s", 1000),
    ("pressure_bar", 1000),
]
CYCLE_REGISTER = len(REGISTER_MAP)
HOLDING_REGISTERS = 3  # Modbus function-code group used by setValues/getValues


def encode_reading(reading: dict) -> list[int]:
    """Reading dict -> list of uint16 register values."""
    values = [int(round(reading[name] * scale)) for name, scale in REGISTER_MAP]
    values.append(int(reading["cycle"]) % 65536)
    return [min(max(v, 0), 65535) for v in values]


def decode_registers(registers: list[int]) -> dict:
    """uint16 register values -> reading fields (inverse of encode_reading)."""
    decoded = {name: registers[i] / scale for i, (name, scale) in enumerate(REGISTER_MAP)}
    decoded["cycle"] = registers[CYCLE_REGISTER]
    return decoded


async def _update_registers(context: ModbusServerContext, fleet, interval: float) -> None:
    while True:
        for unit_id, machine in enumerate(fleet, start=1):
            context[unit_id].setValues(HOLDING_REGISTERS, 0, encode_reading(machine.step()))
        await asyncio.sleep(interval)


async def run_server(n_machines: int, interval: float, host: str, port: int) -> None:
    settings = get_settings()
    fleet = build_fleet(n_machines, settings.project.seed,
                        settings.simulation.anomaly_probability, interval)
    stores = {
        unit_id: ModbusSlaveContext(
            hr=ModbusSequentialDataBlock(0, [0] * (CYCLE_REGISTER + 1)))
        for unit_id in range(1, n_machines + 1)
    }
    context = ModbusServerContext(slaves=stores, single=False)
    updater = asyncio.create_task(_update_registers(context, fleet, interval))
    logger.info("Simulated Modbus TCP server on %s:%d with %d units", host, port, n_machines)
    try:
        await StartAsyncTcpServer(context=context, address=(host, port))
    finally:
        updater.cancel()


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulated Modbus TCP server.")
    parser.add_argument("--machines", type=int, default=None)
    parser.add_argument("--interval", type=float, default=None)
    args = parser.parse_args()
    settings = get_settings()
    setup_logging(settings.logging.level)
    sim = settings.simulation
    host = os.getenv("PM_MODBUS_HOST", sim.modbus_host)
    port = int(os.getenv("PM_MODBUS_PORT", sim.modbus_port))
    asyncio.run(run_server(args.machines or sim.n_machines,
                           args.interval or sim.interval_seconds, host, port))


if __name__ == "__main__":
    main()
