"""Ingestion service: receive readings -> validate -> assess -> store in SQLite.

Run one of:
    python -m communication.ingestion direct --steps 200      # no network needed
    python -m communication.ingestion mqtt                    # needs a broker + publisher
    python -m communication.ingestion modbus                  # needs modbus_server_sim running
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from pydantic import ValidationError

from communication.machine_simulator import build_fleet, product_type_registry
from database import repository
from src.config import Settings, get_settings
from src.data.validation import SensorReading
from src.logging_setup import get_logger, setup_logging
from src.models.predict import PredictiveMaintenanceService

logger = get_logger(__name__)


def process_reading(
    service: PredictiveMaintenanceService, db_path: Path, payload: dict, source: str
) -> dict | None:
    """Validate one raw payload and store its assessment. Invalid payloads are logged and dropped."""
    try:
        reading = SensorReading(**payload).model_dump(mode="json")
    except ValidationError as error:
        logger.warning("Rejected invalid reading from %s: %s", source, error.errors()[:2])
        return None
    assessment = service.assess(reading)
    repository.save_assessment(db_path, reading, assessment, source=source)
    return assessment


def run_direct(settings: Settings, steps: int, interval: float) -> None:
    """In-process simulation: simulator -> service -> DB. No broker or Modbus needed."""
    service = PredictiveMaintenanceService(settings)
    sim = settings.simulation
    fleet = build_fleet(sim.n_machines, settings.project.seed, sim.anomaly_probability, interval)
    for step in range(steps):
        for machine in fleet:
            result = process_reading(service, settings.paths.database, machine.step(), "direct")
            if result and result["priority"] <= 2:
                logger.info("%s step %d -> %s", machine.machine_id, step + 1, result["action"])
        if interval > 0:
            time.sleep(interval)
    logger.info("Direct simulation finished (%d steps x %d machines).", steps, len(fleet))


def run_mqtt(settings: Settings) -> None:
    import paho.mqtt.client as mqtt

    service = PredictiveMaintenanceService(settings)
    sim = settings.simulation
    topic = f"{sim.mqtt_topic_prefix}/+/telemetry"

    def on_connect(client, userdata, flags, reason_code, properties):
        logger.info("Connected to broker (%s); subscribing to %s", reason_code, topic)
        client.subscribe(topic, qos=1)

    def on_message(client, userdata, message):
        try:
            payload = json.loads(message.payload)
        except json.JSONDecodeError:
            logger.warning("Non-JSON payload on %s ignored", message.topic)
            return
        process_reading(service, settings.paths.database, payload, "mqtt")

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    client.on_connect, client.on_message = on_connect, on_message
    client.connect(os.getenv("PM_MQTT_HOST", sim.mqtt_host),
                   int(os.getenv("PM_MQTT_PORT", sim.mqtt_port)))
    try:
        client.loop_forever()
    except KeyboardInterrupt:
        logger.info("Stopped.")


def run_modbus(settings: Settings, interval: float) -> None:
    from pymodbus.client import ModbusTcpClient

    from communication.modbus_client import poll_machine

    service = PredictiveMaintenanceService(settings)
    sim = settings.simulation
    registry = product_type_registry(sim.n_machines, settings.project.seed)
    client = ModbusTcpClient(os.getenv("PM_MODBUS_HOST", sim.modbus_host),
                             port=int(os.getenv("PM_MODBUS_PORT", sim.modbus_port)))
    if not client.connect():
        raise ConnectionError("Cannot reach the simulated Modbus server. Is it running?")
    try:
        while True:
            for unit_id, (machine_id, product_type) in enumerate(registry.items(), start=1):
                payload = poll_machine(client, unit_id, machine_id, product_type)
                if payload:
                    process_reading(service, settings.paths.database, payload, "modbus")
            time.sleep(interval)
    except KeyboardInterrupt:
        logger.info("Stopped.")
    finally:
        client.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingestion service.")
    parser.add_argument("source", choices=["direct", "mqtt", "modbus"])
    parser.add_argument("--steps", type=int, default=200, help="direct mode: cycles to simulate")
    parser.add_argument("--interval", type=float, default=None, help="seconds between cycles")
    args = parser.parse_args()
    settings = get_settings()
    setup_logging(settings.logging.level)
    interval = settings.simulation.interval_seconds if args.interval is None else args.interval
    if args.source == "direct":
        run_direct(settings, args.steps, 0.0 if args.interval is None else args.interval)
    elif args.source == "mqtt":
        run_mqtt(settings)
    else:
        run_modbus(settings, interval)


if __name__ == "__main__":
    main()
