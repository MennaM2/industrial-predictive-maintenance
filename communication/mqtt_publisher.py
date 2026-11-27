"""Publish simulated telemetry over MQTT.  (SIMULATION - no real devices.)

Run (broker must be running, e.g. Mosquitto):
    python -m communication.mqtt_publisher --machines 6 --interval 2
Topic: <prefix>/<machine_id>/telemetry   Payload: JSON sensor reading (QoS 1).
Ground-truth anomaly labels are NOT published.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import paho.mqtt.client as mqtt

from communication.machine_simulator import build_fleet
from src.config import get_settings
from src.logging_setup import get_logger, setup_logging

logger = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish simulated telemetry to MQTT.")
    parser.add_argument("--machines", type=int, default=None)
    parser.add_argument("--interval", type=float, default=None, help="seconds between cycles")
    parser.add_argument("--max-cycles", type=int, default=None, help="stop after N cycles")
    args = parser.parse_args()

    settings = get_settings()
    setup_logging(settings.logging.level)
    sim = settings.simulation
    host = os.getenv("PM_MQTT_HOST", sim.mqtt_host)
    port = int(os.getenv("PM_MQTT_PORT", sim.mqtt_port))
    interval = args.interval or sim.interval_seconds
    fleet = build_fleet(args.machines or sim.n_machines, settings.project.seed,
                        sim.anomaly_probability, interval)

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    client.connect(host, port)
    client.loop_start()
    logger.info("Publishing %d machines to %s:%d every %.1fs", len(fleet), host, port, interval)
    cycles = 0
    try:
        while args.max_cycles is None or cycles < args.max_cycles:
            for machine in fleet:
                reading = machine.step()
                topic = f"{sim.mqtt_topic_prefix}/{machine.machine_id}/telemetry"
                client.publish(topic, json.dumps(reading), qos=1)
            cycles += 1
            time.sleep(interval)
    except KeyboardInterrupt:
        logger.info("Stopped.")
    finally:
        client.loop_stop()
        client.disconnect()


if __name__ == "__main__":
    main()
