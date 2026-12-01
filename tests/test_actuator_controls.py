import os
import unittest
from unittest.mock import patch

from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from api.actuator_sync import ActuatorSyncEngine
from api.auth import require_admin
from api.schemas import ActuatorStationUpdate


class ActuatorControlTests(unittest.TestCase):
    def test_transit_uses_station_configuration_without_changing_live_state(self):
        engine = ActuatorSyncEngine()
        engine.advance_encoder(delta_meters=2.0)
        engine.update_station("MARKER_PAINT_01", ActuatorStationUpdate(enabled=False))
        flaw = engine.register_flaw("inclusion", 0.95, target_stations=["PROBE_UT_01"])
        live_status = engine.get_status()

        result = engine.simulate_transit(transit_distance_m=30.3, inject_flaw_count=20)

        self.assertEqual(result.start_position_m, 0.0)
        self.assertEqual(result.strip_distance_advanced_m, 30.3)
        self.assertEqual(result.flaws_injected_count, 20)
        self.assertTrue(result.actuation_events)
        for event in result.actuation_events:
            self.assertEqual(event.execution_status, "SIMULATED")
            self.assertNotEqual(event.station_id, "MARKER_PAINT_01")
            self.assertNotEqual(event.flaw_id, flaw.flaw_id)
        self.assertEqual(engine.get_queue(), [flaw])
        self.assertEqual(engine.get_status(), live_status)

    def test_live_calculation_does_not_report_hardware_execution(self):
        engine = ActuatorSyncEngine()
        engine.register_flaw("inclusion", 0.95, target_stations=["MARKER_PAINT_01"])

        events = engine.advance_encoder(delta_meters=5.0)
        self.assertEqual([event.execution_status for event in events], ["NOT_DISPATCHED"])
        self.assertEqual(engine.advance_encoder(delta_meters=5.0), [])

        flaw = engine.get_queue()[0]
        self.assertEqual(flaw.status, "EVALUATED")
        self.assertEqual(flaw.evaluated_stations, ["MARKER_PAINT_01"])
        self.assertEqual(flaw.actuated_stations, [])
        status = engine.get_status()
        self.assertEqual(status.total_triggers_calculated, 1)
        self.assertEqual(status.total_triggers_fired, 0)
        self.assertIsNone(status.mean_positional_accuracy_mm)
        self.assertIsNone(status.timing_jitter_ms)


class AdminAuthenticationTests(unittest.TestCase):
    def test_control_requires_configured_admin_credential(self):
        app = FastAPI()

        @app.post("/control", dependencies=[Depends(require_admin)])
        def control():
            return {"authorized": True}

        with TestClient(app) as client:
            with patch.dict(os.environ, {"FACTORYEYE_ADMIN_TOKEN": ""}):
                self.assertEqual(client.post("/control").status_code, 503)

            with patch.dict(os.environ, {"FACTORYEYE_ADMIN_TOKEN": "test-only-secret"}):
                unauthenticated = client.post("/control")
                self.assertEqual(unauthenticated.status_code, 401)
                self.assertEqual(unauthenticated.headers["www-authenticate"], "Bearer")
                self.assertEqual(
                    client.post("/control", headers={"Authorization": "Bearer incorrect"}).status_code,
                    401,
                )
                self.assertEqual(
                    client.post("/control", headers={"Authorization": "Bearer test-only-secret"}).json(),
                    {"authorized": True},
                )


if __name__ == "__main__":
    unittest.main()
