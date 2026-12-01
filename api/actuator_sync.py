"""Track strip displacement and calculate when flaws reach downstream stations."""

import time
import math
import logging
import threading
from typing import List, Dict, Optional
from uuid import uuid4

from api.schemas import (
    ActuatorStationConfig,
    ActuatorStationUpdate,
    TrackedFlawItem,
    ActuatorTriggerEvent,
    ActuatorSyncStatusResponse,
    ActuatorSimulationResponse,
)

logger = logging.getLogger("factoryeye.actuator")


class ActuatorSyncEngine:
    def __init__(self, *, simulation: bool = False):
        self._lock = threading.Lock()
        self._simulation = simulation
        self.encoder_resolution_pulses_per_m: int = 1000  # 1 pulse = 1 mm
        self.current_strip_position_m: float = 0.0
        self.current_speed_mps: float = 0.0
        
        # Physical Downstream Actuator Stations
        self.stations: Dict[str, ActuatorStationConfig] = {
            "MARKER_PAINT_01": ActuatorStationConfig(
                station_id="MARKER_PAINT_01",
                station_name="Edge High-Speed Inkjet Paint Marker",
                actuator_type="PAINT_MARKER",
                downstream_distance_m=4.5,
                transverse_coverage_mm=[0.0, 1250.0],
                valve_response_time_ms=12.0,
                pulse_duration_ms=40.0,
                digital_channel=1,
                enabled=True,
            ),
            "PROBE_UT_01": ActuatorStationConfig(
                station_id="PROBE_UT_01",
                station_name="Automated Ultrasonic Depth Probe",
                actuator_type="ULTRASONIC_PROBE",
                downstream_distance_m=9.2,
                transverse_coverage_mm=[0.0, 1250.0],
                valve_response_time_ms=8.0,
                pulse_duration_ms=25.0,
                digital_channel=2,
                enabled=True,
            ),
            "REJECT_GATE_01": ActuatorStationConfig(
                station_id="REJECT_GATE_01",
                station_name="Pneumatic Scrap Diverter Drop Gate",
                actuator_type="REJECT_DIVERTER",
                downstream_distance_m=14.8,
                transverse_coverage_mm=[0.0, 1250.0],
                valve_response_time_ms=18.0,
                pulse_duration_ms=80.0,
                digital_channel=3,
                enabled=True,
            ),
            "FLYING_SHEAR_01": ActuatorStationConfig(
                station_id="FLYING_SHEAR_01",
                station_name="Automated Flying Shear Notch Cutter",
                actuator_type="FLYING_SHEAR",
                downstream_distance_m=21.5,
                transverse_coverage_mm=[0.0, 1250.0],
                valve_response_time_ms=15.0,
                pulse_duration_ms=50.0,
                digital_channel=4,
                enabled=True,
            ),
        }

        # Real-time In-Flight Flaw Tracking Queue
        self.tracking_queue: List[TrackedFlawItem] = []
        self.total_flaws_tracked: int = 0
        self.total_triggers_calculated: int = 0
        self.total_missed_triggers: int = 0

    def register_flaw(
        self,
        defect_class: str,
        confidence: float,
        severity_grade: str = "HIGH",
        transverse_mm: float = 625.0,
        origin_strip_meter: Optional[float] = None,
        target_stations: Optional[List[str]] = None,
    ) -> TrackedFlawItem:
        """
        Registers a defect detected at the camera inspection station into the
        deterministic tracking queue.
        """
        with self._lock:
            if origin_strip_meter is None:
                origin_strip_meter = self.current_strip_position_m

            # Auto-assign target downstream actuators based on defect severity if unspecified
            if not target_stations:
                sev_upper = severity_grade.upper()
                if sev_upper in ("CRITICAL", "HIGH"):
                    target_stations = ["MARKER_PAINT_01", "PROBE_UT_01", "REJECT_GATE_01", "FLYING_SHEAR_01"]
                elif sev_upper == "MEDIUM":
                    target_stations = ["MARKER_PAINT_01", "PROBE_UT_01"]
                else:
                    target_stations = ["MARKER_PAINT_01"]

            flaw_id = f"TRK-{uuid4().hex}"
            tracked_item = TrackedFlawItem(
                flaw_id=flaw_id,
                defect_class=defect_class,
                confidence=round(confidence, 3),
                severity_grade=severity_grade.upper(),
                origin_strip_meter=round(origin_strip_meter, 3),
                transverse_mm=round(transverse_mm, 1),
                detection_timestamp_utc=time.time(),
                target_stations=list(dict.fromkeys(target_stations)),
            )

            self.tracking_queue.append(tracked_item)
            self.total_flaws_tracked += 1
            logger.info(
                f"🎯 [ActuatorSync] Registered flaw {flaw_id} ({defect_class}, {severity_grade}) "
                f"at strip s={origin_strip_meter:.2f}m. Targets: {target_stations}"
            )
            return tracked_item.model_copy(deep=True)

    def advance_encoder(
        self,
        delta_pulses: Optional[int] = None,
        delta_meters: Optional[float] = None,
        current_speed_mpm: Optional[float] = None,
    ) -> List[ActuatorTriggerEvent]:
        """
        Advance strip distance and calculate trigger events for in-transit flaws.
        """
        with self._lock:
            # 1. Calculate displacement delta
            if delta_meters is not None:
                ds = max(0.0, float(delta_meters))
            elif delta_pulses is not None:
                ds = max(0.0, float(delta_pulses) / self.encoder_resolution_pulses_per_m)
            else:
                ds = 0.0

            self.current_strip_position_m += ds

            # 2. Update line velocity
            if current_speed_mpm is not None:
                self.current_speed_mps = max(0.0, float(current_speed_mpm) / 60.0)

            speed_mps = self.current_speed_mps
            speed_mpm = speed_mps * 60.0
            curr_pos = self.current_strip_position_m
            new_events: List[ActuatorTriggerEvent] = []

            max_station_dist = max((st.downstream_distance_m for st in self.stations.values()), default=25.0)

            # 3. Evaluate each in-transit flaw
            for flaw in self.tracking_queue:
                if flaw.status != "IN_TRANSIT":
                    continue

                for st_id in flaw.target_stations:
                    if st_id in flaw.evaluated_stations:
                        continue
                    station = self.stations.get(st_id)
                    if not station or not station.enabled:
                        continue

                    # Exact physical target point along strip
                    target_s = flaw.origin_strip_meter + station.downstream_distance_m
                    
                    # Valve response latency compensation lead distance
                    valve_lead_s = speed_mps * (station.valve_response_time_ms / 1000.0)
                    trigger_s = target_s - valve_lead_s

                    # Trigger calculation: strip has reached or crossed the planned position.
                    if curr_pos >= trigger_s:
                        disp_error_mm = round((curr_pos + valve_lead_s - target_s) * 1000.0, 2)

                        event = ActuatorTriggerEvent(
                            event_id=f"ACT-EVT-{uuid4().hex}",
                            station_id=station.station_id,
                            actuator_type=station.actuator_type,
                            flaw_id=flaw.flaw_id,
                            defect_class=flaw.defect_class,
                            severity_grade=flaw.severity_grade,
                            current_strip_meter=round(curr_pos, 3),
                            target_strip_meter=round(target_s, 3),
                            displacement_error_mm=disp_error_mm,
                            line_speed_mpm=round(speed_mpm, 1),
                            line_speed_mps=round(speed_mps, 2),
                            trigger_timestamp_utc=time.time(),
                            valve_lead_compensated_ms=station.valve_response_time_ms,
                            pulse_duration_ms=station.pulse_duration_ms,
                            digital_output_channel=station.digital_channel,
                            execution_status="SIMULATED" if self._simulation else "NOT_DISPATCHED",
                        )

                        flaw.evaluated_stations.append(st_id)
                        new_events.append(event)
                        self.total_triggers_calculated += 1

                        logger.info(
                            "%s trigger for %s at %s with estimated displacement error %.1f mm",
                            event.execution_status, flaw.flaw_id, station.station_id, disp_error_mm,
                        )

                if len(flaw.evaluated_stations) == len(flaw.target_stations):
                    flaw.status = "EVALUATED"
                elif curr_pos > flaw.origin_strip_meter + max_station_dist + 3.0:
                    flaw.status = "EXPIRED"
                    self.total_missed_triggers += len(flaw.target_stations) - len(flaw.evaluated_stations)

            # Prune completed or expired flaws older than 30 seconds
            active_queue = [
                f for f in self.tracking_queue
                if f.status == "IN_TRANSIT" or (time.time() - f.detection_timestamp_utc < 30.0)
            ]
            self.tracking_queue = active_queue

            return new_events

    def simulate_transit(
        self,
        transit_distance_m: float = 30.0,
        nominal_speed_mpm: float = 600.0,
        inject_flaw_count: int = 3,
    ) -> ActuatorSimulationResponse:
        """Run injected flaws through an isolated copy of the station configuration."""
        simulation = ActuatorSyncEngine(simulation=True)
        with self._lock:
            simulation.encoder_resolution_pulses_per_m = self.encoder_resolution_pulses_per_m
            simulation.stations = {
                station_id: station.model_copy(deep=True) for station_id, station in self.stations.items()
            }

        start_pos = simulation.current_strip_position_m
        speed_mps = nominal_speed_mpm / 60.0

        # Inject simulated flaws spaced along the transit distance
        flaw_classes = [("crack", "CRITICAL"), ("inclusion", "HIGH"), ("scratch", "MEDIUM")]
        for i in range(inject_flaw_count):
            cls, sev = flaw_classes[i % len(flaw_classes)]
            flaw_pos = start_pos + 1.0 + (i * (transit_distance_m / max(1, inject_flaw_count + 1)))
            simulation.register_flaw(
                defect_class=cls,
                confidence=0.88 + 0.03 * (i % len(flaw_classes)),
                severity_grade=sev,
                transverse_mm=300.0 + 200.0 * (i % len(flaw_classes)),
                origin_strip_meter=flaw_pos,
            )

        dt = 0.05
        step_ds = speed_mps * dt
        total_steps = int(math.ceil(transit_distance_m / step_ds))
        all_events: List[ActuatorTriggerEvent] = []

        for step in range(total_steps):
            # Vary simulated speed to exercise the lead compensation calculation.
            fluctuated_speed_mpm = nominal_speed_mpm * (1.0 + 0.04 * math.sin(step * 0.2))
            events = simulation.advance_encoder(
                delta_meters=min(step_ds, transit_distance_m - step * step_ds),
                current_speed_mpm=fluctuated_speed_mpm
            )
            all_events.extend(events)

        end_pos = simulation.current_strip_position_m
        active_remaining = sum(1 for flaw in simulation.tracking_queue if flaw.status == "IN_TRANSIT")

        return ActuatorSimulationResponse(
            simulated_duration_s=round(transit_distance_m / speed_mps, 2),
            start_position_m=round(start_pos, 2),
            end_position_m=round(end_pos, 2),
            strip_distance_advanced_m=round(end_pos - start_pos, 2),
            flaws_injected_count=inject_flaw_count,
            actuation_events=all_events,
            final_active_flaws_count=active_remaining,
            mean_speed_mpm=round(nominal_speed_mpm, 1),
        )

    def get_status(self) -> ActuatorSyncStatusResponse:
        """Return encoder tracking telemetry and available hardware measurements."""
        with self._lock:
            active_count = sum(1 for f in self.tracking_queue if f.status == "IN_TRANSIT")

            return ActuatorSyncStatusResponse(
                encoder_resolution_pulses_per_m=self.encoder_resolution_pulses_per_m,
                current_strip_position_m=round(self.current_strip_position_m, 3),
                current_speed_mps=round(self.current_speed_mps, 2),
                current_speed_mpm=round(self.current_speed_mps * 60.0, 1),
                active_in_transit_flaws_count=active_count,
                total_flaws_tracked=self.total_flaws_tracked,
                total_triggers_fired=0,
                total_triggers_calculated=self.total_triggers_calculated,
                total_missed_triggers=self.total_missed_triggers,
                stations_count=len(self.stations),
                stations=[station.model_copy(deep=True) for station in self.stations.values()],
            )

    def get_queue(self) -> List[TrackedFlawItem]:
        """Returns the current in-flight flaw tracking queue."""
        with self._lock:
            return [flaw.model_copy(deep=True) for flaw in self.tracking_queue]

    def get_stations(self) -> List[ActuatorStationConfig]:
        """Returns all configured physical actuator stations."""
        with self._lock:
            return [station.model_copy(deep=True) for station in self.stations.values()]

    def update_station(self, station_id: str, update: ActuatorStationUpdate) -> ActuatorStationConfig:
        """Updates downstream distance, valve latency compensation, or activation state of an actuator."""
        with self._lock:
            st = self.stations.get(station_id)
            if not st:
                raise KeyError(f"Actuator station '{station_id}' not found.")
            
            if update.downstream_distance_m is not None:
                st.downstream_distance_m = update.downstream_distance_m
            if update.valve_response_time_ms is not None:
                st.valve_response_time_ms = update.valve_response_time_ms
            if update.pulse_duration_ms is not None:
                st.pulse_duration_ms = update.pulse_duration_ms
            if update.digital_channel is not None:
                st.digital_channel = update.digital_channel
            if update.enabled is not None:
                st.enabled = update.enabled

            logger.info(f"🔧 [ActuatorSync] Updated station {station_id}: {st}")
            return st.model_copy(deep=True)


actuator_sync_engine = ActuatorSyncEngine()
