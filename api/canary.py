import random
import logging
import threading
from pathlib import Path
from collections import deque
from typing import Dict, List, Optional, Tuple, Any
import numpy as np

from api.inference import ModelUnavailableError, YOLOInferenceEngine, engine as default_champion_engine

logger = logging.getLogger("factoryeye.canary")

class CanaryRouter:
    """
    Production A/B Canary Model Routing and Governance Engine.
    Manages live traffic splitting between Champion (Primary) and Challenger (Canary) models,
    accumulates comparative SLA telemetry, and supports zero-downtime promotion and rollback.
    """
    def __init__(self, champion_engine: Optional[YOLOInferenceEngine] = None):
        self._lock = threading.RLock()
        self.champion_engine: YOLOInferenceEngine = champion_engine or default_champion_engine
        self.champion_name: str = "Champion-Production"
        
        self.canary_engine: Optional[YOLOInferenceEngine] = None
        self.canary_name: str = "Challenger-Candidate"
        self.canary_path: Optional[str] = None
        self.canary_gate_passed = False
        self._release_revision = 0

        self.enabled: bool = False
        self.canary_percentage: float = 20.0
        self.routing_strategy: str = "weighted_random"

        # In-memory telemetry accumulators (thread-safe)
        self.telemetry = {role: self._new_telemetry() for role in ("champion", "canary")}

    def get_champion(self) -> YOLOInferenceEngine:
        with self._lock:
            return self.champion_engine

    def get_release_context(self) -> tuple[YOLOInferenceEngine, int]:
        with self._lock:
            return self.champion_engine, self._release_revision

    def _prepare_candidate(self, model_path: str) -> YOLOInferenceEngine:
        candidate = YOLOInferenceEngine(model_path=str(Path(model_path).resolve()), device=self.get_champion().device)
        if not candidate.model_loaded:
            raise ValueError("Candidate checkpoint could not be loaded and verified")
        return candidate

    def install_candidate(self, candidate_path: str, name: str, percentage: float,
                          expected_champion_path: str, expected_candidate_sha256: Optional[str] = None,
                          expected_revision: Optional[int] = None) -> None:
        """Install a checkpoint that passed evaluation against the active champion."""
        candidate = self._prepare_candidate(candidate_path)
        with self._lock:
            if expected_revision is not None and expected_revision != self._release_revision:
                raise ValueError("Canary administration changed during retraining; run a new retraining job")
            if Path(self.champion_engine.model_path).resolve() != Path(expected_champion_path).resolve():
                raise ValueError("Champion changed during evaluation; rerun the model gate")
            if candidate.model_sha256 == self.champion_engine.model_sha256:
                raise ValueError("Candidate checkpoint is identical to the champion")
            if expected_candidate_sha256 and candidate.model_sha256 != expected_candidate_sha256:
                raise ValueError("Candidate checkpoint changed during evaluation; rerun the model gate")
            self.canary_engine = candidate
            self.canary_path = candidate.model_path
            self.canary_name = name
            self.canary_gate_passed = True
            self.enabled = percentage > 0.0
            self.canary_percentage = percentage
            self.telemetry["canary"] = self._new_telemetry()
            self._release_revision += 1

    @staticmethod
    def _new_telemetry() -> Dict[str, Any]:
        return {"requests": 0, "latencies": deque(maxlen=500), "total_latency_ms": 0.0,
                "defective_requests": 0, "total_defects": 0}

    def route_inference(
        self,
        frame: np.ndarray,
        conf_threshold: float = 0.50,
        annotate: bool = True,
        forced_variant: Optional[str] = None
    ) -> Tuple[np.ndarray, List[Any], float, str, str, Optional[str]]:
        """
        Routes inference request to Champion or Canary based on active traffic split or header override.
        Returns the frame, detections, timing, variant, model name, and checkpoint hash.
        """
        variant = "champion"

        with self._lock:
            if not self.champion_engine.model_loaded:
                raise ModelUnavailableError("Inspection model is unavailable")
            canary_ready = self.canary_gate_passed and self.canary_engine is not None and self.canary_engine.model_loaded
            
            if forced_variant == "canary":
                if not canary_ready or not self.enabled:
                    raise ModelUnavailableError("A vetted canary is not active")
                variant = "canary"
            elif forced_variant == "champion":
                variant = "champion"
            elif self.enabled and canary_ready and self.canary_percentage > 0.0:
                roll = random.uniform(0.0, 100.0)
                if roll < self.canary_percentage:
                    variant = "canary"
                else:
                    variant = "champion"
            else:
                variant = "champion"

            selected_engine = self.canary_engine if (variant == "canary" and canary_ready) else self.champion_engine
            selected_name = self.canary_name if variant == "canary" else self.champion_name
            stats = self.telemetry[variant]

        # Execute inference outside lock to avoid blocking other concurrent requests
        annotated, detections, inf_ms = selected_engine.run_inference(frame, conf_threshold, annotate)

        # Record comparative metrics
        with self._lock:
            stats["requests"] += 1
            stats["total_latency_ms"] += inf_ms
            stats["latencies"].append(inf_ms)
            if len(detections) > 0:
                stats["defective_requests"] += 1
                stats["total_defects"] += len(detections)

        return annotated, detections, inf_ms, variant, selected_name, selected_engine.model_sha256

    def get_config(self) -> Dict[str, Any]:
        """Returns current canary router configuration."""
        with self._lock:
            return {
                "enabled": self.enabled,
                "canary_percentage": self.canary_percentage,
                "champion_name": self.champion_name,
                "champion_path": str(self.champion_engine.model_path) if self.champion_engine else "N/A",
                "canary_name": self.canary_name,
                "canary_path": self.canary_path,
                "canary_loaded": self.canary_engine is not None and self.canary_engine.model_loaded,
                "canary_gate_passed": self.canary_gate_passed,
                "routing_strategy": self.routing_strategy
            }

    def update_config(
        self,
        enabled: Optional[bool] = None,
        canary_percentage: Optional[float] = None,
        canary_path: Optional[str] = None,
        champion_name: Optional[str] = None,
        canary_name: Optional[str] = None
    ) -> Dict[str, Any]:
        """Dynamically adjusts routing parameters or loads a new candidate model without restarting."""
        candidate = self._prepare_candidate(canary_path) if canary_path else None

        with self._lock:
            if enabled and (candidate is not None or not self.canary_gate_passed):
                raise ValueError("Run the model gate through retraining before enabling candidate traffic")
            if candidate is not None:
                if candidate.model_sha256 == self.champion_engine.model_sha256:
                    raise ValueError("Candidate checkpoint is identical to the champion")
                self.canary_engine = candidate
                self.canary_path = candidate.model_path
                self.canary_gate_passed = False
                self.enabled = False
                self.telemetry["canary"] = self._new_telemetry()
                self._release_revision += 1
            if enabled is not None:
                self.enabled = enabled
            if canary_percentage is not None:
                self.canary_percentage = max(0.0, min(100.0, canary_percentage))
            if champion_name:
                self.champion_name = champion_name
            if canary_name:
                self.canary_name = canary_name

        logger.info(f"Canary routing updated: enabled={self.enabled}, split={self.canary_percentage}%")
        return self.get_config()

    def get_comparative_metrics(self) -> Dict[str, Any]:
        """Calculates side-by-side performance analytics between Champion and Canary models."""
        with self._lock:
            def _compile_stats(variant: str, engine_obj: Optional[YOLOInferenceEngine], name: str):
                data = self.telemetry[variant]
                reqs = data["requests"]
                lats = list(data["latencies"])
                mean_lat = round(sum(lats) / len(lats), 2) if lats else 0.0
                min_lat = round(min(lats), 2) if lats else 0.0
                max_lat = round(max(lats), 2) if lats else 0.0
                p95_lat = round(float(np.percentile(lats, 95)), 2) if lats else 0.0
                det_rate = round((data["defective_requests"] / reqs) * 100.0, 2) if reqs > 0 else 0.0

                return {
                    "model_name": name,
                    "model_path": str(engine_obj.model_path) if engine_obj else "N/A",
                    "model_variant": variant,
                    "inferences_count": reqs,
                    "mean_latency_ms": mean_lat,
                    "min_latency_ms": min_lat,
                    "max_latency_ms": max_lat,
                    "p95_latency_ms": p95_lat,
                    "defective_inferences": data["defective_requests"],
                    "defect_detection_rate_percent": det_rate,
                    "total_defects_found": data["total_defects"]
                }

            champ_stats = _compile_stats("champion", self.champion_engine, self.champion_name)
            canary_stats = _compile_stats("canary", self.canary_engine, self.canary_name)

            return {
                "canary_enabled": self.enabled,
                "canary_percentage": self.canary_percentage,
                "routing_strategy": self.routing_strategy,
                "total_inferences": champ_stats["inferences_count"] + canary_stats["inferences_count"],
                "champion": champ_stats,
                "canary": canary_stats
            }

    def promote_challenger(self) -> Dict[str, Any]:
        """
        Promotes the challenger model into primary Champion status.
        Resets canary traffic to 0% and disables canary mode.
        """
        with self._lock:
            if self.canary_engine is None or not self.canary_engine.model_loaded or not self.canary_gate_passed:
                return {
                    "status": "error",
                    "message": "Promotion requires a challenger that passed the model gate.",
                    "config": self.get_config()
                }

            promoted_name = self.canary_name
            self.champion_engine = self.canary_engine
            self.champion_name = f"{promoted_name} (Promoted)"
            self.telemetry["champion"] = self.telemetry["canary"]
            
            # Reset canary
            self.canary_engine = None
            self.canary_path = None
            self.canary_gate_passed = False
            self.canary_name = "Challenger-Candidate"
            self.telemetry["canary"] = self._new_telemetry()
            self.enabled = False
            self.canary_percentage = 0.0
            self._release_revision += 1

            logger.info(f"🏆 Challenger model '{promoted_name}' successfully PROMOTED to Champion!")

            return {
                "status": "success",
                "message": f"Challenger model '{promoted_name}' successfully promoted to primary Champion. 100% traffic restored to Champion.",
                "config": self.get_config()
            }

    def rollback(self) -> Dict[str, Any]:
        """
        Instant emergency kill-switch.
        Immediately diverts 100% of factory traffic to Champion with zero downtime.
        """
        with self._lock:
            self.enabled = False
            self.canary_percentage = 0.0
            self._release_revision += 1
            logger.warning("🚨 CANARY ROLLBACK TRIGGERED: 100% traffic redirected to Champion.")
            return {
                "status": "success",
                "message": "Canary traffic successfully killed. 100% traffic routed to primary Champion.",
                "config": self.get_config()
            }

# Singleton router instance initialized with the primary production engine
canary_router = CanaryRouter(champion_engine=default_champion_engine)
