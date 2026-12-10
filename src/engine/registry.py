from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import json
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.contracts.engine_protocol import EngineManifest, EngineStage


_STAGE_ORDER = {
    EngineStage.PASS_0_PRIOR: 0,
    EngineStage.PASS_1_TACTICAL: 1,
    EngineStage.PASS_2_PROJECTION: 2,
}


@dataclass(frozen=True)
class RegisteredEngine:
    manifest: EngineManifest
    runner: Optional[Callable[..., Any]] = None


class EngineRegistry:
    """
    Self-describing engine registry supporting:
      1) Strict acyclic topological ordering (Kahn's algorithm + stage ordering)
      2) Combined engine version fingerprint (auto-invalidates L3/L4 caches on any engine upgrade)
      3) Capability introspection for app-layer auto-discovery & doctor diagnostics
    """

    def __init__(self) -> None:
        self._nodes: Dict[str, RegisteredEngine] = {}

    def register(
        self,
        manifest: EngineManifest,
        runner: Optional[Callable[..., Any]] = None,
        replace: bool = True,
    ) -> None:
        if not replace and manifest.engine_id in self._nodes:
            raise ValueError(f"Duplicate engine_id registration: {manifest.engine_id}")
        self._nodes[manifest.engine_id] = RegisteredEngine(manifest=manifest, runner=runner)

    def get(self, engine_id: str) -> Optional[RegisteredEngine]:
        return self._nodes.get(engine_id)

    def list_manifests(self) -> List[EngineManifest]:
        return [node.manifest for node in self.ordered_nodes()]

    def manifest_map(self) -> Dict[str, Dict[str, Any]]:
        return {m.engine_id: m.to_dict() for m in self.list_manifests()}

    def all_capabilities(self) -> List[str]:
        caps = set()
        for node in self._nodes.values():
            caps.update(node.manifest.provides)
        return sorted(caps)

    def version_fingerprint(self) -> str:
        """Deterministic short hash of all registered engine IDs, versions, stages, and capabilities."""
        payload = [
            {
                "id": m.engine_id,
                "v": m.version,
                "stage": m.stage.value,
                "provides": sorted(m.provides),
            }
            for m in self.list_manifests()
        ]
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:12]

    def ordered_nodes(self) -> List[RegisteredEngine]:
        """Return engines in deterministic topological + stage order; raise ValueError on cycles or stage inversions."""
        cap_provider: Dict[str, str] = {}
        for eid, node in self._nodes.items():
            for cap in node.manifest.provides:
                cap_provider[cap] = eid

        adj: Dict[str, List[str]] = {eid: [] for eid in self._nodes}
        indeg: Dict[str, int] = {eid: 0 for eid in self._nodes}

        for eid, node in self._nodes.items():
            for req_cap in node.manifest.requires:
                prov_id = cap_provider.get(req_cap)
                if prov_id is None:
                    raise ValueError(f"Engine '{eid}' requires unknown capability '{req_cap}'")
                if prov_id == eid:
                    raise ValueError(f"Engine '{eid}' self-depends on capability '{req_cap}'")
                prov_stage = _STAGE_ORDER[self._nodes[prov_id].manifest.stage]
                cur_stage = _STAGE_ORDER[node.manifest.stage]
                if prov_stage > cur_stage:
                    raise ValueError(
                        f"Stage inversion: '{eid}' ({node.manifest.stage.value}) cannot require "
                        f"'{req_cap}' provided by later stage '{prov_id}' ({self._nodes[prov_id].manifest.stage.value})"
                    )
                if eid not in adj[prov_id]:
                    adj[prov_id].append(eid)
                    indeg[eid] += 1

        ready = sorted(
            [eid for eid, d in indeg.items() if d == 0],
            key=lambda e: (_STAGE_ORDER[self._nodes[e].manifest.stage], e),
        )
        q: deque[str] = deque(ready)
        ordered: List[RegisteredEngine] = []

        while q:
            cur = q.popleft()
            ordered.append(self._nodes[cur])
            newly_ready: List[str] = []
            for nxt in adj[cur]:
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    newly_ready.append(nxt)
            if newly_ready:
                newly_ready.sort(key=lambda e: (_STAGE_ORDER[self._nodes[e].manifest.stage], e))
                q.extend(newly_ready)

        if len(ordered) != len(self._nodes):
            raise ValueError("Circular dependency detected in EngineRegistry")
        return ordered

    def summary(self) -> Dict[str, Any]:
        return {
            "engine_count": len(self._nodes),
            "version_fingerprint": self.version_fingerprint(),
            "execution_order": [n.manifest.engine_id for n in self.ordered_nodes()],
            "capabilities": self.all_capabilities(),
            "manifests": self.manifest_map(),
        }


def build_default_engine_registry() -> EngineRegistry:
    """Create the canonical V3.2 engine registry with Pass 0, Pass 1, and Pass 2 nodes."""
    reg = EngineRegistry()
    reg.register(
        EngineManifest(
            engine_id="engine1_talent",
            version="2.1.0",
            stage=EngineStage.PASS_0_PRIOR,
            provides=frozenset({"team.talent_v21", "players.nine_dims_v21", "team.five_channels_v21"}),
            requires=frozenset(),
            exported_modifiers=frozenset(),
        )
    )
    reg.register(
        EngineManifest(
            engine_id="engine2_fatigue",
            version="2.1.0",
            stage=EngineStage.PASS_0_PRIOR,
            provides=frozenset({"schedule.fatigue_v21", "players.workload_14d_v21"}),
            requires=frozenset(),
            exported_modifiers=frozenset({"schedule_attack_mod", "schedule_defense_mod", "schedule_ppda_mod"}),
        )
    )
    reg.register(
        EngineManifest(
            engine_id="engine2_ml_readiness",
            version="2.5.0",
            stage=EngineStage.PASS_0_PRIOR,
            provides=frozenset({"players.ml_readiness", "squad.readiness_bridge", "match.physical_audit"}),
            requires=frozenset(),
            exported_modifiers=frozenset({"ml_attack_delta", "ml_defense_delta", "ml_press_delta", "ml_gk_delta"}),
        )
    )
    reg.register(
        EngineManifest(
            engine_id="engine3_tactical",
            version="3.2.0",
            stage=EngineStage.PASS_1_TACTICAL,
            provides=frozenset(
                {
                    "tactical.coach_profile",
                    "tactical.environment",
                    "tactical.cross_matchup",
                    "tactical.tempo_15m",
                    "tactical.post_drift",
                }
            ),
            requires=frozenset({"team.talent_v21", "schedule.fatigue_v21", "players.ml_readiness"}),
            exported_modifiers=frozenset(
                {
                    "tactical_attack_mod",
                    "tactical_defense_mod",
                    "tactical_tilt_delta",
                    "tactical_ppda_mod",
                    "env_intensity_mod",
                }
            ),
        )
    )
    reg.register(
        EngineManifest(
            engine_id="engine_simulation",
            version="3.2.0",
            stage=EngineStage.PASS_2_PROJECTION,
            provides=frozenset(
                {
                    "simulation.match_expectation",
                    "simulation.scoreline_poisson",
                    "simulation.mc_timeline_15m",
                    "simulation.what_if",
                }
            ),
            requires=frozenset({"team.talent_v21", "schedule.fatigue_v21", "tactical.cross_matchup"}),
            exported_modifiers=frozenset({"our_gk_lambda_delta", "opp_gk_lambda_delta"}),
        )
    )
    return reg


_DEFAULT_REGISTRY = build_default_engine_registry()


def get_default_engine_registry() -> EngineRegistry:
    return _DEFAULT_REGISTRY
