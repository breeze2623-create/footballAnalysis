from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from src.common.paths import get_params_dir, get_params_write_dir
from src.contracts.engine_protocol import freeze_payload, unfreeze_payload
from src.contracts.param_protocol import (
    OptimizationStage,
    ParamPack,
    ParamSpace,
    ParamSpec,
    ResolvedParamBundle,
    compute_param_values_hash,
)


def _slug(val: Optional[str]) -> str:
    raw = str(val or "").strip().lower().replace("-", "_")
    return "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in raw).strip("_") or "default"


def build_default_param_spaces() -> Dict[str, ParamSpace]:
    """
    Canonical self-declared parameter spaces for all tunable V4.0 engine domains.
    Every default value matches V3.2 bit-for-bit so zero drift occurs until calibrated packs activate.
    Note: V2.1 Engine 1 & Engine 2 Python kernels remain 100% SHA-256 read-only;
    Engine 1 priors are injected via cfg, and Engine 2 schedule multipliers live in Simulation/Coordinator.
    """
    spaces: List[ParamSpace] = [
        ParamSpace(
            engine_id="engine1_prior",
            schema_version="1.0.0",
            specs=(
                ParamSpec("bayesian_k", "engine1_prior", OptimizationStage.STAGE_A_PRIOR, "int", 5, 2, 14, 5.0, 2.5, step=1, unit="matches", description="Empirical-Bayes shrinkage strength k for team NPxG baseline"),
                ParamSpec("league_prior_npxg", "engine1_prior", OptimizationStage.STAGE_A_PRIOR, "float", 1.32, 0.90, 1.85, 1.32, 0.18, unit="npxg", description="League-wide prior NPxG for per match"),
                ParamSpec("league_prior_npxga", "engine1_prior", OptimizationStage.STAGE_A_PRIOR, "float", 1.32, 0.90, 1.85, 1.32, 0.18, unit="npxg", description="League-wide prior NPxG against per match"),
                ParamSpec("sliding_window_minutes", "engine1_prior", OptimizationStage.STAGE_A_PRIOR, "int", 900, 540, 1620, 900.0, 240.0, step=90, unit="minutes", description="Player rolling form window in minutes"),
            ),
        ),
        ParamSpace(
            engine_id="engine2_schedule_mod",
            schema_version="1.0.0",
            specs=(
                ParamSpec("short_rest_72h_delta", "engine2_schedule_mod", OptimizationStage.STAGE_B_RESIDUAL, "float", -0.06, -0.12, -0.005, -0.06, 0.025, monotonic_sign=-1, description="Attack/defense net penalty when rest < 72h"),
                ParamSpec("ample_rest_144h_delta", "engine2_schedule_mod", OptimizationStage.STAGE_B_RESIDUAL, "float", 0.02, 0.0, 0.06, 0.02, 0.015, monotonic_sign=+1, description="Net freshness bonus when rest >= 144h"),
                ParamSpec("rest_diff_divisor", "engine2_schedule_mod", OptimizationStage.STAGE_B_RESIDUAL, "float", 120.0, 60.0, 240.0, 120.0, 40.0, monotonic_sign=+1, unit="hours", description="Hours scaling divisor for rest differential vs opponent"),
                ParamSpec("rest_diff_cap", "engine2_schedule_mod", OptimizationStage.STAGE_B_RESIDUAL, "float", 0.05, 0.02, 0.09, 0.05, 0.018, monotonic_sign=+1, description="Absolute clamp on rest differential multiplier"),
                ParamSpec("travel_1000km_delta", "engine2_schedule_mod", OptimizationStage.STAGE_B_RESIDUAL, "float", -0.03, -0.07, 0.0, -0.03, 0.015, monotonic_sign=-1, description="Long-haul 7-day travel penalty (>=1000km)"),
                ParamSpec("travel_500km_delta", "engine2_schedule_mod", OptimizationStage.STAGE_B_RESIDUAL, "float", -0.015, -0.04, 0.0, -0.015, 0.01, monotonic_sign=-1, description="Medium 7-day travel penalty (>=500km)"),
                ParamSpec("prev_et_delta", "engine2_schedule_mod", OptimizationStage.STAGE_B_RESIDUAL, "float", -0.06, -0.12, -0.01, -0.06, 0.025, monotonic_sign=-1, description="Penalty after previous 120-minute extra time"),
                ParamSpec("prev_red_delta", "engine2_schedule_mod", OptimizationStage.STAGE_B_RESIDUAL, "float", -0.04, -0.09, 0.0, -0.04, 0.02, monotonic_sign=-1, description="Penalty after playing >=20m down a man"),
                ParamSpec("prev_low_poss_delta", "engine2_schedule_mod", OptimizationStage.STAGE_B_RESIDUAL, "float", -0.04, -0.09, 0.0, -0.04, 0.02, monotonic_sign=-1, description="Penalty after <38% possession chasing drain"),
                ParamSpec("ppda_fatigue_scale", "engine2_schedule_mod", OptimizationStage.STAGE_B_RESIDUAL, "float", 1.5, 0.8, 2.4, 1.5, 0.35, monotonic_sign=+1, description="Pressing (PPDA) sensitivity to fatigue delta"),
            ),
        ),
        ParamSpace(
            engine_id="engine2_ml_readiness",
            schema_version="1.0.0",
            specs=(
                ParamSpec("ridge_alpha_outfield", "engine2_ml_readiness", OptimizationStage.STAGE_A_PRIOR, "float", 30.0, 5.0, 120.0, 30.0, 22.0, description="Sign-constrained Ridge L2 prior shrinkage for outfielders"),
                ParamSpec("ridge_alpha_gk", "engine2_ml_readiness", OptimizationStage.STAGE_A_PRIOR, "float", 20.0, 5.0, 80.0, 20.0, 15.0, description="Sign-constrained Ridge L2 prior shrinkage for goalkeepers"),
                ParamSpec("eb_intercept_k", "engine2_ml_readiness", OptimizationStage.STAGE_A_PRIOR, "float", 20.0, 6.0, 50.0, 20.0, 10.0, description="Empirical-Bayes player random intercept shrinkage denominator"),
                ParamSpec("eb_slope_k", "engine2_ml_readiness", OptimizationStage.STAGE_A_PRIOR, "float", 16.0, 5.0, 45.0, 16.0, 9.0, description="Empirical-Bayes player fatigue slope shrinkage denominator"),
                ParamSpec("gbm_max_depth", "engine2_ml_readiness", OptimizationStage.STAGE_A_PRIOR, "int", 3, 2, 5, 3.0, 1.0, step=1, description="Monotone HistGBM max tree depth"),
                ParamSpec("gbm_min_samples_leaf", "engine2_ml_readiness", OptimizationStage.STAGE_A_PRIOR, "int", 30, 15, 70, 30.0, 12.0, step=5, description="Monotone HistGBM min samples per leaf"),
                ParamSpec("gbm_l2_reg", "engine2_ml_readiness", OptimizationStage.STAGE_A_PRIOR, "float", 6.0, 1.0, 22.0, 6.0, 4.5, description="Monotone HistGBM L2 leaf regularization"),
                ParamSpec("gbm_max_iter", "engine2_ml_readiness", OptimizationStage.STAGE_A_PRIOR, "int", 80, 40, 160, 80.0, 25.0, step=10, description="Monotone HistGBM boosting iterations"),
                ParamSpec("gbm_learning_rate", "engine2_ml_readiness", OptimizationStage.STAGE_A_PRIOR, "float", 0.04, 0.015, 0.10, 0.04, 0.02, description="Monotone HistGBM learning rate"),
                ParamSpec("m3_ridge_weight", "engine2_ml_readiness", OptimizationStage.STAGE_A_PRIOR, "float", 0.50, 0.15, 0.85, 0.50, 0.18, description="Blend weight of Ridge in M3 (1 - weight goes to HistGBM)"),
                ParamSpec("readiness_ml_weight", "engine2_ml_readiness", OptimizationStage.STAGE_A_PRIOR, "float", 0.40, 0.25, 0.55, 0.40, 0.08, description="Weight of ML predicted delta in 0-100 readiness score"),
                ParamSpec("readiness_freshness_weight", "engine2_ml_readiness", OptimizationStage.STAGE_A_PRIOR, "float", 0.25, 0.15, 0.40, 0.25, 0.06, description="Weight of physiological freshness in 0-100 readiness score"),
                ParamSpec("bridge_trend_divisor", "engine2_ml_readiness", OptimizationStage.STAGE_A_PRIOR, "float", 300.0, 180.0, 500.0, 300.0, 75.0, description="Scaling divisor converting squad trend score to orthogonal delta"),
                ParamSpec("bridge_red_coef", "engine2_ml_readiness", OptimizationStage.STAGE_A_PRIOR, "float", -0.18, -0.30, -0.05, -0.18, 0.06, monotonic_sign=-1, description="Penalty coefficient for red-tier player weight share"),
                ParamSpec("bridge_overload_coef", "engine2_ml_readiness", OptimizationStage.STAGE_A_PRIOR, "float", -0.025, -0.06, -0.005, -0.025, 0.012, monotonic_sign=-1, description="Penalty coefficient for squad acute overload excess"),
            ),
        ),
        ParamSpace(
            engine_id="engine3_tactical",
            schema_version="1.1.0",
            specs=(
                ParamSpec("eb_k_shrink", "engine3_tactical", OptimizationStage.STAGE_B_RESIDUAL, "float", 8.0, 3.0, 25.0, 8.0, 4.5, description="Empirical-Bayes shrinkage k for 1D tactical residual adaptation"),
                ParamSpec("style_second_dim_weight", "engine3_tactical", OptimizationStage.STAGE_B_RESIDUAL, "float", 0.50, 0.10, 0.90, 0.50, 0.20, description="Additive weight of second 1D tactical style dimension"),
                ParamSpec("venue_residual_att", "engine3_tactical", OptimizationStage.STAGE_B_RESIDUAL, "float", 0.08, 0.01, 0.22, 0.08, 0.04, description="Venue attack offset removed before tactical residual slicing"),
                ParamSpec("venue_residual_def", "engine3_tactical", OptimizationStage.STAGE_B_RESIDUAL, "float", 0.08, 0.01, 0.22, 0.08, 0.04, description="Venue defense offset removed before tactical residual slicing"),
                ParamSpec("venue_residual_tilt", "engine3_tactical", OptimizationStage.STAGE_B_RESIDUAL, "float", 0.03, 0.005, 0.08, 0.03, 0.015, description="Venue tilt offset removed before tactical residual slicing"),
                ParamSpec("sandwich_cup_intensity_delta", "engine3_tactical", OptimizationStage.STAGE_B_RESIDUAL, "float", -0.03, -0.07, 0.0, -0.03, 0.015, monotonic_sign=-1, description="Intensity delta for cup-before-league 96h sandwich"),
                ParamSpec("sandwich_priority_intensity_delta", "engine3_tactical", OptimizationStage.STAGE_B_RESIDUAL, "float", -0.025, -0.06, 0.0, -0.025, 0.015, monotonic_sign=-1, description="Additional intensity delta when domestic stakes are high"),
                ParamSpec("high_stakes_intensity_boost", "engine3_tactical", OptimizationStage.STAGE_B_RESIDUAL, "float", 0.015, 0.0, 0.04, 0.015, 0.01, monotonic_sign=+1, description="Intensity boost in title or relegation six-pointer league games"),
                ParamSpec("lineup_recency_decay", "engine3_tactical", OptimizationStage.STAGE_B_RESIDUAL, "float", 0.78, 0.60, 0.92, 0.78, 0.08, description="Exponential recency decay for starting XI slot selection"),
                ParamSpec("personnel_impact_scale", "engine3_tactical", OptimizationStage.STAGE_B_RESIDUAL, "float", 1.0, 0.30, 1.50, 1.0, 0.25, monotonic_sign=+1, description="Scaling multiplier for missing-starter replacement drop-off"),
            ),
        ),
        ParamSpace(
            engine_id="engine_simulation",
            schema_version="1.0.0",
            specs=(
                ParamSpec("venue_att_shift", "engine_simulation", OptimizationStage.STAGE_B_RESIDUAL, "float", 0.08, 0.0, 0.24, 0.08, 0.045, unit="npxg", description="Home/away NPxG attacking venue shift"),
                ParamSpec("venue_def_shift", "engine_simulation", OptimizationStage.STAGE_B_RESIDUAL, "float", 0.08, 0.0, 0.24, 0.08, 0.045, unit="npxg", description="Home/away NPxG defensive venue shift"),
                ParamSpec("venue_tilt_shift", "engine_simulation", OptimizationStage.STAGE_B_RESIDUAL, "float", 0.03, 0.0, 0.08, 0.03, 0.015, description="Home/away half-pitch tilt venue shift"),
                ParamSpec("dixon_coles_rho", "engine_simulation", OptimizationStage.STAGE_C_PROJECTION, "float", -0.06, -0.18, 0.05, -0.06, 0.045, description="Dixon-Coles low-score dependence parameter rho"),
                ParamSpec("finishing_shrink", "engine_simulation", OptimizationStage.STAGE_C_PROJECTION, "float", 0.35, 0.0, 0.65, 0.35, 0.14, description="Finishing edge (xGOT - xG) shrinkage weight into goal lambda"),
                ParamSpec("gk_shot_stopping_shrink", "engine_simulation", OptimizationStage.STAGE_C_PROJECTION, "float", 0.25, 0.05, 0.50, 0.25, 0.10, description="Symmetric starting-GK shot-stopping shrinkage weight"),
                ParamSpec("penalty_rate_for", "engine_simulation", OptimizationStage.STAGE_C_PROJECTION, "float", 0.11, 0.04, 0.22, 0.11, 0.035, unit="goals", description="Expected penalty goals for per match"),
                ParamSpec("penalty_rate_against", "engine_simulation", OptimizationStage.STAGE_C_PROJECTION, "float", 0.11, 0.04, 0.22, 0.11, 0.035, unit="goals", description="Expected penalty goals against per match"),
                ParamSpec("prob_temperature", "engine_simulation", OptimizationStage.STAGE_C_PROJECTION, "float", 1.0, 0.75, 1.35, 1.0, 0.12, description="Post-Poisson probability calibration temperature (1.0 = identity)"),
            ),
        ),
    ]
    return {sp.engine_id: sp for sp in spaces}


class ParamRegistry:
    """Central registry of self-declared engine ParamSpaces."""

    def __init__(self, spaces: Optional[Dict[str, ParamSpace]] = None):
        self._spaces: Dict[str, ParamSpace] = dict(spaces or build_default_param_spaces())

    def register(self, space: ParamSpace) -> None:
        self._spaces[space.engine_id] = space

    def get(self, engine_id: str) -> Optional[ParamSpace]:
        return self._spaces.get(engine_id)

    def engine_ids(self) -> List[str]:
        return sorted(self._spaces.keys())

    def all_spaces(self) -> Dict[str, ParamSpace]:
        return dict(self._spaces)

    def defaults_for(self, engine_id: str) -> Dict[str, Any]:
        sp = self._spaces.get(engine_id)
        return sp.defaults() if sp is not None else {}

    def specs_by_stage(self, stage: OptimizationStage, target_engines: Optional[Iterable[str]] = None) -> List[ParamSpec]:
        allowed = set(target_engines) if target_engines is not None else set(self._spaces.keys())
        out: List[ParamSpec] = []
        for eid in sorted(allowed):
            sp = self._spaces.get(eid)
            if sp is None:
                continue
            for spec in sp.specs:
                if spec.stage == stage and spec.tunable:
                    out.append(spec)
        return out

    def schema_fingerprint(self) -> str:
        payload = {eid: self._spaces[eid].to_dict() for eid in sorted(self._spaces.keys())}
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:12]

    def summary(self) -> Dict[str, Any]:
        return {
            "engine_domains": self.engine_ids(),
            "total_tunable_params": sum(len(sp.tunable_specs()) for sp in self._spaces.values()),
            "schema_fingerprint": self.schema_fingerprint(),
            "spaces": {eid: sp.to_dict() for eid, sp in sorted(self._spaces.items())},
        }


_DEFAULT_PARAM_REGISTRY = ParamRegistry()


def get_default_param_registry() -> ParamRegistry:
    return _DEFAULT_PARAM_REGISTRY


class ParamStore:
    """
    L0 Git-tracked versioned parameter pack store (`database/reference/params/`).
    Resolves effective parameters via 4-tier scope inheritance:
      1) Code Defaults (V3.2 bit-identical)
      2) Global Pack (`global/<engine_id>.v<ver>.json`)
      3) League Pack (`leagues/<league_slug>/<engine_id>.v<ver>.json`)
      4) Optional Team Pack (`teams/<team_key>/<engine_id>.v<ver>.json`)
    """

    def __init__(
        self,
        params_dir: Optional[Path] = None,
        registry: Optional[ParamRegistry] = None,
    ):
        self.params_dir = Path(params_dir) if params_dir is not None else get_params_dir()
        self.registry = registry or get_default_param_registry()

    def manifest_path(self) -> Path:
        return self.params_dir / "active_manifest.json"

    def load_manifest(self) -> Dict[str, Any]:
        p = self.manifest_path()
        if not p.exists():
            return {"version": "4.0.0", "active": {}, "history": []}
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return {"version": "4.0.0", "active": {}, "history": []}

    def _scope_rel_dir(self, scope: str) -> Path:
        if scope == "global":
            return Path("global")
        if scope.startswith("league:"):
            return Path("leagues") / _slug(scope.split(":", 1)[1])
        if scope.startswith("team:"):
            return Path("teams") / _slug(scope.split(":", 1)[1])
        return Path(_slug(scope))

    def pack_path(self, scope: str, engine_id: str, version: str) -> Path:
        return self.params_dir / self._scope_rel_dir(scope) / f"{engine_id}.v{version}.json"

    def load_pack(self, scope: str, engine_id: str, version: Optional[str] = None) -> Optional[ParamPack]:
        if version is None:
            manifest = self.load_manifest()
            version = (manifest.get("active", {}).get(scope) or {}).get(engine_id)
        if not version:
            return None
        fp = self.pack_path(scope, engine_id, str(version))
        if not fp.exists():
            return None
        return ParamPack.from_dict(json.loads(fp.read_text(encoding="utf-8")))

    def resolve(
        self,
        league_slug: Optional[str] = None,
        team_key: Optional[str] = None,
        overrides: Optional[Mapping[str, Mapping[str, Any]]] = None,
    ) -> ResolvedParamBundle:
        """Resolve effective immutable parameter bundle using 4-tier scope precedence."""
        lg_norm = _slug(league_slug) if (league_slug and str(league_slug).strip()) else "global"
        tk_norm = _slug(team_key) if team_key else None
        manifest = self.load_manifest()
        active_map = manifest.get("active") or {}

        scopes = ["global"]
        if lg_norm and lg_norm != "global":
            scopes.append(f"league:{lg_norm}")
        if tk_norm:
            scopes.append(f"team:{tk_norm}")

        params_by_engine: Dict[str, Dict[str, Any]] = {}
        lineage_by_engine: Dict[str, Dict[str, Any]] = {}

        for eid in self.registry.engine_ids():
            sp = self.registry.get(eid)
            assert sp is not None
            merged = sp.defaults()
            applied_layers: List[Dict[str, Any]] = [{"scope": "code_default", "version": "3.2.0"}]

            for sc in scopes:
                ver = (active_map.get(sc) or {}).get(eid)
                if not ver:
                    continue
                pack = self.load_pack(sc, eid, str(ver))
                if pack is None:
                    continue
                validated = sp.validate_and_clamp({**merged, **unfreeze_payload(pack.values)})
                merged = validated
                applied_layers.append(
                    {
                        "scope": sc,
                        "version": pack.version,
                        "content_hash": pack.content_hash,
                        "corpus_fingerprint": pack.corpus_fingerprint,
                    }
                )

            if overrides and eid in overrides:
                merged = sp.validate_and_clamp({**merged, **dict(overrides[eid] or {})})
                applied_layers.append({"scope": "runtime_override", "version": "ephemeral"})

            params_by_engine[eid] = merged
            lineage_by_engine[eid] = {
                "active_hash": compute_param_values_hash(merged),
                "layers": applied_layers,
            }

        bundle_fp = compute_param_values_hash(params_by_engine)[:12]
        return ResolvedParamBundle(
            league_slug=lg_norm,
            team_key=tk_norm,
            params_by_engine=params_by_engine,
            lineage_by_engine=lineage_by_engine,
            bundle_fingerprint=bundle_fp,
        )

    def next_version(self, scope: str, engine_id: str) -> str:
        manifest = self.load_manifest()
        cur = (manifest.get("active", {}).get(scope) or {}).get(engine_id)
        if not cur:
            return "1.0.0"
        parts = [int(p) for p in str(cur).split(".") if p.isdigit()]
        while len(parts) < 3:
            parts.append(0)
        return f"{parts[0]}.{parts[1] + 1}.0"

    def save_and_activate_pack(
        self,
        pack: ParamPack,
        activate: bool = True,
        write_dir: Optional[Path] = None,
    ) -> Path:
        base = Path(write_dir) if write_dir is not None else self.params_dir
        target = base / self._scope_rel_dir(pack.scope) / f"{pack.engine_id}.v{pack.version}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(pack.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

        if activate:
            m_path = base / "active_manifest.json"
            manifest = json.loads(m_path.read_text(encoding="utf-8")) if m_path.exists() else {"version": "4.0.0", "active": {}, "history": []}
            manifest.setdefault("active", {}).setdefault(pack.scope, {})
            prev = manifest["active"][pack.scope].get(pack.engine_id)
            manifest["active"][pack.scope][pack.engine_id] = pack.version
            manifest.setdefault("history", []).append(
                {
                    "timestamp_utc": datetime.now(timezone.utc).replace(tzinfo=None).isoformat() + "Z",
                    "action": "activate",
                    "scope": pack.scope,
                    "engine_id": pack.engine_id,
                    "from_version": prev,
                    "to_version": pack.version,
                    "content_hash": pack.content_hash,
                }
            )
            m_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        return target

    def rollback(self, scope: str, engine_id: str, to_version: Optional[str] = None) -> Dict[str, Any]:
        m_path = self.manifest_path()
        manifest = self.load_manifest()
        cur = (manifest.get("active", {}).get(scope) or {}).get(engine_id)
        target_ver = to_version
        if target_ver is None:
            # Find most recent prior version from history
            for ev in reversed(manifest.get("history", [])):
                if ev.get("scope") == scope and ev.get("engine_id") == engine_id and ev.get("to_version") == cur:
                    target_ver = ev.get("from_version")
                    break
        if target_ver is None:
            # Remove scope override to fall back to parent scope/code defaults
            if scope in manifest.get("active", {}) and engine_id in manifest["active"][scope]:
                del manifest["active"][scope][engine_id]
        else:
            fp = self.pack_path(scope, engine_id, str(target_ver))
            if not fp.exists():
                raise FileNotFoundError(f"Target rollback pack does not exist: {fp}")
            manifest.setdefault("active", {}).setdefault(scope, {})[engine_id] = str(target_ver)

        manifest.setdefault("history", []).append(
            {
                "timestamp_utc": datetime.now(timezone.utc).replace(tzinfo=None).isoformat() + "Z",
                "action": "rollback",
                "scope": scope,
                "engine_id": engine_id,
                "from_version": cur,
                "to_version": target_ver,
            }
        )
        m_path.parent.mkdir(parents=True, exist_ok=True)
        m_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"scope": scope, "engine_id": engine_id, "from_version": cur, "to_version": target_ver}

    def list_packs(self) -> Dict[str, Any]:
        manifest = self.load_manifest()
        files = sorted(str(p.relative_to(self.params_dir)) for p in self.params_dir.rglob("*.v*.json")) if self.params_dir.exists() else []
        return {
            "params_dir": str(self.params_dir),
            "active": manifest.get("active", {}),
            "packs": files,
            "history_count": len(manifest.get("history", [])),
        }

    def diff_against_defaults(self, league_slug: Optional[str] = None, team_key: Optional[str] = None) -> Dict[str, Any]:
        resolved = self.resolve(league_slug=league_slug, team_key=team_key)
        diffs: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for eid in self.registry.engine_ids():
            defaults = self.registry.defaults_for(eid)
            cur = resolved.for_engine(eid)
            ediff = {}
            for k, dv in defaults.items():
                cv = cur.get(k, dv)
                if cv != dv:
                    ediff[k] = {"default": dv, "active": cv}
            if ediff:
                diffs[eid] = ediff
        return {
            "league_slug": resolved.league_slug,
            "bundle_fingerprint": resolved.bundle_fingerprint,
            "diffs": diffs,
        }


def resolve_engine_params(
    cfg: Mapping[str, Any],
    overrides: Optional[Mapping[str, Mapping[str, Any]]] = None,
    params_dir: Optional[Path] = None,
) -> ResolvedParamBundle:
    store = ParamStore(params_dir=params_dir)
    lg = str(cfg.get("fotmob_league_slug") or "").strip() or None
    return store.resolve(
        league_slug=lg,
        team_key=str(cfg.get("team_key")) if cfg.get("team_key") else None,
        overrides=overrides,
    )


def apply_engine1_prior_to_cfg(
    cfg: Mapping[str, Any],
    param_bundle: Optional[ResolvedParamBundle] = None,
) -> Dict[str, Any]:
    """
    Inject calibrated Engine 1 priors into a shallow copy of `cfg` WITHOUT modifying
    a single byte of the V2.1 SHA-256 read-only `engine1_talent.py` kernel.
    """
    eff = dict(cfg)
    if param_bundle is None:
        return eff
    e1p = param_bundle.for_engine("engine1_prior")
    # Only override when an explicit non-default pack or runtime override was activated
    layers = (param_bundle.lineage_by_engine.get("engine1_prior") or {}).get("layers") or ()
    has_calibrated = any(
        isinstance(ly, Mapping) and ly.get("scope") not in ("code_default", None)
        for ly in layers
    )
    if has_calibrated:
        for k in ("bayesian_k", "league_prior_npxg", "league_prior_npxga", "sliding_window_minutes"):
            if k in e1p and e1p[k] is not None:
                eff[k] = e1p[k]
    return eff
